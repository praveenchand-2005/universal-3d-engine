import argparse, gc, os, re, sys, types
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def _install_torchmcubes_shim():
    try:
        import torchmcubes  # noqa: F401
        return
    except ImportError:
        pass

    import torch
    from skimage.measure import marching_cubes as sk_mc

    shim = types.ModuleType("torchmcubes")

    def marching_cubes(volume, thresh):
        device = volume.device
        vol_np = volume.detach().float().cpu().numpy()
        verts, faces, _, _ = sk_mc(vol_np, level=float(thresh))
        verts = verts[:, [2, 1, 0]].copy()
        faces = faces[:, [0, 2, 1]].copy()
        return (
            torch.from_numpy(verts).float().to(device),
            torch.from_numpy(faces).long().to(device),
        )

    shim.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = shim


def _remap_triposr_state_dict(sd: dict, model_keys: set) -> dict:
    if not any("image_tokenizer.model.layers." in k for k in model_keys):
        return sd
    replacements = [
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.attention\.attention\.query\.", r"image_tokenizer.model.layers.\1.attention.q_proj."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.attention\.attention\.key\.", r"image_tokenizer.model.layers.\1.attention.k_proj."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.attention\.attention\.value\.", r"image_tokenizer.model.layers.\1.attention.v_proj."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"image_tokenizer.model.layers.\1.attention.o_proj."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"image_tokenizer.model.layers.\1.mlp.fc1."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.output\.dense\.", r"image_tokenizer.model.layers.\1.mlp.fc2."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.layernorm_before\.", r"image_tokenizer.model.layers.\1.layernorm_before."),
        (r"^image_tokenizer\.model\.encoder\.layer\.(\d+)\.layernorm_after\.", r"image_tokenizer.model.layers.\1.layernorm_after."),
    ]
    remapped = {}
    for k, v in sd.items():
        new_k = k
        for pat, rep in replacements:
            if re.match(pat, new_k):
                new_k = re.sub(pat, rep, new_k)
                break
        remapped[new_k] = v
    return remapped


def keep_largest_component_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if not parts:
        return mesh
    return max(parts, key=lambda m: len(m.faces))


def run_scene_depth_mesh(manifest: dict, out_ply: Path, out_dir: Path) -> dict:
    """Build a crisp, UV-aligned architectural/landscape depth mesh directly from the full photo & depth map."""
    depth_info = manifest["stages"]["05_depth_calibration"]
    depth_npy = Path(depth_info["depth_npy"])
    depth = np.load(depth_npy).astype(np.float32)

    # Locate the original preprocessed image
    frames = manifest["stages"].get("02_preprocessing", {}).get("frames", [])
    first_frame = frames[0]["path"] if frames and isinstance(frames[0], dict) else (frames[0] if frames else "")
    if first_frame and Path(first_frame).exists():
        rgb_path = Path(first_frame)
    else:
        rgb_path = Path(manifest["stages"]["03_segmentation"]["masks"][0]["rgba"])

    img = np.array(Image.open(rgb_path).convert("RGB"))
    orig_h, orig_w = img.shape[:2]

    # Target grid resolution: balanced for crisp columns/edges & fast real-time rendering
    max_dim = int(os.environ.get("SCENE_GRID_RES", "512"))
    scale = min(max_dim / max(orig_w, orig_h), 1.0)
    gw = max(64, int(round(orig_w * scale)))
    gh = max(64, int(round(orig_h * scale)))

    d_resized = cv2.resize(depth, (gw, gh), interpolation=cv2.INTER_CUBIC)
    c_resized = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)

    # Gentle bilateral filter preserves sharp architectural edges while smoothing flat sky/stone noise
    d_min, d_max = float(np.percentile(d_resized, 1)), float(np.percentile(d_resized, 99))
    d_norm = np.clip((d_resized - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
    d_smooth = cv2.bilateralFilter(d_norm, d=5, sigmaColor=0.06, sigmaSpace=5)

    # Perspective-like 3D coordinates (aspect-ratio preserving)
    aspect = orig_w / max(orig_h, 1)
    xs = np.linspace(-aspect, aspect, gw, dtype=np.float32)
    ys = np.linspace(1.0, -1.0, gh, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    depth_scale = float(os.environ.get("SCENE_DEPTH_SCALE", "1.35"))
    grid_z = d_smooth * depth_scale

    # Apply subtle perspective expansion so distant areas recede naturally
    persp = 1.0 + (1.0 - d_smooth) * 0.45
    verts = np.stack([grid_x * persp, grid_y * persp, grid_z], axis=-1).reshape(-1, 3)

    # UV coordinates map 1:1 to the exact original photograph
    u = np.linspace(0.0, 1.0, gw, dtype=np.float32)
    v = np.linspace(1.0, 0.0, gh, dtype=np.float32)
    uv_x, uv_y = np.meshgrid(u, v)
    uvs = np.stack([uv_x, uv_y], axis=-1).reshape(-1, 2)

    # Build triangles, strictly cutting depth-discontinuity tears & far-depth sky sheets
    idx = np.arange(gh * gw, dtype=np.int32).reshape(gh, gw)
    i00 = idx[:-1, :-1].ravel()
    i10 = idx[:-1, 1:].ravel()
    i01 = idx[1:, :-1].ravel()
    i11 = idx[1:, 1:].ravel()

    z_flat = d_smooth.ravel()
    jump_thresh = float(os.environ.get("SCENE_TEAR_THRESHOLD", "0.035"))
    far_clip = float(os.environ.get("SCENE_FAR_CLIP", "0.08"))

    # Clip sky / ultra-far background pixels (lowest normalized depth values)
    far_ok = z_flat >= far_clip

    t1 = np.stack([i00, i01, i10], axis=-1)
    t1_ok = (
        far_ok[i00]
        & far_ok[i01]
        & far_ok[i10]
        & (np.abs(z_flat[i00] - z_flat[i01]) < jump_thresh)
        & (np.abs(z_flat[i00] - z_flat[i10]) < jump_thresh)
        & (np.abs(z_flat[i01] - z_flat[i10]) < jump_thresh)
    )
    t2 = np.stack([i10, i01, i11], axis=-1)
    t2_ok = (
        far_ok[i10]
        & far_ok[i01]
        & far_ok[i11]
        & (np.abs(z_flat[i10] - z_flat[i01]) < jump_thresh)
        & (np.abs(z_flat[i10] - z_flat[i11]) < jump_thresh)
        & (np.abs(z_flat[i01] - z_flat[i11]) < jump_thresh)
    )
    faces = np.concatenate([t1[t1_ok], t2[t2_ok]], axis=0)

    # Save exact photo + UV metadata so Stage 10 can attach full-resolution photo-projected PBR maps
    uv_path = out_dir / "scene_uvs.npy"
    np.save(uv_path, uvs)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(verts.astype(np.float64))
    o3d_mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    vc = (c_resized.reshape(-1, 3).astype(np.float64)) / 255.0
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc, 0.0, 1.0))
    o3d_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_ply), o3d_mesh, write_ascii=True)

    return {
        "mesh_ply": str(out_ply),
        "scene_uvs_npy": str(uv_path),
        "source_image": str(rgb_path),
        "backend": "scene_depth_relief_photoproj",
        "grid_size": [gw, gh],
        "tear_threshold": jump_thresh,
        "far_clip": far_clip,
        "geometry_source": "inferred_depth_relief",
        "vertices": len(o3d_mesh.vertices),
        "triangles": len(o3d_mesh.triangles),
    }


def run_hunyuan3d(rgba_path: Path, out_ply: Path, out_dir: Path) -> dict:
    import torch

    hy_dir = os.environ.get("HUNYUAN3D_DIR", "")
    if hy_dir and Path(hy_dir).exists() and hy_dir not in sys.path:
        sys.path.insert(0, hy_dir)

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    model_id = os.environ.get("HUNYUAN3D_MODEL", "tencent/Hunyuan3D-2mini")
    subfolder = os.environ.get("HUNYUAN3D_SUBFOLDER", "hunyuan3d-dit-v2-mini")
    octree_res = int(os.environ.get("HUNYUAN3D_OCTREE", "380"))
    steps = int(os.environ.get("HUNYUAN3D_STEPS", "50"))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_id, subfolder=subfolder, variant="fp16"
    )
    pipe.to(device)

    rgba = Image.open(rgba_path).convert("RGBA")
    gen = torch.Generator(device=device).manual_seed(42)
    mesh = pipe(
        image=rgba,
        num_inference_steps=steps,
        octree_resolution=octree_res,
        num_chunks=20000,
        generator=gen,
        output_type="trimesh",
    )[0]

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mesh = keep_largest_component_trimesh(mesh)
    raw_glb = out_dir / "raw_mesh.glb"
    mesh.export(raw_glb)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
    o3d_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_ply), o3d_mesh, write_ascii=True)

    return {
        "mesh_ply": str(out_ply),
        "mesh_glb": str(raw_glb),
        "backend": "hunyuan3d_2mini",
        "octree_resolution": octree_res,
        "geometry_source": "inferred",
        "vertices": len(o3d_mesh.vertices),
        "triangles": len(o3d_mesh.triangles),
    }


def run_triposr(rgba_path: Path, out_ply: Path, out_dir: Path) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    tsr_dir = os.environ.get("TRIPOSR_DIR", "")
    if tsr_dir and Path(tsr_dir).exists() and tsr_dir not in sys.path:
        sys.path.insert(0, tsr_dir)

    _install_torchmcubes_shim()
    from tsr.system import TSR
    from tsr.utils import resize_foreground

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg_path = hf_hub_download("stabilityai/TripoSR", "config.yaml")
    ckpt_path = hf_hub_download("stabilityai/TripoSR", "model.ckpt")

    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _remap_triposr_state_dict(raw_sd, set(model.state_dict().keys()))
    model.load_state_dict(sd, strict=True)
    model.renderer.set_chunk_size(8192)
    model.to(device)
    model.eval()

    rgba = Image.open(rgba_path).convert("RGBA")
    rgba = resize_foreground(rgba, 0.85)
    arr = np.array(rgba, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    inp = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))

    resolution = int(os.environ.get("TRIPOSR_RESOLUTION", "320"))
    with torch.no_grad():
        scene_codes = model([inp], device=device)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=resolution)

    mesh = keep_largest_component_trimesh(meshes[0])
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.35, nu=-0.36, iterations=3)
    except Exception:
        pass

    scene_code_path = out_dir / "scene_code.pt"
    raw_verts_path = out_dir / "triposr_native_verts.npy"
    torch.save(scene_codes[0].detach().cpu(), scene_code_path)
    np.save(raw_verts_path, np.asarray(mesh.vertices, dtype=np.float32))

    rot = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0])
    mesh.apply_transform(rot)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float64)[:, :3]
        if vc.max() > 1.0:
            vc = vc / 255.0
        o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc, 0.0, 1.0))
    o3d_mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_ply), o3d_mesh, write_ascii=True)

    return {
        "mesh_ply": str(out_ply),
        "scene_code_pt": str(scene_code_path),
        "native_verts_npy": str(raw_verts_path),
        "backend": "triposr",
        "resolution": resolution,
        "geometry_source": "inferred",
        "vertices": len(o3d_mesh.vertices),
        "triangles": len(o3d_mesh.triangles),
    }


def run_poisson(cloud_path: Path, out_ply: Path, geom_source: str) -> dict:
    pcd = o3d.io.read_point_cloud(str(cloud_path))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(k=15)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.05))

    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        largest_cluster = int(np.argmax(cluster_n_tris))
        mesh.remove_triangles_by_mask(tri_clusters != largest_cluster)
        mesh.remove_unreferenced_vertices()

    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_ply), mesh, write_ascii=True)

    return {
        "mesh_ply": str(out_ply),
        "backend": "open3d_poisson",
        "geometry_source": geom_source,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "09_mesh"
    out_dir.mkdir(exist_ok=True)
    out_ply = out_dir / "raw_mesh.ply"

    scene_mode = manifest["stages"].get("06_geometry_analysis", {}).get("scene_mode", "object")
    force_mode = os.environ.get("ENGINE_MODE", "").lower().strip()
    if force_mode in ("object", "scene"):
        scene_mode = force_mode

    if manifest["input_path"] == "PATH_A_SINGLE_IMAGE":
        if scene_mode == "scene":
            print("[Stage 09] Auto-routed to SCENE mode (depth-relief + photo projection).", flush=True)
            info = run_scene_depth_mesh(manifest, out_ply, out_dir)
        else:
            print("[Stage 09] Auto-routed to OBJECT mode (Hunyuan3D-2mini).", flush=True)
            rgba_path = Path(manifest["stages"]["03_segmentation"]["masks"][0]["rgba"])
            info = None
            try:
                info = run_hunyuan3d(rgba_path, out_ply, out_dir)
            except Exception as e:
                print(f"[Stage 09] Hunyuan3D-2 unavailable ({e}); trying TripoSR.", flush=True)
            if info is None:
                try:
                    info = run_triposr(rgba_path, out_ply, out_dir)
                except Exception as e:
                    print(f"[Stage 09] TripoSR unavailable ({e}); falling back to Poisson.", flush=True)
            if info is None:
                cloud_path = Path(manifest["stages"]["07_point_cloud"]["ply"])
                info = run_poisson(cloud_path, out_ply, manifest["geometry_source"])
    else:
        fused = manifest["stages"].get("08_registration_fusion", {}).get("ply")
        cloud_path = Path(fused) if fused else Path(manifest["stages"]["07_point_cloud"]["ply"])
        info = run_poisson(cloud_path, out_ply, manifest["geometry_source"])

    info["scene_mode"] = scene_mode
    manifest["stages"]["09_surface_reconstruction"] = info
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
