import argparse, os, re, sys, types
from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def _install_torchmcubes_shim():
    """Provide a scikit-image marching_cubes shim if torchmcubes is not compiled."""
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
    """Remap legacy transformers ViT keys in TripoSR checkpoint to newer transformers naming."""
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

    # Volume-preserving Taubin smoothing to remove marching-cubes stair-stepping
    try:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.35, nu=-0.36, iterations=3)
    except Exception:
        pass

    # Save neural scene code & native-space vertices for Stage 10 2048px neural UV baking
    scene_code_path = out_dir / "scene_code.pt"
    raw_verts_path = out_dir / "triposr_native_verts.npy"
    torch.save(scene_codes[0].detach().cpu(), scene_code_path)
    np.save(raw_verts_path, np.asarray(mesh.vertices, dtype=np.float32))

    # Rotate from TripoSR Z-up to standard glTF Y-up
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

    if manifest["input_path"] == "PATH_A_SINGLE_IMAGE":
        rgba_path = Path(manifest["stages"]["03_segmentation"]["masks"][0]["rgba"])
        try:
            info = run_triposr(rgba_path, out_ply, out_dir)
        except Exception as e:
            print(f"[Stage 09] TripoSR unavailable ({e}); falling back to Poisson.", flush=True)
            cloud_path = Path(manifest["stages"]["07_point_cloud"]["ply"])
            info = run_poisson(cloud_path, out_ply, manifest["geometry_source"])
    else:
        fused = manifest["stages"].get("08_registration_fusion", {}).get("ply")
        cloud_path = Path(fused) if fused else Path(manifest["stages"]["07_point_cloud"]["ply"])
        info = run_poisson(cloud_path, out_ply, manifest["geometry_source"])

    manifest["stages"]["09_surface_reconstruction"] = info
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
