import argparse, os, sys, types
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


def keep_largest_component_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if not parts:
        return mesh
    return max(parts, key=lambda m: len(m.faces))


def run_triposr(rgba_path: Path, out_ply: Path) -> dict:
    import torch

    tsr_dir = os.environ.get("TRIPOSR_DIR", "")
    if tsr_dir and Path(tsr_dir).exists() and tsr_dir not in sys.path:
        sys.path.insert(0, tsr_dir)

    _install_torchmcubes_shim()
    from tsr.system import TSR
    from tsr.utils import resize_foreground

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    rgba = Image.open(rgba_path).convert("RGBA")
    rgba = resize_foreground(rgba, 0.85)
    # Composite on neutral 50% gray background as expected by TripoSR
    arr = np.array(rgba, dtype=np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    inp = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))

    with torch.no_grad():
        scene_codes = model([inp], device=device)
        meshes = model.extract_mesh(scene_codes, has_vertex_color=True, resolution=256)

    mesh = keep_largest_component_trimesh(meshes[0])
    # Rotate from TripoSR Z-up to standard glTF Y-up
    rot = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1, 0, 0])
    mesh.apply_transform(rot)

    # Export ASCII PLY with vertex colors so Stage 10 & C++ Stage 11 can both read it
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
        "backend": "triposr",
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

    # Strip disconnected floating islands; keep largest connected component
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
            info = run_triposr(rgba_path, out_ply)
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
