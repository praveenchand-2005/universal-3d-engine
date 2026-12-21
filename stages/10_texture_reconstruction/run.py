import argparse, sys
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def compute_uvs(verts: np.ndarray, faces: np.ndarray):
    try:
        import xatlas
        vmapping, indices, uvs = xatlas.parametrize(
            verts.astype(np.float32), faces.astype(np.uint32)
        )
        return verts[vmapping], indices, uvs, vmapping, "xatlas"
    except ImportError:
        centered = verts - verts.mean(axis=0)
        norm = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
        d = centered / norm
        u = 0.5 + np.arctan2(d[:, 0], d[:, 2]) / (2.0 * np.pi)
        v = 0.5 - np.arcsin(np.clip(d[:, 1], -1.0, 1.0)) / np.pi
        return verts, faces, np.stack([u, v], axis=-1), np.arange(len(verts)), "spherical_fallback"


def bake_dense_albedo(uvs: np.ndarray, colors: np.ndarray, size: int = 1024) -> Image.Image:
    """Splat vertex colors into UV space and Voronoi-fill every texel so zero grey gaps remain."""
    tex = np.zeros((size, size, 3), dtype=np.uint8)
    populated = np.zeros((size, size), dtype=bool)

    px = np.clip((uvs[:, 0] * (size - 1)).astype(int), 0, size - 1)
    py = np.clip(((1.0 - uvs[:, 1]) * (size - 1)).astype(int), 0, size - 1)

    rgb = colors[:, :3]
    if rgb.max() <= 1.0:
        rgb = (rgb * 255.0).clip(0, 255)
    tex[py, px] = rgb.astype(np.uint8)
    populated[py, px] = True

    if populated.any() and not populated.all():
        # Nearest-neighbor Voronoi fill across the entire UV atlas (eliminates grey background)
        _, nearest_idx = distance_transform_edt(~populated, return_indices=True)
        tex = tex[nearest_idx[0], nearest_idx[1]]

    return Image.fromarray(tex)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    mesh = trimesh.load(manifest["stages"]["09_surface_reconstruction"]["mesh_ply"], process=False)
    has_vc = (
        hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
        and len(mesh.visual.vertex_colors) == len(mesh.vertices)
    )
    vcolors = (
        np.asarray(mesh.visual.vertex_colors)
        if has_vc
        else np.full((len(mesh.vertices), 4), 200, dtype=np.uint8)
    )

    new_v, new_f, uvs, vmap, uv_backend = compute_uvs(
        np.asarray(mesh.vertices), np.asarray(mesh.faces)
    )
    albedo = bake_dense_albedo(uvs, vcolors[vmap], size=1024)

    out_dir = job_dir / "10_textured"
    out_dir.mkdir(exist_ok=True)
    albedo_path = out_dir / "albedo.png"
    albedo.save(albedo_path)

    textured = trimesh.Trimesh(
        vertices=new_v,
        faces=new_f,
        visual=trimesh.visual.TextureVisuals(uv=uvs, image=albedo),
        process=False,
    )
    obj_path = out_dir / "mesh.obj"
    textured.export(obj_path)

    manifest["stages"]["10_texture_reconstruction"] = {
        "obj": str(obj_path),
        "albedo": str(albedo_path),
        "uv_backend": uv_backend,
    }
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
