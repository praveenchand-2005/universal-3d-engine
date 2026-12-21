import argparse, gc, os, sys
from pathlib import Path
import cv2
import numpy as np
import trimesh
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def _generate_pbr_maps(albedo_u8: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Derive tangent-space Normal map and glTF MetallicRoughness map from the high-res albedo."""
    gray = cv2.cvtColor(albedo_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 1.4
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 1.4
    gz = np.ones_like(gray, dtype=np.float32)
    length = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-8
    nx = (-gx / length) * 0.5 + 0.5
    ny = (-gy / length) * 0.5 + 0.5
    nz = (gz / length) * 0.5 + 0.5
    normal_u8 = (np.stack([nx, ny, nz], axis=-1) * 255.0).clip(0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(albedo_u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    sat = hsv[:, :, 1]
    rough = np.clip(0.82 - 0.32 * sat - 0.10 * (1.0 - gray), 0.32, 0.94)
    rough_u8 = (rough * 255.0).astype(np.uint8)

    metallic_u8 = np.full_like(rough_u8, 10, dtype=np.uint8)
    mr_u8 = np.stack([np.full_like(rough_u8, 255), rough_u8, metallic_u8], axis=-1)

    return Image.fromarray(normal_u8), Image.fromarray(rough_u8), Image.fromarray(mr_u8)


def run_scene_photo_projection(s9: dict, out_dir: Path) -> dict:
    """Attach the exact original photograph as a crisp 2048px+ PBR albedo with derived normal & roughness maps."""
    mesh = trimesh.load(s9["mesh_ply"], process=False)
    uvs = np.load(s9["scene_uvs_npy"])
    src_img = Image.open(s9["source_image"]).convert("RGB")

    # Preserve up to 2048px native sharpness from the real photograph
    max_tex = int(os.environ.get("TEXTURE_SIZE", "2048"))
    if max(src_img.size) > max_tex:
        src_img.thumbnail((max_tex, max_tex), Image.Resampling.LANCZOS)

    albedo_rgb = src_img
    albedo_path = out_dir / "albedo.png"
    normal_path = out_dir / "normal.png"
    rough_path = out_dir / "roughness.png"
    albedo_rgb.save(albedo_path)

    normal_img, rough_img, mr_img = _generate_pbr_maps(np.array(albedo_rgb))
    normal_img.save(normal_path)
    rough_img.save(rough_path)

    pbr_mat = trimesh.visual.material.PBRMaterial(
        name="scene_photo_pbr",
        baseColorTexture=albedo_rgb,
        normalTexture=normal_img,
        metallicRoughnessTexture=mr_img,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    textured = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=pbr_mat),
        process=False,
    )
    glb_path = out_dir / "mesh.glb"
    obj_path = out_dir / "mesh.obj"
    textured.export(glb_path)
    textured.export(obj_path)

    return {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "texture_size": max(albedo_rgb.size),
        "uv_backend": "direct_photo_projection",
        "bake_mode": "scene_photo_pbr",
        "double_sided": True,
    }


def run_hunyuan3d_paint(mesh_path: Path, rgba_path: Path, out_dir: Path) -> dict:
    import torch

    hy_dir = os.environ.get("HUNYUAN3D_DIR", "")
    if hy_dir and Path(hy_dir).exists() and hy_dir not in sys.path:
        sys.path.insert(0, hy_dir)

    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover

    mesh = trimesh.load(str(mesh_path), force="mesh")
    for proc in (FloaterRemover(), DegenerateFaceRemover()):
        try:
            mesh = proc(mesh)
        except Exception:
            pass
    max_faces = int(os.environ.get("HUNYUAN3D_MAX_FACES", "40000"))
    if len(mesh.faces) > max_faces:
        try:
            mesh = FaceReducer()(mesh, max_facenum=max_faces)
        except Exception:
            pass

    tex_model_id = os.environ.get("HUNYUAN3D_TEXGEN_MODEL", "tencent/Hunyuan3D-2")
    pipe = Hunyuan3DPaintPipeline.from_pretrained(tex_model_id)

    rgba = Image.open(rgba_path).convert("RGBA")
    painted = pipe(mesh, image=rgba)

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    albedo_path = out_dir / "albedo.png"
    normal_path = out_dir / "normal.png"
    rough_path = out_dir / "roughness.png"
    glb_path = out_dir / "mesh.glb"
    obj_path = out_dir / "mesh.obj"

    albedo_img = None
    if hasattr(painted.visual, "material") and painted.visual.material is not None:
        mat = painted.visual.material
        albedo_img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)

    if albedo_img is not None:
        albedo_rgb = albedo_img.convert("RGB")
        albedo_rgb.save(albedo_path)
        normal_img, rough_img, mr_img = _generate_pbr_maps(np.array(albedo_rgb))
        normal_img.save(normal_path)
        rough_img.save(rough_path)

        pbr_mat = trimesh.visual.material.PBRMaterial(
            name="hunyuan_pbr",
            baseColorTexture=albedo_rgb,
            normalTexture=normal_img,
            metallicRoughnessTexture=mr_img,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
        painted.visual = trimesh.visual.TextureVisuals(uv=painted.visual.uv, material=pbr_mat)
        tex_size = albedo_rgb.width
    else:
        tex_size = 0

    painted.export(glb_path)
    painted.export(obj_path)

    return {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "texture_size": tex_size,
        "uv_backend": "hunyuan3d_xatlas",
        "bake_mode": "hunyuan3d_paint_multiview",
    }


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


def _rasterize_uv_attributes(uvs: np.ndarray, faces: np.ndarray, attrs: np.ndarray, size: int):
    from numba import njit

    @njit
    def _rast(uv_px, tris, vert_attr, out_buf, mask_buf, sz):
        for ti in range(tris.shape[0]):
            i0, i1, i2 = tris[ti, 0], tris[ti, 1], tris[ti, 2]
            x0, y0 = uv_px[i0, 0], uv_px[i0, 1]
            x1, y1 = uv_px[i1, 0], uv_px[i1, 1]
            x2, y2 = uv_px[i2, 0], uv_px[i2, 1]
            min_x = max(0, int(np.floor(min(x0, x1, x2))))
            max_x = min(sz - 1, int(np.ceil(max(x0, x1, x2))))
            min_y = max(0, int(np.floor(min(y0, y1, y2))))
            max_y = min(sz - 1, int(np.ceil(max(y0, y1, y2))))
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-12:
                continue
            inv_d = 1.0 / denom
            for py in range(min_y, max_y + 1):
                cy = py + 0.5
                for px in range(min_x, max_x + 1):
                    cx = px + 0.5
                    w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) * inv_d
                    w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) * inv_d
                    w2 = 1.0 - w0 - w1
                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        for c in range(3):
                            out_buf[py, px, c] = (
                                w0 * vert_attr[i0, c]
                                + w1 * vert_attr[i1, c]
                                + w2 * vert_attr[i2, c]
                            )
                        mask_buf[py, px] = 1

    uv_px = np.empty((len(uvs), 2), dtype=np.float32)
    uv_px[:, 0] = uvs[:, 0] * (size - 1)
    uv_px[:, 1] = (1.0 - uvs[:, 1]) * (size - 1)
    out = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=np.uint8)
    _rast(uv_px, faces.astype(np.int32), attrs.astype(np.float32), out, mask, size)
    return out, mask.astype(bool)


def run_barycentric_fallback(mesh_ply: Path, out_dir: Path) -> dict:
    mesh = trimesh.load(str(mesh_ply), process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    has_vc = (
        hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
        and len(mesh.visual.vertex_colors) == len(verts)
    )
    vcolors = (
        np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3]
        if has_vc
        else np.full((len(verts), 3), 200.0, dtype=np.float32)
    )
    if vcolors.max() > 1.0:
        vcolors = vcolors / 255.0

    new_v, new_f, uvs, vmap, uv_backend = compute_uvs(verts, faces)
    tex_size = int(os.environ.get("TEXTURE_SIZE", "2048"))
    tex_f32, mask = _rasterize_uv_attributes(uvs, new_f, vcolors[vmap], tex_size)
    tex_u8 = (np.clip(tex_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    if mask.any() and not mask.all():
        _, idx = distance_transform_edt(~mask, return_indices=True)
        tex_u8 = tex_u8[idx[0], idx[1]]

    albedo_img = Image.fromarray(tex_u8).filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
    normal_img, rough_img, mr_img = _generate_pbr_maps(np.array(albedo_img))

    albedo_path = out_dir / "albedo.png"
    normal_path = out_dir / "normal.png"
    rough_path = out_dir / "roughness.png"
    albedo_img.save(albedo_path)
    normal_img.save(normal_path)
    rough_img.save(rough_path)

    pbr_mat = trimesh.visual.material.PBRMaterial(
        name="universal_pbr",
        baseColorTexture=albedo_img,
        normalTexture=normal_img,
        metallicRoughnessTexture=mr_img,
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    textured = trimesh.Trimesh(
        vertices=new_v,
        faces=new_f,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=pbr_mat),
        process=False,
    )
    glb_path = out_dir / "mesh.glb"
    obj_path = out_dir / "mesh.obj"
    textured.export(glb_path)
    textured.export(obj_path)

    return {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "texture_size": tex_size,
        "uv_backend": uv_backend,
        "bake_mode": "barycentric_vertex",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    s9 = manifest["stages"]["09_surface_reconstruction"]
    out_dir = job_dir / "10_textured"
    out_dir.mkdir(exist_ok=True)

    info = None
    if s9.get("backend") == "scene_depth_relief_photoproj" and s9.get("scene_uvs_npy"):
        info = run_scene_photo_projection(s9, out_dir)
    elif manifest["input_path"] == "PATH_A_SINGLE_IMAGE":
        rgba_path = Path(manifest["stages"]["03_segmentation"]["masks"][0]["rgba"])
        mesh_src = Path(s9.get("mesh_glb") or s9["mesh_ply"])
        try:
            info = run_hunyuan3d_paint(mesh_src, rgba_path, out_dir)
        except Exception as e:
            print(f"[Stage 10] Hunyuan3D-Paint unavailable ({e}); falling back to barycentric bake.", flush=True)

    if info is None:
        info = run_barycentric_fallback(Path(s9["mesh_ply"]), out_dir)

    manifest["stages"]["10_texture_reconstruction"] = info
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
