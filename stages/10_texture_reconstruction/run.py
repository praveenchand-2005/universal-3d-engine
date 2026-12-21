import argparse, os, re, sys
from pathlib import Path
import cv2
import numpy as np
import trimesh
from PIL import Image, ImageFilter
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


def _rasterize_uv_attributes(uvs: np.ndarray, faces: np.ndarray, attrs: np.ndarray, size: int):
    """Barycentric triangle rasterization of per-vertex 3-channel attributes onto a (size, size, 3) grid."""
    try:
        from numba import njit

        @njit
        def _rast_numba(uv_px, tris, vert_attr, out_buf, mask_buf, sz):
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
        _rast_numba(uv_px, faces.astype(np.int32), attrs.astype(np.float32), out, mask, size)
        return out, mask.astype(bool)
    except Exception:
        # Pure-NumPy fallback
        uv_px = np.empty((len(uvs), 2), dtype=np.float32)
        uv_px[:, 0] = uvs[:, 0] * (size - 1)
        uv_px[:, 1] = (1.0 - uvs[:, 1]) * (size - 1)
        out = np.zeros((size, size, 3), dtype=np.float32)
        mask = np.zeros((size, size), dtype=bool)
        for i0, i1, i2 in faces:
            x0, y0 = uv_px[i0]
            x1, y1 = uv_px[i1]
            x2, y2 = uv_px[i2]
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-12:
                continue
            min_x, max_x = max(0, int(np.floor(min(x0, x1, x2)))), min(size - 1, int(np.ceil(max(x0, x1, x2))))
            min_y, max_y = max(0, int(np.floor(min(y0, y1, y2)))), min(size - 1, int(np.ceil(max(y0, y1, y2))))
            xs, ys = np.meshgrid(np.arange(min_x, max_x + 1) + 0.5, np.arange(min_y, max_y + 1) + 0.5)
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if inside.any():
                sub = out[min_y:max_y + 1, min_x:max_x + 1]
                sub[inside] = (
                    w0[inside, None] * attrs[i0]
                    + w1[inside, None] * attrs[i1]
                    + w2[inside, None] * attrs[i2]
                )
                mask[min_y:max_y + 1, min_x:max_x + 1] |= inside
        return out, mask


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


def _bake_neural_triposr(pos_grid: np.ndarray, mask: np.ndarray, scene_code_pt: Path) -> np.ndarray:
    """Query TripoSR's triplane neural field directly at every valid UV texel 3D coordinate."""
    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    tsr_dir = os.environ.get("TRIPOSR_DIR", "")
    if tsr_dir and Path(tsr_dir).exists() and tsr_dir not in sys.path:
        sys.path.insert(0, tsr_dir)

    from tsr.system import TSR

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg_path = hf_hub_download("stabilityai/TripoSR", "config.yaml")
    ckpt_path = hf_hub_download("stabilityai/TripoSR", "model.ckpt")

    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    raw_sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(_remap_triposr_state_dict(raw_sd, set(model.state_dict().keys())), strict=True)
    model.to(device)
    model.eval()

    scene_code = torch.load(scene_code_pt, map_location=device, weights_only=False)
    valid_pos = pos_grid[mask]  # (N, 3)
    colors = np.zeros_like(valid_pos, dtype=np.float32)

    chunk = 65536
    with torch.no_grad():
        for start in range(0, len(valid_pos), chunk):
            pts = torch.from_numpy(valid_pos[start:start + chunk]).float().to(device)
            out = model.renderer.query_triplane(model.decoder, pts, scene_code)
            colors[start:start + chunk] = out["color"].detach().cpu().numpy()

    tex = np.zeros_like(pos_grid, dtype=np.float32)
    tex[mask] = np.clip(colors, 0.0, 1.0)
    return tex


def _dilate_uv_seams(tex_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.any() and not mask.all():
        _, idx = distance_transform_edt(~mask, return_indices=True)
        return tex_rgb[idx[0], idx[1]]
    return tex_rgb


def _generate_pbr_maps(albedo_u8: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Derive tangent-space Normal map and glTF MetallicRoughness map from the 2048px albedo."""
    gray = cv2.cvtColor(albedo_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Tangent-space normal map from Sobel micro-detail gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 1.6
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 1.6
    gz = np.ones_like(gray, dtype=np.float32)
    length = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-8
    nx = (-gx / length) * 0.5 + 0.5
    ny = (-gy / length) * 0.5 + 0.5
    nz = (gz / length) * 0.5 + 0.5
    normal_u8 = (np.stack([nx, ny, nz], axis=-1) * 255.0).clip(0, 255).astype(np.uint8)

    # Spatially varying roughness: darker/saturated regions (wood/leather) slightly smoother; light matte fabric rougher
    hsv = cv2.cvtColor(albedo_u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    sat = hsv[:, :, 1]
    rough = np.clip(0.82 - 0.32 * sat - 0.12 * (1.0 - gray), 0.32, 0.92)
    rough_u8 = (rough * 255.0).astype(np.uint8)

    # glTF 2.0 metallicRoughnessTexture packs: R=unused(255), G=roughness, B=metallic(low)
    metallic_u8 = np.full_like(rough_u8, 12, dtype=np.uint8)
    mr_u8 = np.stack([np.full_like(rough_u8, 255), rough_u8, metallic_u8], axis=-1)

    return Image.fromarray(normal_u8), Image.fromarray(rough_u8), Image.fromarray(mr_u8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    s9 = manifest["stages"]["09_surface_reconstruction"]
    mesh = trimesh.load(s9["mesh_ply"], process=False)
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

    bake_mode = "barycentric_vertex"
    scene_code_pt = Path(s9["scene_code_pt"]) if s9.get("scene_code_pt") else None
    native_verts_npy = Path(s9["native_verts_npy"]) if s9.get("native_verts_npy") else None

    tex_f32 = None
    if scene_code_pt and scene_code_pt.exists() and native_verts_npy and native_verts_npy.exists():
        try:
            native_v = np.load(native_verts_npy)[vmap]
            pos_grid, mask = _rasterize_uv_attributes(uvs, new_f, native_v, tex_size)
            tex_f32 = _bake_neural_triposr(pos_grid, mask, scene_code_pt)
            bake_mode = "triposr_neural_2048"
        except Exception as e:
            print(f"[Stage 10] Neural UV bake failed ({e}); using barycentric vertex rasterization.", flush=True)

    if tex_f32 is None:
        tex_f32, mask = _rasterize_uv_attributes(uvs, new_f, vcolors[vmap], tex_size)

    tex_u8 = (np.clip(tex_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    tex_u8 = _dilate_uv_seams(tex_u8, mask)

    # Crisp micro-detail enhancement on albedo
    albedo_img = Image.fromarray(tex_u8).filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
    normal_img, rough_img, mr_img = _generate_pbr_maps(np.array(albedo_img))

    out_dir = job_dir / "10_textured"
    out_dir.mkdir(exist_ok=True)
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

    manifest["stages"]["10_texture_reconstruction"] = {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path),
        "roughness": str(rough_path),
        "texture_size": tex_size,
        "uv_backend": uv_backend,
        "bake_mode": bake_mode,
    }
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
