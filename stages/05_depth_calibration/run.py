import argparse, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def run_single_image_depth(img_path: Path, out_dir: Path) -> dict:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    estimator = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=device)
    result = estimator(Image.open(img_path).convert("RGB"))
    depth_np = np.array(result["depth"], dtype=np.float32)

    npy_path = out_dir / f"{img_path.stem}_depth.npy"
    png_path = out_dir / f"{img_path.stem}_depth16.png"
    np.save(npy_path, depth_np)

    norm = (depth_np - depth_np.min()) / (np.ptp(depth_np) + 1e-8)
    Image.fromarray((norm * 65535).astype(np.uint16)).save(png_path)
    return {
        "mode": "single_image_depth",
        "geometry_source": "inferred",
        "depth_npy": str(npy_path),
        "depth_png": str(png_path),
        "std": float(depth_np.std())
    }

def run_colmap_sfm(image_dir: Path, out_dir: Path) -> dict:
    if not shutil.which("colmap"):
        raise RuntimeError("COLMAP binary not found in PATH.")
    db_path = out_dir / "database.db"
    sparse_dir = out_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)

    subprocess.run(["colmap", "feature_extractor", "--database_path", str(db_path), "--image_path", str(image_dir)], check=True)
    subprocess.run(["colmap", "exhaustive_matcher", "--database_path", str(db_path)], check=True)
    subprocess.run(["colmap", "mapper", "--database_path", str(db_path), "--image_path", str(image_dir), "--output_path", str(sparse_dir)], check=True)

    return {"mode": "colmap_sfm", "geometry_source": "measured", "sparse_dir": str(sparse_dir)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "05_depth"
    out_dir.mkdir(exist_ok=True)

    if manifest["input_path"] == "PATH_A_SINGLE_IMAGE":
        src = Path(manifest["stages"]["02_preprocessing"]["frames"][0]["path"])
        info = run_single_image_depth(src, out_dir)
    else:
        info = run_colmap_sfm(job_dir / "02_preprocessed", out_dir)

    manifest["stages"]["05_depth_calibration"] = info
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
