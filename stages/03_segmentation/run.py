import argparse, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def segment_image(img_path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    try:
        from rembg import remove
        rgba = np.array(remove(Image.open(img_path).convert("RGBA")))
        mask = (rgba[:, :, 3] > 128).astype(np.uint8) * 255
        return rgba, mask, "rembg"
    except ImportError:
        bgr = cv2.imread(str(img_path))
        h, w = bgr.shape[:2]
        mask_gc = np.zeros((h, w), np.uint8)
        rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
        cv2.grabCut(bgr, mask_gc, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_RECT)
        mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype(np.uint8)
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        rgba[:, :, 3] = mask
        return rgba, mask, "grabcut_fallback"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "03_masks"
    out_dir.mkdir(exist_ok=True)
    results = []

    for f in manifest["stages"]["02_preprocessing"]["frames"]:
        src = Path(f["path"])
        rgba, mask, backend = segment_image(src)
        mask_path = out_dir / f"{src.stem}_mask.png"
        rgba_path = out_dir / f"{src.stem}_rgba.png"
        cv2.imwrite(str(mask_path), mask)
        Image.fromarray(rgba).save(rgba_path)

        coverage = float(np.count_nonzero(mask)) / float(mask.size)
        results.append({
            "source": str(src), "mask": str(mask_path),
            "rgba": str(rgba_path), "coverage": round(coverage, 4), "backend": backend
        })

    manifest["stages"]["03_segmentation"] = {"masks": results}
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
