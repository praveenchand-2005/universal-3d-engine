import argparse, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

MAX_DIM = 1024
MIN_SHARPNESS = 40.0

def preprocess_frame(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    scale = min(1.0, MAX_DIM / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    bgr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=35, sigmaSpace=35)
    sharpness = float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return bgr, sharpness

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "02_preprocessed"
    out_dir.mkdir(exist_ok=True)
    outputs = []

    for idx, f in enumerate(manifest["stages"]["01_input_validation"]["files"]):
        if f["type"] == "image":
            pil_img = ImageOps.exif_transpose(Image.open(f["path"])).convert("RGB")
            bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            proc, sharp = preprocess_frame(bgr)
            out_path = out_dir / f"frame_{idx:04d}.png"
            cv2.imwrite(str(out_path), proc)
            outputs.append({"path": str(out_path), "width": proc.shape[1], "height": proc.shape[0], "sharpness": sharp})
        elif f["type"] == "video":
            cap = cv2.VideoCapture(f["path"])
            step = max(1, int(f["fps"] // 2))
            frame_idx, saved = 0, 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    proc, sharp = preprocess_frame(frame)
                    if sharp >= MIN_SHARPNESS:
                        out_path = out_dir / f"vid_{idx}_{saved:04d}.png"
                        cv2.imwrite(str(out_path), proc)
                        outputs.append({"path": str(out_path), "width": proc.shape[1], "height": proc.shape[0], "sharpness": sharp})
                        saved += 1
                frame_idx += 1
            cap.release()

    manifest["stages"]["02_preprocessing"] = {"frames": outputs}
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
