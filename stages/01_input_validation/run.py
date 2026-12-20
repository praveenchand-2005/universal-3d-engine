import argparse, sys
from pathlib import Path
from PIL import Image, ExifTags
import cv2

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
CLOUD_EXTS = {".ply", ".pcd", ".las", ".e57"}

def extract_exif(img: Image.Image) -> dict:
    raw = img.getexif() or {}
    return {ExifTags.TAGS.get(k, str(k)): str(v) for k, v in raw.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    validated = []
    exts = set()
    for raw_path in manifest["raw_inputs"]:
        p = Path(raw_path)
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty input: {p}")
        ext = p.suffix.lower()
        exts.add(ext)

        if ext in IMAGE_EXTS:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                validated.append({
                    "path": str(p), "type": "image",
                    "width": im.width, "height": im.height,
                    "mode": im.mode, "exif": extract_exif(im)
                })
        elif ext in VIDEO_EXTS:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise ValueError(f"Unreadable video: {p}")
            validated.append({
                "path": str(p), "type": "video",
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(cap.get(cv2.CAP_PROP_FPS)),
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            })
            cap.release()
        elif ext in CLOUD_EXTS:
            validated.append({"path": str(p), "type": "point_cloud", "bytes": p.stat().st_size})
        else:
            raise ValueError(f"Unsupported format: {ext}")

    if exts & CLOUD_EXTS:
        manifest["input_path"], manifest["geometry_source"] = "PATH_C_LIDAR", "measured"
    elif exts & VIDEO_EXTS:
        manifest["input_path"], manifest["geometry_source"] = "PATH_D_VIDEO", "measured"
    elif len(validated) == 1:
        manifest["input_path"], manifest["geometry_source"] = "PATH_A_SINGLE_IMAGE", "inferred"
    else:
        manifest["input_path"], manifest["geometry_source"] = "PATH_B_MULTI_VIEW", "measured"

    manifest["stages"]["01_input_validation"] = {"files": validated}
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
