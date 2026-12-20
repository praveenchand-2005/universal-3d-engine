import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def analyze_mask(mask_path: Path, out_dir: Path) -> dict:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"No contours found in {mask_path}")

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    x, y, w, h = cv2.boundingRect(largest)
    hull = cv2.convexHull(largest)
    solidity = area / max(1.0, float(cv2.contourArea(hull)))

    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=25, maxLineGap=10)
    line_count = 0 if lines is None else len(lines)

    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis, [largest], -1, (0, 255, 0), 2)
    cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 160, 0), 2)
    overlay_path = out_dir / f"{mask_path.stem}_geom.png"
    cv2.imwrite(str(overlay_path), vis)

    return {
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "bbox": {"x": x, "y": y, "w": w, "h": h},
        "aspect_ratio": round(w / max(1, h), 4),
        "area_px": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "solidity": round(solidity, 4),
        "structural_lines": line_count
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "06_geometry"
    out_dir.mkdir(exist_ok=True)
    results = [analyze_mask(Path(m["mask"]), out_dir) for m in manifest["stages"]["03_segmentation"]["masks"]]

    json_path = out_dir / "geometry.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    manifest["stages"]["06_geometry_analysis"] = {"summary": str(json_path), "items": results}
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
