import argparse, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "04_features"
    out_dir.mkdir(exist_ok=True)
    sift = cv2.SIFT_create(nfeatures=2000)
    records = []

    for m in manifest["stages"]["03_segmentation"]["masks"]:
        gray = cv2.imread(m["source"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(m["mask"], cv2.IMREAD_GRAYSCALE)
        kps, desc = sift.detectAndCompute(gray, mask)
        edges = cv2.Canny(gray, 80, 180) & mask

        stem = Path(m["source"]).stem
        feat_path = out_dir / f"{stem}_features.npz"
        edge_path = out_dir / f"{stem}_edges.png"
        pts = np.array([kp.pt for kp in kps], dtype=np.float32) if kps else np.empty((0, 2), dtype=np.float32)
        np.savez_compressed(feat_path, keypoints=pts, descriptors=desc if desc is not None else np.empty((0, 128)))
        cv2.imwrite(str(edge_path), edges)

        records.append({
            "source": m["source"], "features": str(feat_path),
            "edges": str(edge_path), "keypoint_count": len(kps)
        })

    manifest["stages"]["04_feature_extraction"] = {"items": records}
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
