import argparse, sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    info = manifest["stages"].get("05_depth_calibration", {})

    errors = []
    if info.get("mode") == "single_image_depth":
        arr = np.load(info["depth_npy"])
        if not np.isfinite(arr).all():
            errors.append("Depth map contains NaN or Inf values.")
        if float(arr.std()) < 1e-3:
            errors.append("Depth map is flat (zero variance).")
    elif info.get("mode") == "colmap_sfm":
        if not any(Path(info["sparse_dir"]).rglob("cameras.bin")):
            errors.append("COLMAP failed to reconstruct camera poses.")
    else:
        errors.append("Stage 05 output missing.")

    passed = len(errors) == 0
    write_report(job_dir, "05_depth_calibration", passed, info, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
