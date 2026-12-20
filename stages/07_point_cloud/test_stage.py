import argparse, sys
from pathlib import Path
import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    info = manifest["stages"].get("07_point_cloud", {})

    errors = []
    ply_path = Path(info.get("ply", ""))
    if not ply_path.exists():
        errors.append("Point cloud PLY missing.")
    else:
        pcd = o3d.io.read_point_cloud(str(ply_path))
        pts = np.asarray(pcd.points)
        if len(pts) < 500:
            errors.append(f"Point cloud too sparse ({len(pts)} points).")
        if not np.isfinite(pts).all():
            errors.append("Point cloud contains NaN/Inf coordinates.")

    passed = len(errors) == 0
    write_report(job_dir, "07_point_cloud", passed, info, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
