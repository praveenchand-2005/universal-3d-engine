import argparse, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def backproject_single_image(rgb_path: Path, mask_path: Path, depth_npy: Path, out_ply: Path) -> int:
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 128
    depth = np.load(depth_npy).astype(np.float32)

    h, w = depth.shape
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h))
        mask = cv2.resize(mask.astype(np.uint8), (w, h)) > 0

    d_min, d_max = float(depth[mask].min()), float(depth[mask].max())
    z = 0.5 + 2.0 * (1.0 - (depth - d_min) / (d_max - d_min + 1e-6))

    fx = fy = 0.9 * max(w, h)
    cx, cy = w / 2.0, h / 2.0
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))

    X = (uu[mask] - cx) * z[mask] / fx
    Y = -(vv[mask] - cy) * z[mask] / fy
    Z = -z[mask]

    pts = np.stack([X, Y, Z], axis=-1)
    cols = rgb[mask].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    o3d.io.write_point_cloud(str(out_ply), pcd, write_ascii=True)
    return len(pts)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    out_dir = job_dir / "07_point_cloud"
    out_dir.mkdir(exist_ok=True)
    out_ply = out_dir / "cloud.ply"
    path_type = manifest["input_path"]

    if path_type == "PATH_A_SINGLE_IMAGE":
        m = manifest["stages"]["03_segmentation"]["masks"][0]
        depth_npy = Path(manifest["stages"]["05_depth_calibration"]["depth_npy"])
        count = backproject_single_image(Path(m["source"]), Path(m["mask"]), depth_npy, out_ply)
    elif path_type == "PATH_C_LIDAR":
        raw_cloud = Path(manifest["stages"]["01_input_validation"]["files"][0]["path"])
        pcd = o3d.io.read_point_cloud(str(raw_cloud))
        o3d.io.write_point_cloud(str(out_ply), pcd, write_ascii=True)
        count = len(pcd.points)
    else:
        sparse_root = Path(manifest["stages"]["05_depth_calibration"]["sparse_dir"])
        model_dir = next(p.parent for p in sparse_root.rglob("cameras.bin"))
        subprocess.run([
            "colmap", "model_converter",
            "--input_path", str(model_dir),
            "--output_path", str(out_ply),
            "--output_type", "PLY"
        ], check=True)
        pcd = o3d.io.read_point_cloud(str(out_ply))
        o3d.io.write_point_cloud(str(out_ply), pcd, write_ascii=True)
        count = len(pcd.points)

    manifest["stages"]["07_point_cloud"] = {
        "ply": str(out_ply),
        "point_count": count,
        "geometry_source": manifest["geometry_source"]
    }
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
