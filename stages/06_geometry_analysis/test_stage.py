import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    items = manifest["stages"].get("06_geometry_analysis", {}).get("items", [])

    errors = []
    for it in items:
        if it["area_px"] <= 100:
            errors.append(f"Degenerate contour area ({it['area_px']}) in {it['mask']}")
        if it["bbox"]["w"] <= 0 or it["bbox"]["h"] <= 0:
            errors.append(f"Invalid bounding box in {it['mask']}")

    passed = len(errors) == 0 and len(items) > 0
    write_report(job_dir, "06_geometry_analysis", passed, {"analyzed_masks": len(items)}, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
