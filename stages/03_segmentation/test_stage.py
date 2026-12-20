import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    masks = manifest["stages"].get("03_segmentation", {}).get("masks", [])

    errors = []
    for m in masks:
        if not Path(m["mask"]).exists():
            errors.append(f"Missing mask: {m['mask']}")
        if not (0.02 <= m["coverage"] <= 0.98):
            errors.append(f"Abnormal mask coverage ({m['coverage']}) for {m['source']}")

    passed = len(errors) == 0 and len(masks) > 0
    write_report(job_dir, "03_segmentation", passed, {"mask_count": len(masks)}, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
