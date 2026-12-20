import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    items = manifest["stages"].get("04_feature_extraction", {}).get("items", [])

    errors = [f"Low keypoints ({i['keypoint_count']}) on {i['source']}" for i in items if i["keypoint_count"] < 20]
    passed = len(errors) == 0 and len(items) > 0
    write_report(job_dir, "04_feature_extraction", passed, {"frames": len(items), "min_kps": min((i["keypoint_count"] for i in items), default=0)}, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
