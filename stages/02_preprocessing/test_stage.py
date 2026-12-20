import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    frames = manifest["stages"].get("02_preprocessing", {}).get("frames", [])

    errors = []
    if not frames:
        errors.append("No preprocessed frames produced.")
    for f in frames:
        if not Path(f["path"]).exists():
            errors.append(f"Missing output file: {f['path']}")
        if max(f["width"], f["height"]) > 1024:
            errors.append(f"Frame exceeds max dimension: {f['path']}")

    avg_sharp = sum(f["sharpness"] for f in frames) / max(1, len(frames))
    passed = len(errors) == 0
    write_report(job_dir, "02_preprocessing", passed, {"frame_count": len(frames), "avg_sharpness": round(avg_sharp, 2)}, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
