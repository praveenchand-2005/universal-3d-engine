import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    files = manifest["stages"].get("01_input_validation", {}).get("files", [])
    errors = []
    if not files:
        errors.append("No validated input files recorded.")
    if manifest.get("input_path") is None:
        errors.append("input_path was not classified.")
    for f in files:
        if f["type"] == "image" and (f["width"] < 64 or f["height"] < 64):
            errors.append(f"Image too small: {f['path']}")

    passed = len(errors) == 0
    write_report(job_dir, "01_input_validation", passed, {"file_count": len(files), "path": manifest.get("input_path")}, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
