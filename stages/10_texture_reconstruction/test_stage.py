import argparse, sys
from pathlib import Path
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    info = manifest["stages"].get("10_texture_reconstruction", {})

    errors = []
    for key in ("obj", "albedo"):
        if not Path(info.get(key, "")).exists():
            errors.append(f"Missing texture output: {key}")
    if not errors:
        with Image.open(info["albedo"]) as im:
            if im.width < 256 or im.height < 256:
                errors.append("Albedo texture resolution too small.")

    passed = len(errors) == 0
    write_report(job_dir, "10_texture_reconstruction", passed, info, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
