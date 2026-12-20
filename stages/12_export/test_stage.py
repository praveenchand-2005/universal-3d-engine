import argparse, sys
from pathlib import Path
import trimesh

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    info = manifest["stages"].get("12_export", {})

    errors = []
    glb = Path(info.get("glb", ""))
    if not glb.exists() or glb.stat().st_size == 0:
        errors.append("Exported GLB is missing or empty.")
    else:
        loaded = trimesh.load(str(glb))
        if loaded.is_empty:
            errors.append("Exported GLB loaded as empty geometry.")

    passed = len(errors) == 0
    write_report(job_dir, "12_export", passed, info, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
