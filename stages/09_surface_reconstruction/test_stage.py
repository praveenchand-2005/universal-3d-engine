import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)
    info = manifest["stages"].get("09_surface_reconstruction", {})

    errors = []
    if not Path(info.get("mesh_ply", "")).exists():
        errors.append("raw_mesh.ply not found.")
    if info.get("triangles", 0) < 200:
        errors.append(f"Mesh triangle count too low: {info.get('triangles')}")

    passed = len(errors) == 0
    write_report(job_dir, "09_surface_reconstruction", passed, info, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
