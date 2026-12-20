import argparse, json, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    clean_ply = job_dir / "11_optimized" / "clean.ply"
    stats_file = job_dir / "11_optimized" / "stats.json"
    errors, stats = [], {}

    if not clean_ply.exists() or not stats_file.exists():
        errors.append("Stage 11 clean.ply or stats.json missing.")
    else:
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        if stats.get("triangles_after", 0) < 200:
            errors.append("Optimized mesh has too few triangles.")
        manifest["stages"]["11_mesh_optimization"] = {"ply": str(clean_ply), **stats}
        save_manifest(job_dir, manifest)

    passed = len(errors) == 0
    write_report(job_dir, "11_mesh_optimization", passed, stats, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
