import argparse, json, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest, write_report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    fused_ply = job_dir / "08_fused" / "fused.ply"
    meta_file = job_dir / "08_fused" / "meta.json"
    errors, meta = [], {}

    if not fused_ply.exists() or not meta_file.exists():
        errors.append("Stage 08 fused.ply or meta.json missing.")
    else:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("output_points", 0) < 300:
            errors.append(f"Too few points after fusion: {meta.get('output_points')}")
        manifest["stages"]["08_registration_fusion"] = {"ply": str(fused_ply), **meta}
        save_manifest(job_dir, manifest)

    passed = len(errors) == 0
    write_report(job_dir, "08_registration_fusion", passed, meta, errors)
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
