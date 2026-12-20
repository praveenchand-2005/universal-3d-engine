import json
from pathlib import Path
from datetime import datetime, timezone

def load_manifest(job_dir: Path) -> dict:
    return json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))

def save_manifest(job_dir: Path, manifest: dict) -> None:
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

def write_report(job_dir: Path, stage_id: str, passed: bool, metrics: dict, errors=None) -> None:
    report = {
        "stage": stage_id,
        "status": "PASS" if passed else "FAIL",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "errors": errors or []
    }
    out = job_dir / "reports" / f"{stage_id}_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
