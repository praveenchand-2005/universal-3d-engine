import argparse, sys
from pathlib import Path
import trimesh

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    textured_obj = manifest["stages"].get("10_texture_reconstruction", {}).get("obj")
    opt_ply = manifest["stages"].get("11_mesh_optimization", {}).get("ply")
    src = textured_obj if (textured_obj and Path(textured_obj).exists()) else opt_ply

    mesh = trimesh.load(src, force="mesh")
    mesh.metadata["geometry_source"] = manifest.get("geometry_source", "unknown")
    mesh.metadata["input_path"] = manifest.get("input_path", "unknown")

    out_dir = job_dir / "12_export"
    out_dir.mkdir(exist_ok=True)
    glb_path = out_dir / "model.glb"
    obj_path = out_dir / "model.obj"
    ply_path = out_dir / "model.ply"

    mesh.export(glb_path)
    mesh.export(obj_path)
    mesh.export(ply_path)

    manifest["stages"]["12_export"] = {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "ply": str(ply_path),
        "glb_bytes": glb_path.stat().st_size
    }
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
