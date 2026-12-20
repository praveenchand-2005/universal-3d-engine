import argparse, sys
from pathlib import Path
import numpy as np
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    fused = manifest["stages"].get("08_registration_fusion", {}).get("ply")
    cloud_path = Path(fused) if fused else Path(manifest["stages"]["07_point_cloud"]["ply"])

    pcd = o3d.io.read_point_cloud(str(cloud_path))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(k=15)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    densities = np.asarray(densities)
    vertices_to_remove = densities < np.quantile(densities, 0.05)
    mesh.remove_vertices_by_mask(vertices_to_remove)
    mesh.compute_vertex_normals()

    out_dir = job_dir / "09_mesh"
    out_dir.mkdir(exist_ok=True)
    out_ply = out_dir / "raw_mesh.ply"
    o3d.io.write_triangle_mesh(str(out_ply), mesh, write_ascii=True)

    manifest["stages"]["09_surface_reconstruction"] = {
        "mesh_ply": str(out_ply),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles)
    }
    save_manifest(job_dir, manifest)

if __name__ == "__main__":
    main()
