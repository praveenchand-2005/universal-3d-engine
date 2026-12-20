# Universal 3D Reconstruction Engine

Modular 13-stage 3D reconstruction pipeline with automatic path routing (Single Image, Multi-View, LiDAR, Video), isolated stage validation gates, and native C++17 geometry kernels.

## Architecture & Language Stack

| Stage | Module | Language | Responsibility |
| :--- | :--- | :--- | :--- |
| **Orchestrator** | `orchestrator/` | **Node.js** | Pipeline chaining, path routing, validation gates |
| **01** | Input Capture & Validation | **Python** | File/EXIF/video/cloud validation & path classification |
| **02** | Preprocessing | **Python** | Resize, CLAHE exposure correction, denoise, video keyframe filtering |
| **03** | Object Detection & Segmentation | **Python** | `rembg` / SAM 2 object masks (with GrabCut fallback) |
| **04** | Feature Extraction | **Python** | SIFT keypoints, descriptors, Canny edge maps |
| **05** | Depth & Camera Calibration | **Python** | Depth Anything V2 (Path A) or COLMAP SfM (Path B/D) |
| **06** | 2D Boundary & Geometry Analysis | **Python** | Contours, bounding boxes, solidity, Hough structural lines |
| **07** | 3D Point Cloud Generation | **Python** | Vectorized back-projection / COLMAP PLY / LiDAR ingestion |
| **08** | Point Cloud Registration & Fusion | **C++17** | Voxel-grid downsampling, centering, statistical outlier removal |
| **09** | Surface Reconstruction | **Python** | Open3D Screened Poisson reconstruction + density trimming |
| **10** | Details & Texture Reconstruction | **Python** | `xatlas` UV parametrization + 1024x1024 albedo baking |
| **11** | Mesh Optimization & Validation | **C++17** | Vertex welding, degenerate triangle stripping, normal recomputation |
| **12** | Final Model Export | **Python** | GLB, OBJ, PLY export with `geometry_source` provenance metadata |
| **13** | Real-Time Rendering | **JS (Three.js)** | Interactive WebGL inspector with FPS/triangle HUD & wireframe toggle |

## Quickstart

```bash
git clone https://github.com/praveenchand-2005/universal-3d-engine.git
cd universal-3d-engine

# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build C++17 geometry kernels (Stages 08 & 11)
cmake -S native/cpp_geom -B native/build
cmake --build native/build --config Release

# 3. Run Milestone 1 (Stages 01-05)
node orchestrator/pipeline.js --max-stage 5 ./samples/object.jpg

# 4. Run Full Pipeline (Stages 01-12)
node orchestrator/pipeline.js --max-stage 12 ./samples/object.jpg

# 5. Launch Stage 13 Three.js Viewer
npx serve -l 3000 .
# Open: http://localhost:3000/stages/13_viewer/index.html?model=/jobs/<job_id>/12_export/model.glb
```
