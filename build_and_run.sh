#!/usr/bin/env bash
set -e

cmake -S native/cpp_geom -B native/build
cmake --build native/build --config Release

node orchestrator/pipeline.js --max-stage 12 "$@"

echo "Launch viewer with: npx serve -l 3000 ."
echo "Open: http://localhost:3000/stages/13_viewer/index.html?model=/jobs/<job_id>/12_export/model.glb"
