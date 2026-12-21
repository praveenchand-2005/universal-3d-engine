import argparse, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def classify_scene_vs_object(manifest: dict) -> dict:
    """Automatically classify PATH_A_SINGLE_IMAGE as 'object' or 'scene' using mask & depth statistics."""
    if manifest.get("input_path") != "PATH_A_SINGLE_IMAGE":
        return {"scene_mode": "multiview", "confidence": 1.0, "reason": "multi_image_or_video"}

    masks = manifest.get("stages", {}).get("03_segmentation", {}).get("masks", [])
    if not masks:
        return {"scene_mode": "scene", "confidence": 0.85, "reason": "no_foreground_mask"}

    rgba_path = Path(masks[0]["rgba"])
    if not rgba_path.exists():
        return {"scene_mode": "scene", "confidence": 0.8, "reason": "missing_rgba"}

    rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape[2] < 4:
        return {"scene_mode": "scene", "confidence": 0.8, "reason": "no_alpha_channel"}

    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3] > 20
    fg_ratio = float(alpha.mean())

    # Check how much foreground touches the image border (scenes bleed to edges; isolated objects usually don't)
    border_pixels = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    border_touch_ratio = float(border_pixels.mean())

    # Check bounding-box aspect & solidity
    ys, xs = np.where(alpha)
    if len(xs) < 100:
        return {"scene_mode": "scene", "confidence": 0.9, "reason": "tiny_mask"}

    bw = float(xs.max() - xs.min() + 1) / w
    bh = float(ys.max() - ys.min() + 1) / h
    bbox_area = max(bw * bh, 1e-6)
    solidity = fg_ratio / bbox_area

    # Edge-bleeding, very wide/tall, or high-coverage frames are usually architectural/landscape scenes
    is_scene = (
        border_touch_ratio > 0.30
        or fg_ratio > 0.72
        or (bw > 0.92 and bh > 0.75)
        or (w / max(h, 1) > 1.45 and border_touch_ratio > 0.18)
    )

    mode = "scene" if is_scene else "object"
    return {
        "scene_mode": mode,
        "fg_ratio": round(fg_ratio, 4),
        "border_touch_ratio": round(border_touch_ratio, 4),
        "solidity": round(solidity, 4),
        "bbox_w_ratio": round(bw, 4),
        "bbox_h_ratio": round(bh, 4),
        "aspect_ratio": round(w / max(h, 1), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    masks = manifest.get("stages", {}).get("03_segmentation", {}).get("masks", [])
    classification = classify_scene_vs_object(manifest)

    manifest["stages"]["06_geometry_analysis"] = {
        "analyzed_masks": len(masks),
        **classification,
    }
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
