import argparse, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.stage_io import load_manifest, save_manifest


def analyze_masks_and_classify(manifest: dict) -> dict:
    masks = manifest.get("stages", {}).get("03_segmentation", {}).get("masks", [])
    items = []

    for m in masks:
        rgba_path = Path(m.get("rgba", ""))
        mask_path = Path(m.get("mask", ""))
        img_path = mask_path if mask_path.exists() else rgba_path
        if not img_path.exists():
            continue

        arr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            continue

        if arr.ndim == 3 and arr.shape[2] == 4:
            binary = arr[:, :, 3] > 20
        elif arr.ndim == 3:
            binary = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) > 20
        else:
            binary = arr > 20

        ys, xs = np.where(binary)
        area_px = int(len(xs))
        if area_px == 0:
            x, y, w, h = 0, 0, 0, 0
        else:
            x = int(xs.min())
            y = int(ys.min())
            w = int(xs.max() - xs.min() + 1)
            h = int(ys.max() - ys.min() + 1)

        items.append({
            "mask": str(mask_path if mask_path.exists() else rgba_path),
            "area_px": area_px,
            "bbox": {"x": x, "y": y, "w": w, "h": h},
        })

    # Scene vs Object auto-routing
    if manifest.get("input_path") != "PATH_A_SINGLE_IMAGE":
        classification = {"scene_mode": "multiview", "confidence": 1.0, "reason": "multi_image_or_video"}
    elif not masks:
        classification = {"scene_mode": "scene", "confidence": 0.85, "reason": "no_foreground_mask"}
    else:
        rgba = cv2.imread(str(masks[0]["rgba"]), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim < 3 or rgba.shape[2] < 4:
            classification = {"scene_mode": "scene", "confidence": 0.8, "reason": "no_alpha_channel"}
        else:
            H, W = rgba.shape[:2]
            alpha = rgba[:, :, 3] > 20
            fg_ratio = float(alpha.mean())
            border = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
            border_touch = float(border.mean())
            ys, xs = np.where(alpha)
            if len(xs) < 100:
                classification = {"scene_mode": "scene", "confidence": 0.9, "reason": "tiny_mask"}
            else:
                bw = float(xs.max() - xs.min() + 1) / W
                bh = float(ys.max() - ys.min() + 1) / H
                solidity = fg_ratio / max(bw * bh, 1e-6)
                is_scene = (
                    border_touch > 0.30
                    or fg_ratio > 0.72
                    or (bw > 0.92 and bh > 0.75)
                    or (W / max(H, 1) > 1.45 and border_touch > 0.18)
                )
                classification = {
                    "scene_mode": "scene" if is_scene else "object",
                    "fg_ratio": round(fg_ratio, 4),
                    "border_touch_ratio": round(border_touch, 4),
                    "solidity": round(solidity, 4),
                    "bbox_w_ratio": round(bw, 4),
                    "bbox_h_ratio": round(bh, 4),
                    "aspect_ratio": round(W / max(H, 1), 4),
                }

    return {
        "analyzed_masks": len(items),
        "items": items,
        **classification,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    job_dir = Path(parser.parse_args().job_dir)
    manifest = load_manifest(job_dir)

    manifest["stages"]["06_geometry_analysis"] = analyze_masks_and_classify(manifest)
    save_manifest(job_dir, manifest)


if __name__ == "__main__":
    main()
