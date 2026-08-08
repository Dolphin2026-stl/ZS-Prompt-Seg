"""Run SAM on one VOC instance and save image/box/mask diagnostics."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotations import bbox_xywh_to_xyxy
from src.predictor import BoxPromptPredictor
from evaluate_sam import create_dataset, create_model, load_config, resolve_project_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config = load_config(resolve_project_path(args.config))
    dataset = create_dataset(config)
    candidates = [
        (record, annotation)
        for record in dataset
        for annotation in record["annotations"]
        if annotation.get("valid")
    ]
    if not candidates:
        raise RuntimeError("No valid VOC instances are available for the SAM test")
    record, annotation = random.Random(args.seed).choice(candidates)
    image = np.asarray(dataset.load_image(record))
    box_xyxy = bbox_xywh_to_xyxy(
        annotation["bbox"], width=record["width"], height=record["height"]
    )
    model = create_model(config, args.checkpoint)
    predictor = BoxPromptPredictor(model, multimask_output=False)
    predictor.set_image(image)
    prediction = predictor.predict_box(box_xyxy)

    output_dir = resolve_project_path(
        config.get("outputs", {}).get("visualizations_dir", "outputs/visualizations")
    ) / "sam_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"image_{record['image_id']}_instance_{annotation['instance_id']}"
    Image.fromarray(prediction.mask.astype(np.uint8) * 255, mode="L").save(
        output_dir / f"{stem}_mask.png"
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("RGB image")
    axes[1].imshow(image)
    x1, y1, x2, y2 = box_xyxy
    axes[1].add_patch(
        plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=2)
    )
    axes[1].set_title("GT box prompt")
    axes[2].imshow(image)
    axes[2].imshow(np.ma.masked_where(~prediction.mask, prediction.mask), cmap="Greens", alpha=0.55)
    axes[2].set_title(f"SAM mask; score={prediction.score:.4f}")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure_path = output_dir / f"{stem}_test.png"
    figure.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"image_id={record['image_id']} instance_id={annotation['instance_id']}")
    print(f"bbox_xyxy={list(box_xyxy)} score={prediction.score}")
    print(f"mask_area={int(prediction.mask.sum())} visualization={figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
