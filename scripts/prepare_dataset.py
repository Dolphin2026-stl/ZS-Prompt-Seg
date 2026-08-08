"""Validate five VOC/COCO samples and save dataset-check visualizations."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotations import AnnotationError, segmentation_to_mask
from src.dataset import VOC2012CocoDataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default=None, help="VOC JPEGImages directory")
    parser.add_argument("--annotation-file", default=None, help="COCO annotation JSON")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/visualizations/dataset_check")
    return parser.parse_args()


def _config_paths(config_path: Path) -> tuple[str, str]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is used") from exc
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    dataset = config.get("dataset", {})
    return str(dataset.get("image_dir", "")), str(dataset.get("annotation_file", ""))


def _draw_sample(record: dict, dataset: VOC2012CocoDataset, output_dir: Path) -> dict[str, int]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for dataset visualizations; install requirements.txt"
        ) from exc
    image = np.asarray(dataset.load_image(record))
    height, width = record["height"], record["width"]
    valid_annotations = [annotation for annotation in record["annotations"] if annotation.get("valid")]
    masks: list[np.ndarray] = []
    for annotation in valid_annotations:
        try:
            masks.append(segmentation_to_mask(annotation["segmentation"], height, width))
        except (AnnotationError, ImportError) as exc:
            annotation["valid"] = False
            annotation.setdefault("warnings", []).append(str(exc))

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title(f"image {record['image_id']}")
    axes[1].imshow(image)
    for annotation in valid_annotations:
        if annotation.get("bbox") is None:
            continue
        x, y, box_width, box_height = annotation["bbox"]
        axes[1].add_patch(plt.Rectangle((x, y), box_width, box_height, fill=False, color="red", linewidth=1.5))
    axes[1].set_title(f"bboxes: {len(record['annotations'])}")
    axes[2].imshow(image)
    for mask in masks:
        contour = np.ma.masked_where(~mask, mask)
        axes[2].contour(contour, levels=[0.5], colors="lime", linewidths=1)
    axes[2].set_title(f"GT contours; mask area: {sum(int(mask.sum()) for mask in masks)}")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()

    stem = f"image_{record['image_id']}"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}_check.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    # Separate artifacts make the required image, bbox, and contour views easy to inspect.
    for index, title in enumerate(("image", "bbox", "gt_mask_contour")):
        single, axis = plt.subplots(figsize=(6, 5))
        axis.imshow(axes[index].get_images()[0].get_array() if axes[index].get_images() else image)
        if index == 1:
            for annotation in valid_annotations:
                if annotation.get("bbox") is not None:
                    x, y, box_width, box_height = annotation["bbox"]
                    axis.add_patch(plt.Rectangle((x, y), box_width, box_height, fill=False, color="red", linewidth=1.5))
        elif index == 2:
            for mask in masks:
                axis.contour(np.ma.masked_where(~mask, mask), levels=[0.5], colors="lime", linewidths=1)
        axis.set_title(title)
        axis.axis("off")
        single.savefig(output_dir / f"{stem}_{title}.png", dpi=150, bbox_inches="tight")
        plt.close(single)

    return {
        "instance_count": len(record["annotations"]),
        "bbox_count": sum(annotation.get("bbox") is not None for annotation in record["annotations"]),
        "mask_area": sum(int(mask.sum()) for mask in masks),
    }


def main() -> int:
    args = _parse_args()
    image_dir, annotation_file = _config_paths(ROOT / args.config)
    image_dir = args.image_dir or image_dir
    annotation_file = args.annotation_file or annotation_file
    if not image_dir or not annotation_file:
        raise SystemExit(
            "Dataset paths are empty. Set dataset.image_dir and dataset.annotation_file "
            "in configs/default.yaml or pass --image-dir and --annotation-file."
        )
    dataset = VOC2012CocoDataset(image_dir, annotation_file)
    if not len(dataset):
        raise SystemExit("No image records found in the annotation file.")
    sample_count = min(args.num_samples, len(dataset))
    rng = random.Random(args.seed)
    selected = rng.sample(range(len(dataset)), sample_count)
    output_dir = ROOT / args.output_dir
    failed_samples = 0
    for index in selected:
        record = dataset[index]
        try:
            summary = _draw_sample(record, dataset, output_dir)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            failed_samples += 1
            print(f"ERROR: image_id={record['image_id']} validation failed: {exc}")
            continue
        print(
            f"image_id={record['image_id']} size=({record['width']},{record['height']}) "
            f"instances={summary['instance_count']} bboxes={summary['bbox_count']} "
            f"mask_area={summary['mask_area']}"
        )
    validation = dataset.validate()
    print(f"dataset_images={len(dataset)} samples_checked={sample_count} failed_samples={failed_samples}")
    print(f"errors={len(validation['errors'])} warnings={len(validation['warnings'])}")
    for message in validation["errors"][:10]:
        print(f"ERROR: {message}")
    for message in validation["warnings"][:10]:
        print(f"WARNING: {message}")
    print(f"visualization_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
