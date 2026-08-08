"""Convert the official VOC2012 validation split to COCO instance format.

The converter uses only ``ImageSets/Segmentation/val.txt`` as its image list.
Instance polygons come from ``SegmentationObject`` masks and category names
come from the corresponding VOC XML files.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError as exc:  # pragma: no cover - dependency check at runtime
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
VOC_CATEGORY_IDS = {name: index for index, name in enumerate(VOC_CLASSES, start=1)}


def _require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is required for VOC mask contour extraction; install requirements.txt"
        ) from _CV2_IMPORT_ERROR


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voc-root", default="data/VOCdevkit/VOC2012")
    parser.add_argument("--output", default="data/voc_2012_val.json")
    parser.add_argument("--min-area", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-count", type=int, default=3)
    parser.add_argument(
        "--check-output",
        default="outputs/visualizations/conversion_check",
    )
    return parser.parse_args()


def _read_val_ids(voc_root: Path) -> list[str]:
    split_file = voc_root / "ImageSets" / "Segmentation" / "val.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Validation split file not found: {split_file}")
    return [line.strip().split()[0] for line in split_file.read_text().splitlines() if line.strip()]


def _read_xml_objects(xml_path: Path) -> list[str]:
    if not xml_path.is_file():
        raise FileNotFoundError(f"VOC XML annotation not found: {xml_path}")
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML annotation: {xml_path}: {exc}") from exc
    return [name.text.strip() for name in root.findall("./object/name") if name.text and name.text.strip()]


def _mask_to_polygons(instance_mask: np.ndarray, min_area: int) -> tuple[list[list[int]], int, list[int]] | None:
    """Return COCO polygons, pixel area, and XYWH bbox for one instance mask."""
    _require_cv2()
    binary = (instance_mask.astype(np.uint8) > 0).astype(np.uint8)
    pixel_area = int(binary.sum())
    if pixel_area < min_area:
        return None
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[int]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area or len(contour) < 3:
            continue
        flattened = contour.reshape(-1, 2).astype(int).flatten().tolist()
        if len(flattened) >= 6:
            polygons.append(flattened)
    if not polygons:
        return None
    x, y, width, height = cv2.boundingRect(binary)
    return polygons, pixel_area, [int(x), int(y), int(width), int(height)]


def _convert_instance_mask(
    object_mask: np.ndarray,
    object_index: int,
    category_name: str,
    image_id: int,
    annotation_id: int,
    min_area: int,
) -> dict[str, Any] | None:
    instance_mask = object_mask == object_index
    converted = _mask_to_polygons(instance_mask, min_area)
    if converted is None or category_name not in VOC_CATEGORY_IDS:
        return None
    polygons, area, bbox = converted
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": VOC_CATEGORY_IDS[category_name],
        "bbox": bbox,
        "area": area,
        "segmentation": polygons,
        "iscrowd": 0,
    }


def _save_check_visualization(
    image: Image.Image,
    annotations: list[dict[str, Any]],
    object_mask: np.ndarray | None,
    output_path: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for conversion checks; install requirements.txt") from exc

    image_array = np.asarray(image)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image_array)
    axes[0].set_title("original image")
    axes[1].imshow(image_array)
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        axes[1].add_patch(
            plt.Rectangle((x, y), width, height, fill=False, color="red", linewidth=1.5)
        )
    axes[1].set_title(f"converted bboxes: {len(annotations)}")
    axes[2].imshow(image_array)
    if object_mask is not None:
        for annotation in annotations:
            instance_id = annotation["id"]
            # The annotation ID is not the object-mask label. Plot polygon contours instead.
            for polygon in annotation["segmentation"]:
                points = np.asarray(polygon, dtype=float).reshape(-1, 2)
                points = np.vstack([points, points[0]])
                axes[2].plot(points[:, 0], points[:, 1], color="lime", linewidth=1)
    axes[2].set_title("converted polygon contours")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def convert(voc_root: Path, output_path: Path, min_area: int, seed: int, check_count: int, check_output: Path) -> dict[str, Any]:
    """Convert the validation split and return the generated COCO payload."""
    _require_cv2()
    image_dir = voc_root / "JPEGImages"
    xml_dir = voc_root / "Annotations"
    object_dir = voc_root / "SegmentationObject"
    image_ids = _read_val_ids(voc_root)
    print("Using split:")
    print("Segmentation/val.txt")
    categories = [
        {"id": category_id, "name": name, "supercategory": "object"}
        for name, category_id in VOC_CATEGORY_IDS.items()
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    warnings: list[str] = []
    rng = random.Random(seed)
    check_names = set(rng.sample(image_ids, min(check_count, len(image_ids))))
    checks: list[tuple[str, Image.Image, list[dict[str, Any]], np.ndarray | None]] = []
    annotation_id = 1
    missing_masks = 0
    skipped_small = 0
    skipped_unknown = 0

    for image_id, image_name in enumerate(image_ids, start=1):
        image_path = image_dir / f"{image_name}.jpg"
        xml_path = xml_dir / f"{image_name}.xml"
        object_path = object_dir / f"{image_name}.png"
        if not image_path.is_file():
            warnings.append(f"missing image: {image_path}")
            continue
        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                width, height = image.size
        except OSError as exc:
            warnings.append(f"unreadable image {image_path}: {exc}")
            continue
        images.append({"id": image_id, "file_name": image_path.name, "width": width, "height": height})
        try:
            object_names = _read_xml_objects(xml_path)
        except (FileNotFoundError, ValueError) as exc:
            warnings.append(str(exc))
            object_names = []

        object_mask: np.ndarray | None = None
        if object_path.is_file():
            try:
                with Image.open(object_path) as opened_mask:
                    object_mask = np.asarray(opened_mask)
                if object_mask.shape != (height, width):
                    warnings.append(
                        f"mask size mismatch for {image_name}: {object_mask.shape} vs {(height, width)}"
                    )
                    object_mask = None
            except OSError as exc:
                warnings.append(f"unreadable object mask {object_path}: {exc}")
        else:
            missing_masks += 1
            warnings.append(f"missing object mask: {object_path}")

        image_annotations: list[dict[str, Any]] = []
        if object_mask is not None:
            for object_index in sorted(int(value) for value in np.unique(object_mask) if 0 < int(value) < 255):
                object_position = object_index - 1
                if object_position >= len(object_names):
                    warnings.append(f"no XML category for mask instance {object_index} in {image_name}")
                    skipped_unknown += 1
                    continue
                category_name = object_names[object_position]
                if category_name not in VOC_CATEGORY_IDS:
                    skipped_unknown += 1
                    warnings.append(f"unknown VOC category '{category_name}' in {image_name}")
                    continue
                converted = _convert_instance_mask(
                    object_mask, object_index, category_name, image_id, annotation_id, min_area
                )
                if converted is None:
                    skipped_small += 1
                    continue
                image_annotations.append(converted)
                annotations.append(converted)
                annotation_id += 1
        if image_name in check_names:
            checks.append((image_name, image.copy(), image_annotations, object_mask))

    for image_name, image, image_annotations, object_mask in checks:
        _save_check_visualization(
            image,
            image_annotations,
            object_mask,
            check_output / f"{image_name}_conversion.png",
        )

    payload = {
        "info": {
            "description": "PASCAL VOC 2012 validation split converted to COCO instance segmentation",
            "source_split": "ImageSets/Segmentation/val.txt",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"images: {len(images)}")
    print(f"annotations: {len(annotations)}")
    print(f"categories: {len(categories)}")
    print(f"missing object masks: {missing_masks}")
    print(f"skipped small instances: {skipped_small}")
    print(f"skipped unknown instances: {skipped_unknown}")
    print(f"warnings: {len(warnings)}")
    for warning in warnings[:10]:
        print(f"WARNING: {warning}")
    print(f"output: {output_path}")
    print(f"conversion checks: {check_output}")
    return payload


def main() -> int:
    args = _parse_args()
    convert(
        ROOT / args.voc_root,
        ROOT / args.output,
        args.min_area,
        args.seed,
        args.check_count,
        ROOT / args.check_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
