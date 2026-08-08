"""PASCAL VOC 2012 images with COCO-format instance annotations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from .annotations import AnnotationError, bbox_xywh_to_xyxy


class DatasetFormatError(ValueError):
    """Raised when the COCO annotation file cannot be indexed."""


class VOC2012CocoDataset:
    """Index VOC JPEGImages and a COCO-format validation annotation file.

    ``__getitem__`` returns an image-level dictionary with ``image_id``,
    ``file_name``, ``image_path``, ``width``, ``height`` and ``annotations``.
    Invalid annotations remain in the record with ``valid=False`` so data
    quality problems are auditable rather than silently discarded.
    """

    def __init__(
        self,
        image_dir: str | Path,
        annotation_file: str | Path,
        split: str = "val",
        verify_images: bool = True,
    ) -> None:
        self.image_dir = Path(image_dir).expanduser()
        self.annotation_file = Path(annotation_file).expanduser()
        self.split = split
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self._records: list[dict[str, Any]] = []
        self._load(verify_images=verify_images)

    def _load(self, verify_images: bool) -> None:
        if not self.annotation_file.is_file():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        try:
            payload = json.loads(self.annotation_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetFormatError(f"Invalid JSON annotation file: {exc}") from exc
        if not isinstance(payload.get("images"), list) or not isinstance(payload.get("annotations"), list):
            raise DatasetFormatError("COCO file must contain 'images' and 'annotations' lists")

        categories = {
            int(category["id"]): str(category.get("name", category["id"]))
            for category in payload.get("categories", [])
            if isinstance(category, dict) and "id" in category
        }
        annotations_by_image: dict[int, list[dict[str, Any]]] = {}
        for annotation in payload["annotations"]:
            if not isinstance(annotation, dict) or "image_id" not in annotation:
                self.warnings.append("Skipped annotation without a valid image_id")
                continue
            try:
                image_id = int(annotation["image_id"])
            except (TypeError, ValueError):
                self.warnings.append(f"Skipped annotation with invalid image_id: {annotation!r}")
                continue
            annotations_by_image.setdefault(image_id, []).append(annotation)

        for image in payload["images"]:
            if not isinstance(image, dict) or "id" not in image or "file_name" not in image:
                self.warnings.append(f"Skipped malformed image record: {image!r}")
                continue
            image_id = int(image["id"])
            file_name = str(image["file_name"])
            image_path = self.image_dir / Path(file_name)
            width = int(image.get("width", 0))
            height = int(image.get("height", 0))
            if verify_images and image_path.is_file():
                try:
                    with Image.open(image_path) as opened:
                        actual_width, actual_height = opened.size
                    if (width, height) != (actual_width, actual_height):
                        self.warnings.append(
                            f"Image {image_id} metadata size {(width, height)} differs from file "
                            f"size {(actual_width, actual_height)}"
                        )
                        width, height = actual_width, actual_height
                except OSError as exc:
                    self.errors.append(f"Could not open image {image_path}: {exc}")
            elif verify_images:
                self.errors.append(f"Missing image for image_id={image_id}: {image_path}")

            record_annotations = [
                self._normalize_annotation(annotation, width, height, categories)
                for annotation in annotations_by_image.get(image_id, [])
            ]
            self._records.append(
                {
                    "image_id": image_id,
                    "file_name": file_name,
                    "image_path": image_path,
                    "width": width,
                    "height": height,
                    "annotations": record_annotations,
                }
            )

    def _normalize_annotation(
        self,
        annotation: dict[str, Any],
        width: int,
        height: int,
        categories: dict[int, str],
    ) -> dict[str, Any]:
        instance_id = annotation.get("id")
        category_id = annotation.get("category_id")
        category_name = categories.get(int(category_id), str(category_id)) if category_id is not None else "unknown"
        result: dict[str, Any] = {
            "instance_id": instance_id,
            "category_id": category_id,
            "category_name": category_name,
            "bbox": annotation.get("bbox"),
            "segmentation": annotation.get("segmentation"),
            "valid": True,
            "warnings": [],
        }
        bbox = result["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            result["valid"] = False
            result["warnings"].append("missing or malformed bbox")
        else:
            try:
                xyxy = bbox_xywh_to_xyxy(bbox, width=width, height=height)
                clipped = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]
                if list(map(float, bbox)) != clipped:
                    result["warnings"].append("bbox clipped to image bounds")
                result["bbox"] = clipped
            except (AnnotationError, TypeError, ValueError) as exc:
                result["valid"] = False
                result["warnings"].append(str(exc))
        if result["segmentation"] in (None, [], ""):
            result["valid"] = False
            result["warnings"].append("empty segmentation")
        if not result["valid"]:
            self.warnings.append(
                f"Invalid annotation instance_id={instance_id}: {'; '.join(result['warnings'])}"
            )
        return result

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._records[index]

    def validate(self) -> dict[str, list[str]]:
        """Return collected errors and warnings without changing the index."""
        return {"errors": list(self.errors), "warnings": list(self.warnings)}

    @staticmethod
    def load_image(record: dict[str, Any]):
        """Load one indexed image as an RGB PIL image."""
        image_path = Path(record["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image: {image_path}")
        try:
            with Image.open(image_path) as image:
                return image.convert("RGB")
        except OSError as exc:
            raise OSError(f"Could not read image {image_path}: {exc}") from exc
