"""COCO polygon and RLE annotation conversion utilities.

All successful conversions return a boolean NumPy array with shape ``(H, W)``.
Empty segmentations are represented by an all-false mask. Invalid non-empty
annotations raise :class:`AnnotationError` so callers can skip them while
retaining an audit message.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from pycocotools import mask as mask_utils
except ImportError as exc:  # pragma: no cover - exercised in environments without optional deps
    mask_utils = None
    _PYCOCOTOOLS_IMPORT_ERROR = exc
else:
    _PYCOCOTOOLS_IMPORT_ERROR = None


class AnnotationError(ValueError):
    """Raised when a non-empty COCO segmentation cannot be decoded."""


def _require_pycocotools() -> None:
    if mask_utils is None:
        raise ImportError(
            "pycocotools is required for COCO mask decoding; install requirements.txt"
        ) from _PYCOCOTOOLS_IMPORT_ERROR


def _empty_mask(height: int, width: int) -> np.ndarray:
    if height < 0 or width < 0:
        raise AnnotationError(f"Invalid mask dimensions: {(height, width)}")
    return np.zeros((height, width), dtype=bool)


def segmentation_to_mask(segmentation: Any, height: int, width: int) -> np.ndarray:
    """Convert a COCO polygon or RLE segmentation into a boolean mask.

    ``segmentation`` may be a list of polygons, one flattened polygon, or a
    COCO RLE dictionary. ``None`` and empty lists are treated as empty masks.
    """
    if segmentation is None or segmentation == [] or segmentation == "":
        return _empty_mask(height, width)
    _require_pycocotools()

    try:
        if isinstance(segmentation, dict):
            if "counts" not in segmentation:
                raise AnnotationError("RLE segmentation is missing 'counts'")
            rle = segmentation
            if isinstance(rle["counts"], list):
                rle = mask_utils.frPyObjects(rle, height, width)
            decoded = mask_utils.decode(rle)
        elif isinstance(segmentation, list):
            polygons = segmentation
            if polygons and all(isinstance(value, (int, float)) for value in polygons):
                polygons = [polygons]
            if not polygons:
                return _empty_mask(height, width)
            rles = mask_utils.frPyObjects(polygons, height, width)
            decoded = mask_utils.decode(rles)
        else:
            raise AnnotationError(f"Unsupported segmentation type: {type(segmentation).__name__}")
    except AnnotationError:
        raise
    except Exception as exc:
        raise AnnotationError(f"Could not decode segmentation: {exc}") from exc

    decoded_array = np.asarray(decoded)
    if decoded_array.ndim == 3:
        decoded_array = np.any(decoded_array, axis=2)
    if decoded_array.shape != (height, width):
        raise AnnotationError(
            f"Decoded mask shape {decoded_array.shape} does not match {(height, width)}"
        )
    return decoded_array.astype(bool, copy=False)


def bbox_xywh_to_xyxy(
    bbox: list[float] | tuple[float, ...],
    width: int | None = None,
    height: int | None = None,
) -> tuple[float, float, float, float]:
    """Convert COCO ``[x, y, width, height]`` to clipped XYXY coordinates."""
    if len(bbox) != 4:
        raise AnnotationError(f"bbox must contain four values, got {bbox!r}")
    values = np.asarray(bbox, dtype=float)
    if not np.isfinite(values).all() or values[2] <= 0 or values[3] <= 0:
        raise AnnotationError(f"Invalid bbox values: {bbox!r}")
    x1, y1 = values[:2]
    x2, y2 = x1 + values[2], y1 + values[3]
    if width is not None:
        x1, x2 = np.clip([x1, x2], 0, width)
    if height is not None:
        y1, y2 = np.clip([y1, y2], 0, height)
    if x2 <= x1 or y2 <= y1:
        raise AnnotationError(f"bbox is outside image after clipping: {bbox!r}")
    return float(x1), float(y1), float(x2), float(y2)


def mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the tight XYXY box for a mask, or ``None`` for an empty mask."""
    mask_array = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask_array)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
