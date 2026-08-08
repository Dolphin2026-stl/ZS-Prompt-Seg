"""Binary region and boundary metrics for segmentation evaluation.

Boundary metrics extract a one-pixel inner boundary from each mask and use a
circular dilation with the configured pixel radius as the matching tolerance.
When both compared sets are empty the score is 1.0; when only one is empty the
score is 0.0.
"""

from __future__ import annotations

import numpy as np
import cv2


def _validate_masks(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred_mask)
    gt = np.asarray(gt_mask)
    if pred.ndim != 2 or gt.ndim != 2:
        raise ValueError(f"Masks must be 2D, got pred={pred.shape}, gt={gt.shape}")
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes must match, got pred={pred.shape}, gt={gt.shape}")
    return pred.astype(bool, copy=False), gt.astype(bool, copy=False)


def _validate_boundary_width(boundary_width: int) -> int:
    if isinstance(boundary_width, bool) or not isinstance(boundary_width, (int, np.integer)):
        raise TypeError("boundary_width must be an integer number of pixels")
    if boundary_width < 0:
        raise ValueError("boundary_width must be non-negative")
    return int(boundary_width)


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = cv2.erode(
        mask.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return mask & ~eroded


def _disk(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def _dilate_boundary(boundary: np.ndarray, radius: int) -> np.ndarray:
    if radius == 0 or not boundary.any():
        return boundary.copy()
    return cv2.dilate(
        boundary.astype(np.uint8),
        _disk(radius).astype(np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Return standard binary intersection-over-union.

    Two empty masks are treated as a perfect match and return 1.0.
    """
    pred, gt = _validate_masks(pred_mask, gt_mask)
    union = np.count_nonzero(pred | gt)
    if union == 0:
        return 1.0
    intersection = np.count_nonzero(pred & gt)
    return float(intersection / union)


def boundary_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    boundary_width: int = 5,
) -> float:
    """Return IoU between boundary tolerance bands.

    A one-pixel boundary is extracted from each mask and dilated by
    ``boundary_width`` pixels using an Euclidean disk. This makes the metric
    sensitive to contour agreement while allowing the configured localization
    tolerance.
    """
    pred, gt = _validate_masks(pred_mask, gt_mask)
    width = _validate_boundary_width(boundary_width)
    pred_boundary = _mask_boundary(pred)
    gt_boundary = _mask_boundary(gt)
    pred_band = _dilate_boundary(pred_boundary, width)
    gt_band = _dilate_boundary(gt_boundary, width)
    union = np.count_nonzero(pred_band | gt_band)
    if union == 0:
        return 1.0
    intersection = np.count_nonzero(pred_band & gt_band)
    return float(intersection / union)


def boundary_f_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    boundary_width: int = 5,
) -> dict[str, float]:
    """Return boundary precision, recall, and F1 with pixel tolerance.

    Predicted boundary pixels count as precise when they lie within the dilated
    GT boundary. GT boundary pixels count as recalled when they lie within the
    dilated predicted boundary.
    """
    pred, gt = _validate_masks(pred_mask, gt_mask)
    width = _validate_boundary_width(boundary_width)
    pred_boundary = _mask_boundary(pred)
    gt_boundary = _mask_boundary(gt)
    pred_count = np.count_nonzero(pred_boundary)
    gt_count = np.count_nonzero(gt_boundary)

    if pred_count == 0 and gt_count == 0:
        return {"precision": 1.0, "recall": 1.0, "fscore": 1.0}
    if pred_count == 0 or gt_count == 0:
        return {"precision": 0.0, "recall": 0.0, "fscore": 0.0}

    gt_tolerance = _dilate_boundary(gt_boundary, width)
    pred_tolerance = _dilate_boundary(pred_boundary, width)
    precision = np.count_nonzero(pred_boundary & gt_tolerance) / pred_count
    recall = np.count_nonzero(gt_boundary & pred_tolerance) / gt_count
    denominator = precision + recall
    fscore = 2.0 * precision * recall / denominator if denominator else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "fscore": float(fscore),
    }
