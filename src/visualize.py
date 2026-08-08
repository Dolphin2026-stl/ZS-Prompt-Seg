"""Visualization interfaces for masks, boundaries, and difficult cases."""

from pathlib import Path


def save_mask_overlay(image, gt_mask, pred_mask, output_path: str | Path) -> None:
    """Save an image/GT/prediction overlay."""
    # TODO: implement deterministic colors and legends.
    raise NotImplementedError


def save_boundary_comparison(image, gt_mask, sam_mask, hq_sam_mask, output_path: str | Path) -> None:
    """Save side-by-side boundary comparisons for the two models."""
    # TODO: add boundary-error visualization.
    raise NotImplementedError
