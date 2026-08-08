"""Unified box-prompt prediction interface for SAM-family models."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BoxPrediction:
    """One selected SAM prediction and its model outputs."""

    mask: np.ndarray
    score: float | None
    logits: np.ndarray | None


class BoxPromptPredictor:
    """Wrap the official ``SamPredictor`` behind a stable project interface."""

    def __init__(self, model: Any, multimask_output: bool = False) -> None:
        metadata = getattr(model, "zs_prompt_seg_metadata", {})
        predictor_module = str(metadata.get("predictor_module", "segment_anything"))
        try:
            SamPredictor = importlib.import_module(predictor_module).SamPredictor
        except ImportError as exc:
            raise ImportError(
                f"The predictor package {predictor_module!r} is unavailable."
            ) from exc
        self.model = model
        self.multimask_output = multimask_output
        self._predictor = SamPredictor(model)
        self._image_size: tuple[int, int] | None = None
        self._predict_kwargs = (
            {"hq_token_only": bool(metadata.get("hq_token_only", False))}
            if metadata.get("name") == "hq_sam"
            else {}
        )

    def set_image(self, image: np.ndarray | Image.Image) -> None:
        """Encode an RGB uint8 image for subsequent box predictions."""
        if isinstance(image, Image.Image):
            image_array = np.asarray(image.convert("RGB"))
        else:
            image_array = np.asarray(image)
        if image_array.ndim != 3 or image_array.shape[2] != 3:
            raise ValueError(f"Expected an RGB HxWx3 image, got shape {image_array.shape}")
        if image_array.dtype != np.uint8:
            raise TypeError(f"Expected uint8 RGB image, got dtype {image_array.dtype}")
        image_array = np.ascontiguousarray(image_array)
        self._predictor.set_image(image_array, image_format="RGB")
        self._image_size = (image_array.shape[0], image_array.shape[1])

    def predict_box(self, box_xyxy: list[float] | tuple[float, ...] | np.ndarray) -> BoxPrediction:
        """Predict one mask from an ``[x1, y1, x2, y2]`` box prompt."""
        if self._image_size is None:
            raise RuntimeError("set_image(image) must be called before predict_box(box_xyxy)")
        box = np.asarray(box_xyxy, dtype=np.float32).reshape(-1)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"Expected four finite XYXY values, got {box_xyxy!r}")
        height, width = self._image_size
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Box is empty after clipping: {box.tolist()}")

        masks, scores, logits = self._predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box,
            multimask_output=self.multimask_output,
            return_logits=False,
            **self._predict_kwargs,
        )
        selected = int(np.argmax(scores)) if len(scores) > 1 else 0
        return BoxPrediction(
            mask=np.asarray(masks[selected], dtype=bool),
            score=float(scores[selected]) if len(scores) else None,
            logits=np.asarray(logits[selected]) if len(logits) else None,
        )
