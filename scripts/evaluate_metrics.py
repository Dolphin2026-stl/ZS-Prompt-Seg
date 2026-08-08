"""Compute instance-level SAM region and boundary metrics from saved masks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import boundary_f_score, boundary_iou, mask_iou


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks-dir", default="outputs/predictions/sam/masks")
    parser.add_argument("--results-file", default="outputs/predictions/sam/results.json")
    parser.add_argument("--output-dir", default="outputs/metrics")
    parser.add_argument("--model-name", default="sam")
    parser.add_argument("--boundary-width", type=int, default=5)
    return parser.parse_args()


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _load_prediction_index(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction index not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Prediction index must contain a JSON list: {path}")
    return payload


def evaluate_saved_masks(
    masks_dir: Path,
    results_file: Path,
    output_dir: Path,
    model_name: str,
    boundary_width: int = 5,
) -> dict[str, Any]:
    if boundary_width < 0:
        raise ValueError("--boundary-width must be non-negative")
    prediction_index = _load_prediction_index(results_file)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_instance: list[dict[str, Any]] = []
    for item in tqdm(prediction_index, desc=f"{model_name} metrics", unit="instance"):
        mask_path = masks_dir / Path(item["mask_file"]).name
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Mask file missing for image={item['image_id']} instance={item['instance_id']}: "
                f"{mask_path}"
            )
        with np.load(mask_path, allow_pickle=False) as masks:
            if "gt_mask" not in masks or "pred_mask" not in masks:
                raise ValueError(f"NPZ must contain gt_mask and pred_mask: {mask_path}")
            gt_mask = masks["gt_mask"]
            pred_mask = masks["pred_mask"]

        fscore = boundary_f_score(pred_mask, gt_mask, boundary_width)
        per_instance.append(
            {
                "image_id": int(item["image_id"]),
                "instance_id": int(item["instance_id"]),
                "category_id": int(item["category_id"]),
                "iou": mask_iou(pred_mask, gt_mask),
                "boundary_iou": boundary_iou(pred_mask, gt_mask, boundary_width),
                "boundary_fscore": fscore["fscore"],
            }
        )

    if not per_instance:
        raise RuntimeError("No prediction masks were indexed for metric evaluation")
    global_metrics = {
        "num_instances": len(per_instance),
        "mean_iou": float(np.mean([item["iou"] for item in per_instance])),
        "mean_boundary_iou": float(
            np.mean([item["boundary_iou"] for item in per_instance])
        ),
        "mean_boundary_fscore": float(
            np.mean([item["boundary_fscore"] for item in per_instance])
        ),
    }
    json_path = output_dir / f"{model_name}_metrics.json"
    csv_path = output_dir / f"{model_name}_metrics.csv"
    _write_json_atomic(
        json_path,
        {
            "protocol": {"boundary_width_pixels": boundary_width},
            "global": global_metrics,
            "per_instance": per_instance,
        },
    )
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        fieldnames = [
            "image_id",
            "instance_id",
            "category_id",
            "iou",
            "boundary_iou",
            "boundary_fscore",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_instance)

    return {
        "global": global_metrics,
        "json_path": json_path,
        "csv_path": csv_path,
    }


def main() -> int:
    args = _parse_args()
    report = evaluate_saved_masks(
        masks_dir=_project_path(args.masks_dir),
        results_file=_project_path(args.results_file),
        output_dir=_project_path(args.output_dir),
        model_name=args.model_name,
        boundary_width=args.boundary_width,
    )
    print(json.dumps(report["global"], indent=2))
    print(f"json={report['json_path']}")
    print(f"csv={report['csv_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
