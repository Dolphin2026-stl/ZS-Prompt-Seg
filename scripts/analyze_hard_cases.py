"""Select and visualize difficult SAM/HQ-SAM boundary cases."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_sam import create_dataset, load_config, resolve_project_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sam-csv", default="outputs/metrics/sam_metrics.csv")
    parser.add_argument("--hq-csv", default="outputs/metrics/hq_sam_metrics.csv")
    parser.add_argument("--output-dir", default="outputs/failure_cases")
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def _path(value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else ROOT / candidate


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_metrics(path: Path, model: str) -> dict[tuple[int, int], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {path}")
    output: dict[tuple[int, int], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            key = (int(row["image_id"]), int(row["instance_id"]))
            output[key] = {
                "image_id": key[0],
                "instance_id": key[1],
                "category_id": int(row["category_id"]),
                "miou": float(row["iou"]),
                "boundary_iou": float(row["boundary_iou"]),
                "boundary_fscore": float(row["boundary_fscore"]),
                "model": model,
            }
    return output


def _join_metrics(
    sam: dict[tuple[int, int], dict[str, Any]],
    hq: dict[tuple[int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    missing_hq = sorted(set(sam) - set(hq))
    missing_sam = sorted(set(hq) - set(sam))
    if missing_hq or missing_sam:
        raise ValueError(
            f"SAM/HQ-SAM metric keys differ: missing_hq={len(missing_hq)}, "
            f"missing_sam={len(missing_sam)}"
        )
    joined = []
    for key in sorted(sam):
        sam_item, hq_item = sam[key], hq[key]
        joined.append(
            {
                "image_id": key[0],
                "instance_id": key[1],
                "category_id": sam_item["category_id"],
                "sam_miou": sam_item["miou"],
                "hq_miou": hq_item["miou"],
                "sam_boundary_iou": sam_item["boundary_iou"],
                "hq_boundary_iou": hq_item["boundary_iou"],
                "sam_boundary_fscore": sam_item["boundary_fscore"],
                "hq_boundary_fscore": hq_item["boundary_fscore"],
                "improvement": hq_item["boundary_iou"] - sam_item["boundary_iou"],
            }
        )
    return joined


def _select_cases(rows: list[dict[str, Any]], top_k: int) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    if top_k <= 0:
        raise ValueError("--top-k must be positive")
    strategy_a = sorted(
        rows, key=lambda row: (row["sam_boundary_iou"], row["image_id"], row["instance_id"])
    )[:top_k]
    strategy_b = sorted(
        rows,
        key=lambda row: (-row["improvement"], row["sam_boundary_iou"], row["image_id"]),
    )[:top_k]
    sam_boundary_values = np.array([row["sam_boundary_iou"] for row in rows])
    improvements = np.array([row["improvement"] for row in rows])
    low_threshold = float(np.quantile(sam_boundary_values, 0.25))
    improvement_threshold = float(np.quantile(improvements, 0.75))
    strategy_c = [
        row
        for row in rows
        if row["sam_boundary_iou"] <= low_threshold
        and row["improvement"] >= max(0.0, improvement_threshold)
    ]
    strategy_c = sorted(
        strategy_c,
        key=lambda row: (-row["improvement"], row["sam_boundary_iou"], row["image_id"]),
    )[:top_k]
    return (
        {"A_low_sam_boundary": strategy_a, "B_largest_hq_improvement": strategy_b, "C_low_and_improved": strategy_c},
        {
            "sam_boundary_iou_q25": low_threshold,
            "improvement_q75": improvement_threshold,
        },
    )


def _boundary(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if not binary.any():
        return np.zeros_like(binary)
    eroded = cv2.erode(
        binary.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    return binary & ~eroded


def _case_row(row: dict[str, Any], strategies: list[str], visualization: str) -> dict[str, Any]:
    return {
        "image_id": row["image_id"],
        "instance_id": row["instance_id"],
        "category_id": row["category_id"],
        "SAM_Boundary_IoU": row["sam_boundary_iou"],
        "HQ_Boundary_IoU": row["hq_boundary_iou"],
        "improvement": row["improvement"],
        "SAM_mIoU": row["sam_miou"],
        "HQ_mIoU": row["hq_miou"],
        "selection_strategy": ";".join(strategies),
        "visualization": visualization,
    }


def _visualize_case(
    row: dict[str, Any],
    image_path: Path,
    sam_mask_path: Path,
    hq_mask_path: Path,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Image.open(image_path) as opened:
        image = np.asarray(opened.convert("RGB"))
    with np.load(sam_mask_path, allow_pickle=False) as sam_masks:
        gt_mask = sam_masks["gt_mask"].astype(bool)
        sam_mask = sam_masks["pred_mask"].astype(bool)
    with np.load(hq_mask_path, allow_pickle=False) as hq_masks:
        hq_mask = hq_masks["pred_mask"].astype(bool)
    gt_boundary = _boundary(gt_mask)
    sam_boundary = _boundary(sam_mask)
    hq_boundary = _boundary(hq_mask)

    figure, axes = plt.subplots(1, 5, figsize=(25, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[1].imshow(image)
    axes[1].contour(gt_boundary.astype(np.uint8), levels=[0.5], colors="lime", linewidths=2)
    axes[1].set_title("Ground Truth Boundary")
    axes[2].imshow(image)
    axes[2].contour(sam_boundary.astype(np.uint8), levels=[0.5], colors="red", linewidths=2)
    axes[2].set_title("SAM Prediction Boundary")
    axes[3].imshow(image)
    axes[3].contour(hq_boundary.astype(np.uint8), levels=[0.5], colors="blue", linewidths=2)
    axes[3].set_title("HQ-SAM Prediction Boundary")

    # Green is GT, red/blue are model-only boundary pixels.
    axes[4].imshow(image)
    axes[4].imshow(np.ma.masked_where(~gt_boundary, gt_boundary), cmap="Greens", alpha=0.35)
    axes[4].imshow(np.ma.masked_where(~(sam_boundary & ~gt_boundary), sam_boundary), cmap="Reds", alpha=0.55)
    axes[4].imshow(np.ma.masked_where(~(hq_boundary & ~gt_boundary), hq_boundary), cmap="Blues", alpha=0.55)
    axes[4].set_title("Error: GT green / SAM red / HQ blue")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"image={row['image_id']} instance={row['instance_id']} "
        f"Boundary IoU improvement={row['improvement']:+.4f}",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    args = _parse_args()
    config = load_config(_path(args.config))
    sam_metrics = _read_metrics(_path(args.sam_csv), "SAM")
    hq_metrics = _read_metrics(_path(args.hq_csv), "HQ-SAM")
    rows = _join_metrics(sam_metrics, hq_metrics)
    strategies, thresholds = _select_cases(rows, args.top_k)

    output_dir = _path(args.output_dir)
    visualization_dir = output_dir / "visualizations"
    visualization_dir.mkdir(parents=True, exist_ok=True)
    dataset = create_dataset(config)
    records = {int(record["image_id"]): record for record in dataset}
    sam_mask_dir = _path("outputs/predictions/sam/masks")
    hq_mask_dir = _path("outputs/predictions/hq_sam/masks")

    selected: dict[tuple[int, int], dict[str, Any]] = {}
    for strategy_name, strategy_rows in strategies.items():
        for row in strategy_rows:
            key = (row["image_id"], row["instance_id"])
            selected.setdefault(key, {"row": row, "strategies": []})["strategies"].append(strategy_name)

    hard_rows: list[dict[str, Any]] = []
    selected_json: list[dict[str, Any]] = []
    for key in sorted(selected):
        row = selected[key]["row"]
        stem = f"image_{row['image_id']}_instance_{row['instance_id']}"
        visualization_name = f"{stem}.png"
        case_row = _case_row(row, selected[key]["strategies"], visualization_name)
        hard_rows.append(case_row)
        selected_json.append(case_row)
        try:
            _visualize_case(
                row,
                Path(records[row["image_id"]]["image_path"]),
                sam_mask_dir / f"{stem}.npz",
                hq_mask_dir / f"{stem}.npz",
                visualization_dir / visualization_name,
            )
        except (FileNotFoundError, KeyError) as exc:
            case_row["visualization_error"] = str(exc)

    hard_csv_path = output_dir / "hard_cases.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    with hard_csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        fieldnames = [
            "image_id",
            "instance_id",
            "category_id",
            "SAM_Boundary_IoU",
            "HQ_Boundary_IoU",
            "improvement",
            "SAM_mIoU",
            "HQ_mIoU",
            "selection_strategy",
            "visualization",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(hard_rows)

    top_cases = {
        "selection_rules": {
            "strategy_a": f"Lowest SAM Boundary IoU, top {args.top_k}",
            "strategy_b": f"Largest HQ-SAM minus SAM Boundary IoU improvement, top {args.top_k}",
            "strategy_c": "SAM Boundary IoU <= q25 and improvement >= max(0, q75)",
            "thresholds": thresholds,
        },
        "counts": {name: len(value) for name, value in strategies.items()},
        "strategy_a": [_case_row(row, ["A_low_sam_boundary"], "") for row in strategies["A_low_sam_boundary"]],
        "strategy_b": [_case_row(row, ["B_largest_hq_improvement"], "") for row in strategies["B_largest_hq_improvement"]],
        "strategy_c": [_case_row(row, ["C_low_and_improved"], "") for row in strategies["C_low_and_improved"]],
        "selected_cases": selected_json,
    }
    _write_json_atomic(output_dir / "top_cases.json", top_cases)
    print(json.dumps({"joined_instances": len(rows), "selected_cases": len(hard_rows), "strategy_counts": top_cases["counts"]}, indent=2))
    print(f"hard_cases={hard_csv_path}")
    print(f"visualizations={visualization_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
