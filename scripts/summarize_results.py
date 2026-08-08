"""Prepare final tables and paper-ready hard-case assets from existing outputs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_sam import create_dataset, load_config, resolve_project_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--top-cases", type=int, default=6)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required result file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clean_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for model, filename in (("SAM", "sam_metrics.json"), ("HQ-SAM", "hq_sam_metrics.json")):
        global_metrics = _read_json(root / "metrics" / filename)["global"]
        rows.append(
            {
                "model": model,
                "num_instances": int(global_metrics["num_instances"]),
                "mIoU": float(global_metrics["mean_iou"]),
                "Boundary_IoU": float(global_metrics["mean_boundary_iou"]),
                "Boundary_Fscore": float(global_metrics["mean_boundary_fscore"]),
            }
        )
    return rows


def _noise_rows(root: Path) -> list[dict[str, Any]]:
    source_rows = _read_csv(root / "noise_experiment" / "noise_metrics.csv")
    return [
        {
            "model": row["model"],
            "noise_level": int(float(row["noise_level"])),
            "mIoU": float(row["mIoU"]),
            "Boundary_IoU": float(row["boundary_IoU"]),
            "Boundary_Fscore": float(row["boundary_Fscore"]),
        }
        for row in source_rows
    ]


def _select_paper_cases(
    hard_rows: list[dict[str, str]],
    records: dict[int, dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("--top-cases must be positive")
    ranked = sorted(
        hard_rows,
        key=lambda row: (
            -float(row["improvement"]),
            float(row["SAM_Boundary_IoU"]),
            int(row["image_id"]),
        ),
    )
    selected: list[dict[str, str]] = []
    used_categories: set[int] = set()
    used_images: set[int] = set()
    # First pass maximizes category and image diversity while retaining strong improvements.
    for row in ranked:
        category_id = int(row["category_id"])
        image_id = int(row["image_id"])
        if category_id in used_categories or image_id in used_images:
            continue
        selected.append(row)
        used_categories.add(category_id)
        used_images.add(image_id)
        if len(selected) == top_k:
            break
    # Fill any remaining slots by improvement rank.
    for row in ranked:
        if len(selected) == top_k:
            break
        if row not in selected:
            selected.append(row)

    output: list[dict[str, Any]] = []
    for index, row in enumerate(selected, start=1):
        image_id = int(row["image_id"])
        instance_id = int(row["instance_id"])
        source_image = Path(records[image_id]["image_path"])
        stem = f"case_{index:02d}_image_{image_id}_instance_{instance_id}"
        original_name = stem + source_image.suffix.lower()
        comparison_name = stem + "_comparison.png"
        output.append(
            {
                "rank": index,
                "image_id": image_id,
                "instance_id": instance_id,
                "category_id": int(row["category_id"]),
                "category_name": records[image_id].get("category_name"),
                "SAM_Boundary_IoU": float(row["SAM_Boundary_IoU"]),
                "HQ_Boundary_IoU": float(row["HQ_Boundary_IoU"]),
                "improvement": float(row["improvement"]),
                "SAM_mIoU": float(row["SAM_mIoU"]),
                "HQ_mIoU": float(row["HQ_mIoU"]),
                "selection_strategy": row.get("selection_strategy", ""),
                "source_image": str(source_image),
                "original_file": original_name,
                "comparison_file": comparison_name,
            }
        )
    return output


def _write_notes(path: Path) -> None:
    path.write_text(
        "# Paper Notes\n\n"
        "## Table 1: Clean Baseline Comparison\n\n"
        "Table 1 compares zero-shot SAM and HQ-SAM with identical ViT-H backbones and clean ground-truth box prompts on the 1,449-image validation split. We report instance-averaged mIoU, Boundary IoU, and Boundary F-score.\n\n"
        "## Table 2: Bounding-Box Noise Robustness\n\n"
        "Table 2 evaluates robustness to realistic prompt localization errors by perturbing each side of the ground-truth box by uniformly sampled offsets at 10% and 20% of the box dimensions. The same seed and noisy boxes are used for both models.\n\n"
        "## Figure 1: Qualitative Hard Cases\n\n"
        "Figure 1 presents representative cases selected for low SAM Boundary IoU and substantial HQ-SAM improvement. Each case shows the original image, ground-truth boundary, both predicted boundaries, and a color-coded boundary error comparison.\n",
        encoding="utf-8",
    )


def main() -> int:
    args = _parse_args()
    if args.top_cases <= 0:
        raise ValueError("--top-cases must be positive")
    config = load_config(resolve_project_path(args.config))
    output_root = ROOT / "outputs"
    final_dir = output_root / "final_tables"
    final_dir.mkdir(parents=True, exist_ok=True)

    clean_rows = _clean_rows(output_root)
    noise_rows = _noise_rows(output_root)
    _write_csv(
        final_dir / "clean_comparison.csv",
        ["model", "num_instances", "mIoU", "Boundary_IoU", "Boundary_Fscore"],
        clean_rows,
    )
    _write_csv(
        final_dir / "noise_robustness.csv",
        ["model", "noise_level", "mIoU", "Boundary_IoU", "Boundary_Fscore"],
        noise_rows,
    )

    dataset = create_dataset(config)
    records = {int(record["image_id"]): record for record in dataset}
    hard_rows = _read_csv(output_root / "failure_cases" / "hard_cases.csv")
    paper_cases = _select_paper_cases(hard_rows, records, args.top_cases)
    paper_dir = output_root / "failure_cases" / "paper_cases"
    paper_dir.mkdir(parents=True, exist_ok=True)
    for case in paper_cases:
        source = Path(case["source_image"])
        shutil.copy2(source, paper_dir / case["original_file"])
        comparison = output_root / "failure_cases" / "visualizations" / (
            f"image_{case['image_id']}_instance_{case['instance_id']}.png"
        )
        if comparison.is_file():
            shutil.copy2(comparison, paper_dir / case["comparison_file"])
        case.pop("source_image")
    _write_json(output_root / "failure_cases" / "paper_cases.json", paper_cases)
    _write_notes(final_dir / "paper_notes.md")

    final_summary = {
        "clean_baseline": clean_rows,
        "noise_robustness": noise_rows,
        "hard_case_recommendations": {
            "num_available": len(hard_rows),
            "num_selected": len(paper_cases),
            "file": "outputs/failure_cases/paper_cases.json",
        },
        "artifacts": {
            "clean_table": "outputs/final_tables/clean_comparison.csv",
            "noise_table": "outputs/final_tables/noise_robustness.csv",
            "paper_notes": "outputs/final_tables/paper_notes.md",
        },
    }
    _write_json(final_dir / "final_summary.json", final_summary)
    print(json.dumps({"clean_rows": len(clean_rows), "noise_rows": len(noise_rows), "paper_cases": len(paper_cases)}, indent=2))
    print(f"final_tables={final_dir}")
    print(f"paper_cases={output_root / 'failure_cases' / 'paper_cases'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
