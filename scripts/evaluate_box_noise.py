"""Run SAM/HQ-SAM robustness evaluation with reproducible noisy box prompts."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import boundary_f_score, boundary_iou, mask_iou
from src.models import ModelConfig, gpu_memory_info, load_hq_sam, load_model
from src.predictor import BoxPromptPredictor
from evaluate_sam import (
    _peak_gpu_memory,
    _reset_peak_memory,
    _synchronize,
    create_dataset,
    load_config,
    resolve_project_path,
)
from evaluate_hq_sam import create_hq_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.10, 0.20])
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--hq-checkpoint", default=None)
    parser.add_argument("--hq-source-dir", default=None)
    return parser.parse_args()


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _create_sam_model(config: dict, checkpoint_override: str | None):
    model_config = config.get("model", {})
    checkpoint_value = checkpoint_override or model_config.get("checkpoint", "")
    checkpoint = resolve_project_path(checkpoint_value) if checkpoint_value else Path("")
    return load_model(
        ModelConfig(
            name=model_config.get("name", "sam"),
            backbone=model_config.get("backbone", "vit_h"),
            checkpoint=str(checkpoint),
            device=model_config.get("device", "auto"),
            use_fp16=bool(model_config.get("use_fp16", False)),
            min_free_memory_gb=float(model_config.get("min_free_memory_gb", 6.0)),
        )
    )


def _clip_box(box: np.ndarray, width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = box.astype(float)
    x1, x2 = np.clip([x1, x2], 0.0, float(width))
    y1, y2 = np.clip([y1, y2], 0.0, float(height))
    if x2 <= x1:
        center = float(np.clip((x1 + x2) / 2.0, 0.0, float(width)))
        x1, x2 = max(0.0, center - 0.5), min(float(width), center + 0.5)
    if y2 <= y1:
        center = float(np.clip((y1 + y2) / 2.0, 0.0, float(height)))
        y1, y2 = max(0.0, center - 0.5), min(float(height), center + 0.5)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Could not make a valid clipped box from {box.tolist()}")
    return [float(x1), float(y1), float(x2), float(y2)]


def _make_noisy_box(
    clean_box: list[float], noise_level: float, width: int, height: int, rng: np.random.Generator
) -> list[float]:
    x1, y1, x2, y2 = map(float, clean_box)
    box_width, box_height = x2 - x1, y2 - y1
    offsets = rng.uniform(-noise_level, noise_level, size=4)
    noisy = np.array(
        [
            x1 + offsets[0] * box_width,
            y1 + offsets[2] * box_height,
            x2 + offsets[1] * box_width,
            y2 + offsets[3] * box_height,
        ],
        dtype=float,
    )
    return _clip_box(noisy, width, height)


def _gpu_log(device: str) -> str:
    memory = gpu_memory_info(device)
    if memory is None:
        return "gpu=cpu"
    return (
        f"gpu_free={memory['free_gb']:.2f}GiB "
        f"gpu_allocated={memory['allocated_gb']:.2f}GiB "
        f"gpu_reserved={memory['reserved_gb']:.2f}GiB"
    )


def _model_output_name(model_name: str) -> str:
    return "sam" if model_name == "SAM" else "hq_sam"


def _plot_curves(rows: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    levels = sorted({float(row["noise_level"]) for row in rows})
    for metric, label, filename in (
        ("mIoU", "mIoU", "miou_curve.png"),
        ("boundary_IoU", "Boundary IoU", "boundary_iou_curve.png"),
    ):
        figure, axis = plt.subplots(figsize=(7, 5))
        for model in ("SAM", "HQ-SAM"):
            values = {
                float(row["noise_level"]): float(row[metric])
                for row in rows
                if row["model"] == model
            }
            if values:
                axis.plot(
                    levels,
                    [values[level] for level in levels],
                    marker="o",
                    linewidth=2,
                    label=model,
                )
        axis.set_xlabel("Bounding-box noise (%)")
        axis.set_ylabel(label)
        axis.set_xticks(levels)
        axis.set_ylim(0.0, 1.0)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)


def _load_clean_instances(config: dict, max_images: int | None) -> list[dict[str, Any]]:
    dataset = create_dataset(config)
    records = list(dataset)
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("--max-images must be positive")
        records = records[:max_images]
    baseline_mask_dir = resolve_project_path("outputs/predictions/sam/masks")
    instances: list[dict[str, Any]] = []
    for record in records:
        for annotation in record["annotations"]:
            if not annotation.get("valid"):
                continue
            instance_id = int(annotation["instance_id"])
            image_id = int(record["image_id"])
            stem = f"image_{image_id}_instance_{instance_id}"
            clean_mask_path = baseline_mask_dir / f"{stem}.npz"
            if not clean_mask_path.is_file():
                raise FileNotFoundError(
                    f"Clean SAM mask required for GT reuse is missing: {clean_mask_path}"
                )
            with np.load(clean_mask_path, allow_pickle=False) as masks:
                if "gt_mask" not in masks:
                    raise ValueError(f"Clean mask file has no gt_mask: {clean_mask_path}")
                gt_mask = masks["gt_mask"].astype(bool, copy=True)
            instances.append(
                {
                    "record": record,
                    "image_id": image_id,
                    "instance_id": instance_id,
                    "category_id": int(annotation["category_id"]),
                    "clean_box": [float(value) for value in annotation["bbox_xyxy"]]
                    if "bbox_xyxy" in annotation
                    else [
                        float(annotation["bbox"][0]),
                        float(annotation["bbox"][1]),
                        float(annotation["bbox"][0] + annotation["bbox"][2]),
                        float(annotation["bbox"][1] + annotation["bbox"][3]),
                    ],
                    "gt_mask": gt_mask,
                    "stem": stem,
                }
            )
    return instances


def main() -> int:
    args = _parse_args()
    if any(level <= 0 or level > 1 for level in args.noise_levels):
        raise ValueError("Noise levels must be in the interval (0, 1]")
    config = load_config(resolve_project_path(args.config))
    evaluation_config = config.get("evaluation", {})
    boundary_width = int(evaluation_config.get("boundary_width", 5))
    output_root = resolve_project_path("outputs/noise_experiment")
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "run.log"
    log_file = log_path.open("w", encoding="utf-8")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    instances = _load_clean_instances(config, args.max_images)
    if not instances:
        raise RuntimeError("No valid instances found for box-noise evaluation")

    # Generate once and reuse exactly the same noisy boxes for both models.
    rng = np.random.default_rng(args.seed)
    noisy_boxes: dict[str, list[dict[str, Any]]] = {}
    for level in args.noise_levels:
        level_key = f"{level:.2f}"
        noisy_boxes[level_key] = []
        for instance in instances:
            record = instance["record"]
            noisy_boxes[level_key].append(
                {
                    "image_id": instance["image_id"],
                    "instance_id": instance["instance_id"],
                    "category_id": instance["category_id"],
                    "bbox_xyxy": _make_noisy_box(
                        instance["clean_box"],
                        level,
                        record["width"],
                        record["height"],
                        rng,
                    ),
                }
            )
    _write_json_atomic(
        output_root / "noisy_bboxes.json",
        {"seed": args.seed, "noise_levels": args.noise_levels, "boxes": noisy_boxes},
    )

    model_factories: list[tuple[str, Callable[[], Any]]] = [
        ("SAM", lambda: _create_sam_model(config, args.sam_checkpoint)),
        (
            "HQ-SAM",
            lambda: create_hq_model(config, args.hq_checkpoint, args.hq_source_dir),
        ),
    ]
    metric_rows: list[dict[str, Any]] = []
    run_details: list[dict[str, Any]] = []

    for model_name, factory in model_factories:
        model = factory()
        metadata = getattr(model, "zs_prompt_seg_metadata", {})
        device = str(metadata.get("device", "cpu"))
        predictor = BoxPromptPredictor(
            model,
            multimask_output=bool(evaluation_config.get("multimask_output", False)),
        )
        _reset_peak_memory(device)
        model_started = time.perf_counter()
        per_level: dict[str, list[dict[str, Any]]] = {
            f"{level:.2f}": [] for level in args.noise_levels
        }
        image_groups: list[list[dict[str, Any]]] = []
        for instance in instances:
            if not image_groups or image_groups[-1][0]["image_id"] != instance["image_id"]:
                image_groups.append([])
            image_groups[-1].append(instance)
        instance_cursor = 0
        for image_index, image_instances in enumerate(image_groups, start=1):
            record = image_instances[0]["record"]
            with Image.open(record["image_path"]) as opened:
                image = np.asarray(opened.convert("RGB"))
            _synchronize(device)
            predictor.set_image(image)
            for instance in image_instances:
                for level in args.noise_levels:
                    level_key = f"{level:.2f}"
                    noisy_box = noisy_boxes[level_key][instance_cursor]["bbox_xyxy"]
                    _synchronize(device)
                    started = time.perf_counter()
                    prediction = predictor.predict_box(noisy_box)
                    _synchronize(device)
                    elapsed = time.perf_counter() - started
                    gt_mask = instance["gt_mask"]
                    fscore = boundary_f_score(prediction.mask, gt_mask, boundary_width)
                    metrics = {
                        "iou": mask_iou(prediction.mask, gt_mask),
                        "boundary_iou": boundary_iou(prediction.mask, gt_mask, boundary_width),
                        "boundary_fscore": fscore["fscore"],
                    }
                    mask_dir = output_root / "masks" / _model_output_name(model_name) / f"noise_{int(level * 100):02d}"
                    mask_dir.mkdir(parents=True, exist_ok=True)
                    mask_path = mask_dir / f"{instance['stem']}.npz"
                    np.savez_compressed(mask_path, gt_mask=gt_mask, pred_mask=prediction.mask)
                    item = {
                        "model": model_name,
                        "noise_level": level,
                        "image_id": instance["image_id"],
                        "instance_id": instance["instance_id"],
                        "category_id": instance["category_id"],
                        "clean_bbox_xyxy": instance["clean_box"],
                        "noisy_bbox_xyxy": noisy_box,
                        "score": prediction.score,
                        "mask_area": int(prediction.mask.sum()),
                        "mask_file": str(mask_path.relative_to(output_root)).replace("\\", "/"),
                        "inference_time_sec": elapsed,
                        **metrics,
                    }
                    per_level[level_key].append(item)
                    log(
                        f"model={model_name} noise={int(level * 100)}% "
                        f"image={image_index}/{len(image_groups)} image_id={instance['image_id']} "
                        f"instance={instance['instance_id']} time={elapsed:.4f}s {_gpu_log(device)}"
                    )
                instance_cursor += 1
            if image_index % 25 == 0:
                _write_json_atomic(
                    output_root / "progress.json",
                    {
                        "model": model_name,
                        "images_completed": image_index,
                        "images_total": len(image_groups),
                        "instances_completed": instance_cursor,
                    },
                )

        for level in args.noise_levels:
            level_key = f"{level:.2f}"
            items = per_level[level_key]
            metric_rows.append(
                {
                    "model": model_name,
                    "noise_level": int(level * 100),
                    "mIoU": float(np.mean([item["iou"] for item in items])),
                    "boundary_IoU": float(np.mean([item["boundary_iou"] for item in items])),
                    "boundary_Fscore": float(np.mean([item["boundary_fscore"] for item in items])),
                }
            )
            result_dir = output_root / "results" / _model_output_name(model_name)
            result_dir.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(
                result_dir / f"noise_{int(level * 100):02d}.json",
                items,
            )
        run_details.append(
            {
                "model": model_name,
                "instances": len(instances),
                "wall_time_sec": time.perf_counter() - model_started,
                "model_metadata": metadata,
                "gpu_memory_peak": _peak_gpu_memory(device),
            }
        )
        del predictor, model
        gc.collect()
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    with (output_root / "noise_metrics.csv").open("w", encoding="utf-8", newline="") as csv_file:
        fieldnames = ["model", "noise_level", "mIoU", "boundary_IoU", "boundary_Fscore"]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)
    summary = {
        "seed": args.seed,
        "num_images": len({instance["image_id"] for instance in instances}),
        "num_instances": len(instances),
        "noise_levels": args.noise_levels,
        "metrics": metric_rows,
        "runs": run_details,
    }
    _write_json_atomic(output_root / "noise_summary.json", summary)
    _plot_curves(metric_rows, output_root)
    log_file.close()
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"output={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
