"""Evaluate HQ-SAM ViT-H on VOC2012 validation using clean GT boxes."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotations import bbox_xywh_to_xyxy, segmentation_to_mask
from src.models import ModelConfig, gpu_memory_info, load_hq_sam
from src.predictor import BoxPromptPredictor
from evaluate_metrics import evaluate_saved_masks
from evaluate_sam import (
    _peak_gpu_memory,
    _reset_peak_memory,
    _save_visualizations,
    _synchronize,
    _update_visualization_reservoir,
    _write_json_atomic,
    create_dataset,
    load_config,
    resolve_project_path,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--source-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--visualization-count", type=int, default=None)
    return parser.parse_args()


def create_hq_model(config: dict, checkpoint_override: str | None, source_override: str | None):
    model_config = config.get("hq_model", {})
    checkpoint_value = checkpoint_override or model_config.get("checkpoint", "")
    source_value = source_override or model_config.get("source_dir")
    checkpoint = resolve_project_path(checkpoint_value) if checkpoint_value else Path("")
    source_dir = resolve_project_path(source_value) if source_value else None
    return load_hq_sam(
        ModelConfig(
            name=model_config.get("name", "hq_sam"),
            backbone=model_config.get("backbone", "vit_h"),
            checkpoint=str(checkpoint),
            device=model_config.get("device", "auto"),
            use_fp16=bool(model_config.get("use_fp16", False)),
            min_free_memory_gb=float(model_config.get("min_free_memory_gb", 6.0)),
            source_dir=str(source_dir) if source_dir else None,
            hq_token_only=bool(model_config.get("hq_token_only", False)),
        )
    )


def main() -> int:
    args = _parse_args()
    config = load_config(resolve_project_path(args.config))
    evaluation_config = config.get("evaluation", {})
    seed = args.seed if args.seed is not None else int(evaluation_config.get("seed", 42))
    visualization_count = (
        args.visualization_count
        if args.visualization_count is not None
        else int(evaluation_config.get("visualization_count", 10))
    )
    progress_save_every = max(1, int(evaluation_config.get("progress_save_every", 25)))
    boundary_width = int(evaluation_config.get("boundary_width", 5))

    dataset = create_dataset(config)
    records = list(dataset)
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError("--max-images must be positive")
        records = records[: args.max_images]

    model = create_hq_model(config, args.checkpoint, args.source_dir)
    metadata = getattr(model, "zs_prompt_seg_metadata", {})
    device = str(metadata.get("device", "cpu"))
    predictor = BoxPromptPredictor(
        model,
        multimask_output=bool(evaluation_config.get("multimask_output", False)),
    )

    output_dir = (
        resolve_project_path(config.get("outputs", {}).get("predictions_dir", "outputs/predictions"))
        / "hq_sam"
    )
    mask_dir = output_dir / "masks"
    visualization_dir = output_dir / "visualizations"
    mask_dir.mkdir(parents=True, exist_ok=True)
    visualization_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    partial_results_path = output_dir / "results.partial.json"
    failures_path = output_dir / "failures.json"

    total_instances = sum(len(record["annotations"]) for record in records)
    valid_instances = sum(
        annotation.get("valid", False)
        for record in records
        for annotation in record["annotations"]
    )
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    visualization_samples: list[dict[str, Any]] = []
    visualization_rng = random.Random(seed)
    total_encode_time = 0.0
    total_predict_time = 0.0
    run_started = time.perf_counter()
    _reset_peak_memory(device)

    for image_index, record in enumerate(tqdm(records, desc="HQ-SAM images", unit="image"), 1):
        annotations = [annotation for annotation in record["annotations"] if annotation.get("valid")]
        if not annotations:
            continue
        try:
            image = np.asarray(dataset.load_image(record))
            _synchronize(device)
            encode_started = time.perf_counter()
            predictor.set_image(image)
            _synchronize(device)
            total_encode_time += time.perf_counter() - encode_started
        except Exception as exc:
            failures.extend(
                {
                    "image_id": record["image_id"],
                    "instance_id": annotation["instance_id"],
                    "stage": "set_image",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                for annotation in annotations
            )
            continue

        for annotation in annotations:
            try:
                gt_mask = segmentation_to_mask(
                    annotation["segmentation"], record["height"], record["width"]
                )
                box_xyxy = bbox_xywh_to_xyxy(
                    annotation["bbox"], width=record["width"], height=record["height"]
                )
                _synchronize(device)
                prediction_started = time.perf_counter()
                prediction = predictor.predict_box(box_xyxy)
                _synchronize(device)
                inference_time = time.perf_counter() - prediction_started
                total_predict_time += inference_time

                stem = f"image_{record['image_id']}_instance_{annotation['instance_id']}"
                mask_path = mask_dir / f"{stem}.npz"
                np.savez_compressed(mask_path, gt_mask=gt_mask, pred_mask=prediction.mask)
                results.append(
                    {
                        "image_id": int(record["image_id"]),
                        "instance_id": int(annotation["instance_id"]),
                        "category_id": int(annotation["category_id"]),
                        "bbox": [float(value) for value in annotation["bbox"]],
                        "bbox_xyxy": [float(value) for value in box_xyxy],
                        "mask_area": int(prediction.mask.sum()),
                        "gt_mask_area": int(gt_mask.sum()),
                        "score": prediction.score,
                        "mask_file": str(mask_path.relative_to(output_dir)).replace("\\", "/"),
                        "inference_time_sec": inference_time,
                    }
                )
                _update_visualization_reservoir(
                    visualization_samples,
                    {
                        "stem": stem,
                        "image": image.copy(),
                        "gt_mask": gt_mask.copy(),
                        "pred_mask": prediction.mask.copy(),
                    },
                    len(results),
                    visualization_count,
                    visualization_rng,
                )
            except Exception as exc:
                failures.append(
                    {
                        "image_id": record["image_id"],
                        "instance_id": annotation["instance_id"],
                        "stage": "instance_prediction",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        if image_index % progress_save_every == 0:
            _write_json_atomic(partial_results_path, results)
            _write_json_atomic(failures_path, failures)

    wall_time = time.perf_counter() - run_started
    visualization_files = _save_visualizations(
        visualization_samples, visualization_dir, model_label="HQ-SAM"
    )
    successful_predictions = len(results)
    summary: dict[str, Any] = {
        "dataset_images": len(records),
        "dataset_instances": total_instances,
        "valid_instances": valid_instances,
        "successful_predictions": successful_predictions,
        "failed_predictions": len(failures),
        "average_prediction_time_sec": (
            total_predict_time / successful_predictions if successful_predictions else None
        ),
        "average_inference_time_sec": (
            (total_encode_time + total_predict_time) / successful_predictions
            if successful_predictions
            else None
        ),
        "total_image_encoding_time_sec": total_encode_time,
        "total_box_prediction_time_sec": total_predict_time,
        "wall_time_sec": wall_time,
        "visualization_files": visualization_files,
        "model": metadata,
        "gpu_memory_after": gpu_memory_info(device),
        "gpu_memory_peak": _peak_gpu_memory(device),
        "seed": seed,
        "complete_validation_set": args.max_images is None,
    }
    _write_json_atomic(results_path, results)
    _write_json_atomic(failures_path, failures)
    partial_results_path.unlink(missing_ok=True)

    metrics_report = evaluate_saved_masks(
        masks_dir=mask_dir,
        results_file=results_path,
        output_dir=resolve_project_path(
            config.get("outputs", {}).get("metrics_dir", "outputs/metrics")
        ),
        model_name="hq_sam",
        boundary_width=boundary_width,
    )
    summary.update(metrics_report["global"])
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"results={results_path}")
    print(f"metrics_json={metrics_report['json_path']}")
    print(f"metrics_csv={metrics_report['csv_path']}")
    return 0 if successful_predictions == valid_instances else 1


if __name__ == "__main__":
    raise SystemExit(main())
