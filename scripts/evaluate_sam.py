"""Evaluate SAM ViT-H on every VOC2012 validation instance using GT boxes."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.annotations import bbox_xywh_to_xyxy, segmentation_to_mask
from src.dataset import VOC2012CocoDataset
from src.models import ModelConfig, gpu_memory_info, load_model
from src.predictor import BoxPromptPredictor


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit images for a smoke run; omit for the full validation set.",
    )
    parser.add_argument("--visualization-count", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def create_dataset(config: dict) -> VOC2012CocoDataset:
    dataset_config = config.get("dataset", {})
    return VOC2012CocoDataset(
        resolve_project_path(dataset_config.get("image_dir", "")),
        resolve_project_path(dataset_config.get("annotation_file", "")),
        split=dataset_config.get("split", "val"),
    )


def create_model(config: dict, checkpoint_override: str | None = None):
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


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)


def _reset_peak_memory(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats(device)


def _peak_gpu_memory(device: str) -> dict[str, float] | None:
    if not device.startswith("cuda"):
        return None
    import torch

    divisor = 1024**3
    return {
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / divisor,
        "max_reserved_gb": torch.cuda.max_memory_reserved(device) / divisor,
    }


def _update_visualization_reservoir(
    reservoir: list[dict[str, Any]],
    candidate: dict[str, Any],
    success_count: int,
    limit: int,
    rng: random.Random,
) -> None:
    if limit <= 0:
        return
    if len(reservoir) < limit:
        reservoir.append(candidate)
        return
    replacement = rng.randrange(success_count)
    if replacement < limit:
        reservoir[replacement] = candidate


def _save_visualizations(
    samples: list[dict[str, Any]],
    output_dir: Path,
    model_label: str = "SAM",
) -> int:
    if not samples:
        return 0
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    for existing in output_dir.glob("*.png"):
        existing.unlink()
    for sample in samples:
        image = sample["image"]
        gt_mask = sample["gt_mask"]
        pred_mask = sample["pred_mask"]
        figure, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(image)
        axes[0].set_title("RGB image")
        axes[1].imshow(image)
        axes[1].contour(gt_mask.astype(np.uint8), levels=[0.5], colors="lime", linewidths=2)
        axes[1].set_title("GT mask contour")
        axes[2].imshow(image)
        axes[2].contour(pred_mask.astype(np.uint8), levels=[0.5], colors="red", linewidths=2)
        axes[2].set_title(f"{model_label} mask contour")
        axes[3].imshow(image)
        axes[3].imshow(np.ma.masked_where(~gt_mask, gt_mask), cmap="Greens", alpha=0.4)
        axes[3].imshow(np.ma.masked_where(~pred_mask, pred_mask), cmap="Reds", alpha=0.4)
        axes[3].set_title(f"Overlay: GT green / {model_label} red")
        for axis in axes:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / f"{sample['stem']}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)
    return len(samples)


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

    dataset = create_dataset(config)
    records = list(dataset)
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError("--max-images must be positive")
        records = records[: args.max_images]

    model = create_model(config, args.checkpoint)
    metadata = getattr(model, "zs_prompt_seg_metadata", {})
    device = str(metadata.get("device", "cpu"))
    predictor = BoxPromptPredictor(
        model,
        multimask_output=bool(evaluation_config.get("multimask_output", False)),
    )

    output_dir = (
        resolve_project_path(config.get("outputs", {}).get("predictions_dir", "outputs/predictions"))
        / "sam"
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

    for image_index, record in enumerate(tqdm(records, desc="SAM images", unit="image"), start=1):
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
            for annotation in annotations:
                failures.append(
                    {
                        "image_id": record["image_id"],
                        "instance_id": annotation["instance_id"],
                        "stage": "set_image",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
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
                result = {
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
                results.append(result)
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
    visualization_files = _save_visualizations(visualization_samples, visualization_dir)
    gpu_after = gpu_memory_info(device)
    gpu_peak = _peak_gpu_memory(device)
    successful_predictions = len(results)
    average_predict_time = (
        total_predict_time / successful_predictions if successful_predictions else None
    )
    average_inference_time = (
        (total_encode_time + total_predict_time) / successful_predictions
        if successful_predictions
        else None
    )
    summary = {
        "dataset_images": len(records),
        "dataset_instances": total_instances,
        "valid_instances": valid_instances,
        "successful_predictions": successful_predictions,
        "failed_predictions": len(failures),
        "average_prediction_time_sec": average_predict_time,
        "average_inference_time_sec": average_inference_time,
        "total_image_encoding_time_sec": total_encode_time,
        "total_box_prediction_time_sec": total_predict_time,
        "wall_time_sec": wall_time,
        "visualization_files": visualization_files,
        "model": metadata,
        "gpu_memory_after": gpu_after,
        "gpu_memory_peak": gpu_peak,
        "seed": seed,
        "complete_validation_set": args.max_images is None,
    }
    _write_json_atomic(results_path, results)
    _write_json_atomic(failures_path, failures)
    _write_json_atomic(output_dir / "summary.json", summary)
    partial_results_path.unlink(missing_ok=True)

    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"results={results_path}")
    print(f"masks={mask_dir}")
    print(f"visualizations={visualization_dir}")
    return 0 if successful_predictions == valid_instances else 1


if __name__ == "__main__":
    raise SystemExit(main())
