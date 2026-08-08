"""Official Segment Anything model loading and device checks."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
from typing import Any
import warnings


@dataclass(frozen=True)
class ModelConfig:
    """Configuration required to load a SAM-family checkpoint."""

    name: str
    backbone: str
    checkpoint: str
    device: str = "auto"
    use_fp16: bool = False
    min_free_memory_gb: float = 6.0
    source_dir: str | None = None
    hq_token_only: bool = False


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for SAM inference. Use the Python 3.10 environment "
            "and install requirements.txt."
        ) from exc
    return torch


def resolve_device(requested: str | None = "auto") -> str:
    """Resolve ``auto``, ``cuda`` or ``cpu`` against the current runtime."""
    torch = _import_torch()
    normalized = (requested or "auto").lower()
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            return normalized
        warnings.warn("CUDA was requested but is unavailable; falling back to CPU.", RuntimeWarning)
        return "cpu"
    if normalized == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device '{requested}'. Use auto, cuda, cuda:N, or cpu.")


def gpu_memory_info(device: str = "cuda") -> dict[str, float] | None:
    """Return free, total, allocated and reserved GPU memory in GiB."""
    torch = _import_torch()
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    device_index = torch.device(device).index
    if device_index is None:
        device_index = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    divisor = 1024**3
    return {
        "device_index": float(device_index),
        "free_gb": free_bytes / divisor,
        "total_gb": total_bytes / divisor,
        "allocated_gb": torch.cuda.memory_allocated(device_index) / divisor,
        "reserved_gb": torch.cuda.memory_reserved(device_index) / divisor,
    }


def _check_gpu_memory(
    device: str,
    minimum_free_gb: float,
    model_label: str = "SAM ViT-H",
) -> dict[str, float] | None:
    memory = gpu_memory_info(device)
    if memory is not None and memory["free_gb"] < minimum_free_gb:
        raise RuntimeError(
            f"Insufficient free GPU memory for {model_label}: {memory['free_gb']:.2f} GiB "
            f"available, at least {minimum_free_gb:.2f} GiB required."
        )
    return memory


def load_model(config: ModelConfig) -> Any:
    """Load the official SAM ViT-H model and move it to the resolved device."""
    if config.name.lower() != "sam":
        raise ValueError(f"Stage 3 supports only model.name=sam, got {config.name!r}")
    if config.backbone.lower() != "vit_h":
        raise ValueError(f"Stage 3 supports only backbone=vit_h, got {config.backbone!r}")
    checkpoint = Path(config.checkpoint).expanduser()
    if not config.checkpoint or not checkpoint.is_file():
        raise FileNotFoundError(
            f"SAM ViT-H checkpoint not found: {checkpoint}. Expected the official "
            "sam_vit_h_4b8939.pth checkpoint."
        )
    torch = _import_torch()
    try:
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise ImportError(
            "The official segment-anything package is required; install requirements.txt."
        ) from exc

    device = resolve_device(config.device)
    memory_before = _check_gpu_memory(device, config.min_free_memory_gb)
    model = sam_model_registry[config.backbone.lower()](checkpoint=str(checkpoint))
    model.to(device=device)
    model.eval()
    if config.use_fp16:
        warnings.warn(
            "use_fp16 is experimental for the official SAM predictor; baseline results should use FP32.",
            RuntimeWarning,
        )
        model.half()
    model.zs_prompt_seg_metadata = {
        "name": "sam",
        "backbone": config.backbone.lower(),
        "checkpoint": str(checkpoint.resolve()),
        "device": device,
        "gpu_memory_before": memory_before,
        "torch_version": torch.__version__,
    }
    return model


def _is_hq_sam_package(module: Any) -> bool:
    predictor = getattr(module, "SamPredictor", None)
    registry = getattr(module, "sam_model_registry", None)
    if predictor is None or registry is None:
        return False
    try:
        return "hq_token_only" in inspect.signature(predictor.predict).parameters
    except (TypeError, ValueError):
        return False


def _load_hq_sam_package(source_dir: str | None) -> Any:
    try:
        module = importlib.import_module("segment_anything_hq")
    except ImportError:
        module = None
    if module is not None and _is_hq_sam_package(module):
        return module

    # Some HQ-SAM installations replace the official package in the environment.
    candidate = importlib.import_module("segment_anything")
    if _is_hq_sam_package(candidate):
        return candidate

    if not source_dir:
        raise ImportError(
            "HQ-SAM is not installed. Install it as segment_anything_hq or set "
            "hq_model.source_dir to a local SysCV/sam-hq checkout."
        )
    source_path = Path(source_dir).expanduser()
    package_dir = source_path / "segment_anything" if (source_path / "segment_anything").is_dir() else source_path
    init_file = package_dir / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"HQ-SAM package not found under source_dir: {source_path}")
    spec = importlib.util.spec_from_file_location(
        "segment_anything_hq",
        init_file,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import specification for HQ-SAM: {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    if not _is_hq_sam_package(module):
        raise ImportError(f"The package at {package_dir} does not expose the HQ-SAM predictor API")
    return module


def load_hq_sam(config: ModelConfig) -> Any:
    """Load HQ-SAM ViT-H without changing the official SAM package interface."""
    if config.name.lower() not in {"hq_sam", "sam_hq"}:
        raise ValueError(f"Expected model.name=hq_sam, got {config.name!r}")
    if config.backbone.lower() != "vit_h":
        raise ValueError(f"Stage 5 supports only HQ-SAM backbone=vit_h, got {config.backbone!r}")
    checkpoint = Path(config.checkpoint).expanduser()
    if not config.checkpoint or not checkpoint.is_file():
        raise FileNotFoundError(
            f"HQ-SAM ViT-H checkpoint not found: {checkpoint}. Expected sam_hq_vit_h.pth."
        )

    torch = _import_torch()
    hq_package = _load_hq_sam_package(config.source_dir)
    device = resolve_device(config.device)
    memory_before = _check_gpu_memory(device, config.min_free_memory_gb, "HQ-SAM ViT-H")
    registry = hq_package.sam_model_registry
    if config.backbone.lower() not in registry:
        raise KeyError(f"HQ-SAM registry does not contain {config.backbone.lower()!r}")
    model = registry[config.backbone.lower()](checkpoint=str(checkpoint))
    model.to(device=device)
    model.eval()
    if config.use_fp16:
        warnings.warn(
            "use_fp16 is experimental for HQ-SAM; baseline results should use FP32.",
            RuntimeWarning,
        )
        model.half()
    model.zs_prompt_seg_metadata = {
        "name": "hq_sam",
        "backbone": config.backbone.lower(),
        "checkpoint": str(checkpoint.resolve()),
        "device": device,
        "gpu_memory_before": memory_before,
        "torch_version": torch.__version__,
        "predictor_module": hq_package.__name__,
        "hq_token_only": bool(config.hq_token_only),
    }
    return model
