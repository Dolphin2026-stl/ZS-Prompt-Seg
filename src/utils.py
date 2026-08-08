"""Shared configuration, logging, and reproducibility interfaces."""

from pathlib import Path
from typing import Any


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML experiment configuration."""
    # TODO: implement schema validation and path normalization.
    raise NotImplementedError


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and framework seeds when implemented."""
    # TODO: configure deterministic behavior and document CUDA trade-offs.
    raise NotImplementedError


def ensure_output_dirs(root_dir: str | Path) -> None:
    """Create the configured output directories."""
    # TODO: create directories only from an explicit experiment command.
    raise NotImplementedError
