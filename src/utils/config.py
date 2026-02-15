"""
Configuration loading and validation for speculative decoding workflows.

Reads YAML configuration files and validates required fields before
the workflow is executed.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# Valid speculation strategies matching llama.cpp's common_speculative_type enum
VALID_STRATEGIES = [
    "draft",
    "ngram_simple",
    "ngram_map_k",
    "ngram_map_k4v",
    "ngram_mod",
    "ngram_cache",
]


@dataclass
class TargetModelConfig:
    """Configuration for the target (large) model."""

    path: str = ""
    n_gpu_layers: int = -1
    n_ctx: int = 4096
    n_batch: int = 2048
    n_threads: int = 4


@dataclass
class DraftModelConfig:
    """Configuration for the draft (small) model."""

    path: str = ""
    n_gpu_layers: int = -1
    n_ctx: int = 0


@dataclass
class SpeculationConfig:
    """Parameters controlling the speculation behavior."""

    n_max: int = 16
    n_min: int = 0
    p_min: float = 0.75
    p_split: float = 0.1


@dataclass
class NgramConfig:
    """Parameters for n-gram-based speculation strategies."""

    size_n: int = 12
    size_m: int = 48
    min_hits: int = 1


@dataclass
class SamplingConfig:
    """Token sampling parameters for the target model."""

    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = -1


@dataclass
class GenerationConfig:
    """Text generation parameters."""

    prompt: str = "Once upon a time"
    n_predict: int = 256
    use_color: bool = True


@dataclass
class WorkflowConfig:
    """Complete configuration for a speculative decoding workflow run."""

    target_model: TargetModelConfig = field(default_factory=TargetModelConfig)
    strategy: str = "draft"
    draft_model: DraftModelConfig = field(default_factory=DraftModelConfig)
    speculation: SpeculationConfig = field(default_factory=SpeculationConfig)
    ngram: NgramConfig = field(default_factory=NgramConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


def load_config(config_path: str) -> WorkflowConfig:
    """Load a workflow configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A populated WorkflowConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config file contains invalid values.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    config = WorkflowConfig()

    # Target model
    if "target_model" in raw:
        tm = raw["target_model"]
        config.target_model = TargetModelConfig(
            path=tm.get("path", ""),
            n_gpu_layers=tm.get("n_gpu_layers", -1),
            n_ctx=tm.get("n_ctx", 4096),
            n_batch=tm.get("n_batch", 2048),
            n_threads=tm.get("n_threads", 4),
        )

    # Strategy
    config.strategy = raw.get("strategy", "draft")

    # Draft model
    if "draft_model" in raw:
        dm = raw["draft_model"]
        config.draft_model = DraftModelConfig(
            path=dm.get("path", ""),
            n_gpu_layers=dm.get("n_gpu_layers", -1),
            n_ctx=dm.get("n_ctx", 0),
        )

    # Speculation parameters
    if "speculation" in raw:
        sp = raw["speculation"]
        config.speculation = SpeculationConfig(
            n_max=sp.get("n_max", 16),
            n_min=sp.get("n_min", 0),
            p_min=sp.get("p_min", 0.75),
            p_split=sp.get("p_split", 0.1),
        )

    # N-gram parameters
    if "ngram" in raw:
        ng = raw["ngram"]
        config.ngram = NgramConfig(
            size_n=ng.get("size_n", 12),
            size_m=ng.get("size_m", 48),
            min_hits=ng.get("min_hits", 1),
        )

    # Sampling parameters
    if "sampling" in raw:
        sm = raw["sampling"]
        config.sampling = SamplingConfig(
            temperature=sm.get("temperature", 0.8),
            top_k=sm.get("top_k", 40),
            top_p=sm.get("top_p", 0.95),
            min_p=sm.get("min_p", 0.05),
            seed=sm.get("seed", -1),
        )

    # Generation parameters
    if "generation" in raw:
        gn = raw["generation"]
        config.generation = GenerationConfig(
            prompt=gn.get("prompt", "Once upon a time"),
            n_predict=gn.get("n_predict", 256),
            use_color=gn.get("use_color", True),
        )

    return config


def validate_config(config: WorkflowConfig) -> None:
    """Validate a workflow configuration.

    Args:
        config: The configuration to validate.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if not config.target_model.path:
        raise ValueError(
            "target_model.path is required. Provide the path to a GGUF model file."
        )

    target_path = Path(config.target_model.path)
    if not target_path.exists():
        raise ValueError(
            f"Target model file not found: {config.target_model.path}"
        )

    if config.strategy not in VALID_STRATEGIES:
        raise ValueError(
            f"Invalid strategy '{config.strategy}'. "
            f"Valid options: {', '.join(VALID_STRATEGIES)}"
        )

    if config.strategy == "draft" and not config.draft_model.path:
        raise ValueError(
            "draft_model.path is required when strategy is 'draft'. "
            "Provide a path to a smaller GGUF model."
        )

    if config.strategy == "draft" and config.draft_model.path:
        draft_path = Path(config.draft_model.path)
        if not draft_path.exists():
            raise ValueError(
                f"Draft model file not found: {config.draft_model.path}"
            )

    if config.speculation.n_max < 1:
        raise ValueError("speculation.n_max must be >= 1")

    if config.speculation.n_min < 0:
        raise ValueError("speculation.n_min must be >= 0")

    if config.speculation.n_min > config.speculation.n_max:
        raise ValueError("speculation.n_min must be <= speculation.n_max")

    if not 0.0 <= config.speculation.p_min <= 1.0:
        raise ValueError("speculation.p_min must be between 0.0 and 1.0")

    if config.target_model.n_ctx < 1:
        raise ValueError("target_model.n_ctx must be >= 1")

    logger.info("Configuration validated successfully")
