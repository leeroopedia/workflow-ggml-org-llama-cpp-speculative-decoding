"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest

from src.utils.config import (
    VALID_STRATEGIES,
    WorkflowConfig,
    load_config,
    validate_config,
)


def _write_yaml(content: str) -> str:
    """Write YAML content to a temporary file and return the path."""
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(content)
    return path


class TestLoadConfig:
    def test_load_minimal_config(self):
        path = _write_yaml("strategy: ngram_simple\n")
        config = load_config(path)
        assert config.strategy == "ngram_simple"
        os.unlink(path)

    def test_load_full_config(self):
        yaml_content = """
target_model:
  path: /tmp/model.gguf
  n_gpu_layers: 32
  n_ctx: 2048
strategy: draft
draft_model:
  path: /tmp/draft.gguf
speculation:
  n_max: 8
  n_min: 2
ngram:
  size_n: 16
  size_m: 32
"""
        path = _write_yaml(yaml_content)
        config = load_config(path)
        assert config.target_model.path == "/tmp/model.gguf"
        assert config.target_model.n_gpu_layers == 32
        assert config.target_model.n_ctx == 2048
        assert config.strategy == "draft"
        assert config.draft_model.path == "/tmp/draft.gguf"
        assert config.speculation.n_max == 8
        assert config.speculation.n_min == 2
        assert config.ngram.size_n == 16
        assert config.ngram.size_m == 32
        os.unlink(path)

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_defaults_applied(self):
        path = _write_yaml("{}\n")
        config = load_config(path)
        assert config.strategy == "draft"
        assert config.speculation.n_max == 16
        assert config.target_model.n_ctx == 4096
        os.unlink(path)


class TestValidateConfig:
    def test_missing_target_model_path(self):
        config = WorkflowConfig()
        with pytest.raises(ValueError, match="target_model.path is required"):
            validate_config(config)

    def test_invalid_strategy(self):
        config = WorkflowConfig()
        config.target_model.path = __file__  # use this file as a stand-in
        config.strategy = "invalid"
        with pytest.raises(ValueError, match="Invalid strategy"):
            validate_config(config)

    def test_draft_strategy_without_draft_model(self):
        config = WorkflowConfig()
        config.target_model.path = __file__
        config.strategy = "draft"
        with pytest.raises(ValueError, match="draft_model.path is required"):
            validate_config(config)

    def test_invalid_n_max(self):
        config = WorkflowConfig()
        config.target_model.path = __file__
        config.strategy = "ngram_simple"
        config.speculation.n_max = 0
        with pytest.raises(ValueError, match="n_max must be >= 1"):
            validate_config(config)

    def test_n_min_greater_than_n_max(self):
        config = WorkflowConfig()
        config.target_model.path = __file__
        config.strategy = "ngram_simple"
        config.speculation.n_min = 20
        config.speculation.n_max = 10
        with pytest.raises(ValueError, match="n_min must be <= speculation.n_max"):
            validate_config(config)

    def test_valid_ngram_config(self):
        config = WorkflowConfig()
        config.target_model.path = __file__
        config.strategy = "ngram_simple"
        # Should not raise
        validate_config(config)

    def test_valid_strategies_list(self):
        assert "draft" in VALID_STRATEGIES
        assert "ngram_simple" in VALID_STRATEGIES
        assert "ngram_mod" in VALID_STRATEGIES
