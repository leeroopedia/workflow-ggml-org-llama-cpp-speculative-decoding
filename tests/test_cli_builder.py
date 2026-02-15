"""Tests for CLI command building."""

from src.utils.cli_builder import STRATEGY_TO_SPEC_TYPE, format_command
from src.utils.config import WorkflowConfig


class TestStrategyMapping:
    def test_draft_has_no_spec_type(self):
        assert STRATEGY_TO_SPEC_TYPE["draft"] is None

    def test_ngram_strategies_have_spec_types(self):
        assert STRATEGY_TO_SPEC_TYPE["ngram_simple"] == "ngram-simple"
        assert STRATEGY_TO_SPEC_TYPE["ngram_map_k"] == "ngram-map-k"
        assert STRATEGY_TO_SPEC_TYPE["ngram_map_k4v"] == "ngram-map-k4v"
        assert STRATEGY_TO_SPEC_TYPE["ngram_mod"] == "ngram-mod"
        assert STRATEGY_TO_SPEC_TYPE["ngram_cache"] == "ngram-cache"


class TestFormatCommand:
    def test_simple_command(self):
        cmd = ["llama-speculative-simple", "--model", "test.gguf"]
        result = format_command(cmd)
        assert result == "llama-speculative-simple --model test.gguf"

    def test_command_with_spaces(self):
        cmd = ["binary", "--prompt", "hello world"]
        result = format_command(cmd)
        assert "hello world" in result
        assert "'" in result  # should be quoted
