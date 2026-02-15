"""Tests for strategy registry."""

import pytest

from src.strategies.registry import STRATEGIES, get_strategy, list_strategies


class TestStrategyRegistry:
    def test_all_strategies_present(self):
        expected = {"draft", "ngram_simple", "ngram_map_k", "ngram_map_k4v", "ngram_mod", "ngram_cache"}
        assert set(STRATEGIES.keys()) == expected

    def test_get_valid_strategy(self):
        info = get_strategy("draft")
        assert info.name == "draft"
        assert info.requires_draft_model is True

    def test_get_ngram_strategy(self):
        info = get_strategy("ngram_simple")
        assert info.name == "ngram_simple"
        assert info.requires_draft_model is False
        assert info.cli_spec_type == "ngram-simple"

    def test_get_unknown_strategy(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("nonexistent")

    def test_list_strategies(self):
        strategies = list_strategies()
        assert len(strategies) == 6
        names = [s.name for s in strategies]
        assert "draft" in names
        assert "ngram_mod" in names

    def test_draft_requires_model(self):
        for name, info in STRATEGIES.items():
            if name == "draft":
                assert info.requires_draft_model is True
            else:
                assert info.requires_draft_model is False
