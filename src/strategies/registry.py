"""
Strategy registry for speculative decoding approaches.

Each strategy describes how draft tokens are generated and maps to the
corresponding llama.cpp implementation.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class StrategyInfo:
    """Metadata for a speculative decoding strategy."""

    name: str
    display_name: str
    description: str
    requires_draft_model: bool
    cli_spec_type: str  # value passed to --spec-type (empty for draft model)
    recommended_n_max: int
    recommended_n_min: int


# Registry of all supported speculative decoding strategies
STRATEGIES: Dict[str, StrategyInfo] = {
    "draft": StrategyInfo(
        name="draft",
        display_name="Draft Model",
        description=(
            "Uses a smaller model from the same family to generate candidate tokens. "
            "Offers the best acceptance rates when the draft model is well-matched "
            "to the target. Requires loading a second model into memory."
        ),
        requires_draft_model=True,
        cli_spec_type="",
        recommended_n_max=16,
        recommended_n_min=0,
    ),
    "ngram_simple": StrategyInfo(
        name="ngram_simple",
        display_name="N-gram Simple",
        description=(
            "Searches the token history for the last n-gram matching the current "
            "context and uses the following m tokens as the draft. The simplest "
            "self-speculative approach with minimal overhead. No extra model required."
        ),
        requires_draft_model=False,
        cli_spec_type="ngram-simple",
        recommended_n_max=64,
        recommended_n_min=0,
    ),
    "ngram_map_k": StrategyInfo(
        name="ngram_map_k",
        display_name="N-gram Map (Keys)",
        description=(
            "Maintains a hash-map of n-grams in the current context window. "
            "Looks up the current n-gram key and uses the following m-gram as "
            "the draft if it has been seen the required minimum number of times."
        ),
        requires_draft_model=False,
        cli_spec_type="ngram-map-k",
        recommended_n_max=64,
        recommended_n_min=0,
    ),
    "ngram_map_k4v": StrategyInfo(
        name="ngram_map_k4v",
        display_name="N-gram Map (Keys + 4 Values)",
        description=(
            "Experimental strategy that tracks up to four m-gram values per key "
            "n-gram. Uses frequency statistics to pick the most likely draft. "
            "Higher accuracy than ngram_map_k for repetitive content."
        ),
        requires_draft_model=False,
        cli_spec_type="ngram-map-k4v",
        recommended_n_max=64,
        recommended_n_min=0,
    ),
    "ngram_mod": StrategyInfo(
        name="ngram_mod",
        display_name="N-gram Mod (Hash Pool)",
        description=(
            "Uses a lightweight hash pool (~16 MB) shared across server slots. "
            "Computes a rolling LCG hash of the last n tokens and looks up the "
            "next token. Constant memory and complexity. Good for iterating over "
            "text/code, reasoning models, and summarization."
        ),
        requires_draft_model=False,
        cli_spec_type="ngram-mod",
        recommended_n_max=64,
        recommended_n_min=48,
    ),
    "ngram_cache": StrategyInfo(
        name="ngram_cache",
        display_name="N-gram Cache",
        description=(
            "Maintains a 3-level n-gram cache with probability-based drafting. "
            "Can load external statistics from files for improved accuracy. "
            "Suitable when historical token patterns are available."
        ),
        requires_draft_model=False,
        cli_spec_type="ngram-cache",
        recommended_n_max=16,
        recommended_n_min=0,
    ),
}


def get_strategy(name: str) -> StrategyInfo:
    """Look up a strategy by name.

    Args:
        name: The strategy identifier.

    Returns:
        The StrategyInfo for the given name.

    Raises:
        ValueError: If the strategy name is not recognized.
    """
    if name not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. "
            f"Available strategies: {', '.join(STRATEGIES.keys())}"
        )
    return STRATEGIES[name]


def list_strategies() -> List[StrategyInfo]:
    """Return all registered strategies.

    Returns:
        List of all StrategyInfo instances.
    """
    return list(STRATEGIES.values())


def print_strategies() -> None:
    """Print a formatted summary of all available strategies."""
    print("\nAvailable Speculative Decoding Strategies")
    print("=" * 70)
    for info in STRATEGIES.values():
        draft_note = " [requires draft model]" if info.requires_draft_model else " [no draft model needed]"
        print(f"\n  {info.display_name} ({info.name}){draft_note}")
        print(f"    {info.description}")
        print(f"    Recommended --draft-max: {info.recommended_n_max}")
    print()
