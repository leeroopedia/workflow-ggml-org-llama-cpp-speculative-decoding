#!/usr/bin/env python3
"""
Benchmark speculative decoding strategies.

Compares different speculation strategies (draft model, n-gram variants) on
the same prompt and model to measure relative speedup and acceptance rates.

Usage:
    python scripts/benchmark.py --config config/default.yaml
    python scripts/benchmark.py --config config/default.yaml --strategies draft ngram_simple ngram_mod
"""

import argparse
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.strategies.registry import STRATEGIES, get_strategy
from src.utils.cli_builder import build_speculative_simple_command, format_command
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_stats_from_output(output: str) -> Dict[str, float]:
    """Extract performance statistics from llama.cpp output.

    Args:
        output: Combined stdout+stderr from llama.cpp.

    Returns:
        Dictionary with extracted metrics.
    """
    stats: Dict[str, float] = {}

    # Match: decoded  NNN tokens in  NNN.NNN seconds, speed:  NNN.NNN t/s
    match = re.search(r"decoded\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+seconds.*speed:\s+([\d.]+)\s+t/s", output)
    if match:
        stats["n_tokens"] = float(match.group(1))
        stats["decode_time_s"] = float(match.group(2))
        stats["tokens_per_second"] = float(match.group(3))

    # Match: accept    = NN.NNN%
    match = re.search(r"accept\s+=\s+([\d.]+)%", output)
    if match:
        stats["acceptance_rate"] = float(match.group(1))

    # Match: n_drafted = NNN
    match = re.search(r"n_drafted\s+=\s+(\d+)", output)
    if match:
        stats["n_drafted"] = float(match.group(1))

    # Match: n_accept  = NNN
    match = re.search(r"n_accept\s+=\s+(\d+)", output)
    if match:
        stats["n_accepted"] = float(match.group(1))

    return stats


def run_benchmark(
    config_path: str,
    strategies: List[str],
    target_model: str,
    draft_model: str,
    prompt: str,
    n_predict: int,
) -> Dict[str, Dict[str, float]]:
    """Run benchmarks for multiple strategies.

    Args:
        config_path: Path to base config file.
        strategies: List of strategy names to benchmark.
        target_model: Path to target GGUF model.
        draft_model: Path to draft GGUF model (for draft strategy).
        prompt: Generation prompt.
        n_predict: Number of tokens to generate.

    Returns:
        Dictionary mapping strategy names to their performance metrics.
    """
    results: Dict[str, Dict[str, float]] = {}

    for strategy_name in strategies:
        strategy = get_strategy(strategy_name)

        if strategy.requires_draft_model and not draft_model:
            logger.warning("Skipping '%s' -- requires draft model", strategy_name)
            continue

        logger.info("Benchmarking strategy: %s", strategy.display_name)

        config = load_config(config_path)
        config.target_model.path = target_model
        config.strategy = strategy_name
        config.generation.prompt = prompt
        config.generation.n_predict = n_predict
        config.speculation.n_max = strategy.recommended_n_max

        if strategy.requires_draft_model:
            config.draft_model.path = draft_model

        try:
            cmd = build_speculative_simple_command(config)
        except FileNotFoundError as e:
            logger.error("Cannot benchmark: %s", e)
            return results

        logger.info("Running: %s", format_command(cmd))

        start = time.monotonic()
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            elapsed = time.monotonic() - start
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.error("Strategy '%s' failed: %s", strategy_name, e)
            continue

        combined_output = result.stdout + "\n" + result.stderr
        stats = parse_stats_from_output(combined_output)
        stats["wall_time_s"] = elapsed

        results[strategy_name] = stats
        logger.info("  Tokens/s: %.1f, Acceptance: %.1f%%",
                     stats.get("tokens_per_second", 0),
                     stats.get("acceptance_rate", 0))

    return results


def print_results(results: Dict[str, Dict[str, float]]) -> None:
    """Print benchmark results in a table."""
    if not results:
        print("\nNo benchmark results to display.")
        return

    print("\n" + "=" * 80)
    print("Speculative Decoding Benchmark Results")
    print("=" * 80)
    print(f"{'Strategy':<20} {'Tokens/s':>10} {'Accept %':>10} {'Drafted':>10} {'Accepted':>10} {'Time (s)':>10}")
    print("-" * 80)

    for name, stats in results.items():
        print(
            f"{name:<20} "
            f"{stats.get('tokens_per_second', 0):>10.1f} "
            f"{stats.get('acceptance_rate', 0):>9.1f}% "
            f"{stats.get('n_drafted', 0):>10.0f} "
            f"{stats.get('n_accepted', 0):>10.0f} "
            f"{stats.get('wall_time_s', 0):>10.1f}"
        )

    print("=" * 80)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark speculative decoding strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to base YAML configuration file",
    )
    parser.add_argument(
        "--target-model", type=str, required=True,
        help="Path to target GGUF model",
    )
    parser.add_argument(
        "--draft-model", type=str, default="",
        help="Path to draft GGUF model (required for draft strategy)",
    )
    parser.add_argument(
        "--strategies", nargs="+", default=["draft", "ngram_simple", "ngram_mod"],
        help="Strategies to benchmark (default: draft ngram_simple ngram_mod)",
    )
    parser.add_argument(
        "--prompt", type=str,
        default="Write a detailed explanation of how speculative decoding works in large language models.",
        help="Generation prompt for benchmarking",
    )
    parser.add_argument(
        "--n-predict", type=int, default=256,
        help="Number of tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--output-json", type=str, default=None,
        help="Save results to a JSON file",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    results = run_benchmark(
        config_path=args.config,
        strategies=args.strategies,
        target_model=args.target_model,
        draft_model=args.draft_model,
        prompt=args.prompt,
        n_predict=args.n_predict,
    )

    print_results(results)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to: %s", args.output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
