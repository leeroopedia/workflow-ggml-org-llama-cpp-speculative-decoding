#!/usr/bin/env python3
"""
Run speculative decoding with llama.cpp.

This is the main entry point for executing the speculative decoding workflow.
It loads a YAML configuration file, validates all settings, and executes
llama.cpp's speculative-simple binary with the appropriate flags.

Usage:
    python scripts/run_speculative.py --config config/default.yaml
    python scripts/run_speculative.py --config config/default.yaml --dry-run
    python scripts/run_speculative.py --help

Examples:
    # Draft model speculation
    python scripts/run_speculative.py --config config/default.yaml \\
        --target-model models/llama-8b-q4.gguf \\
        --draft-model models/llama-1b-q4.gguf \\
        --prompt "Explain quantum computing in simple terms"

    # N-gram self-speculation (no draft model)
    python scripts/run_speculative.py --config config/ngram_simple.yaml \\
        --target-model models/llama-8b-q4.gguf \\
        --prompt "The quick brown fox"
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.workflow import SpeculativeDecodingWorkflow
from src.strategies.registry import print_strategies
from src.utils.config import load_config, validate_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run speculative decoding with llama.cpp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # CLI overrides for common settings
    parser.add_argument(
        "--target-model", type=str, default=None,
        help="Override target model path",
    )
    parser.add_argument(
        "--draft-model", type=str, default=None,
        help="Override draft model path",
    )
    parser.add_argument(
        "--strategy", type=str, default=None,
        choices=["draft", "ngram_simple", "ngram_map_k", "ngram_map_k4v", "ngram_mod", "ngram_cache"],
        help="Override speculation strategy",
    )
    parser.add_argument(
        "--prompt", type=str, default=None,
        help="Override generation prompt",
    )
    parser.add_argument(
        "--n-predict", type=int, default=None,
        help="Override number of tokens to generate",
    )
    parser.add_argument(
        "--draft-max", type=int, default=None,
        help="Override maximum draft tokens per step",
    )
    parser.add_argument(
        "--n-gpu-layers", type=int, default=None,
        help="Override GPU layers for target model",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the command without executing it",
    )
    parser.add_argument(
        "--list-strategies", action="store_true",
        help="List available speculation strategies and exit",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_strategies:
        print_strategies()
        return 0

    logger.info("Loading configuration from: %s", args.config)
    config = load_config(args.config)

    # Apply CLI overrides
    if args.target_model:
        config.target_model.path = args.target_model
    if args.draft_model:
        config.draft_model.path = args.draft_model
    if args.strategy:
        config.strategy = args.strategy
    if args.prompt:
        config.generation.prompt = args.prompt
    if args.n_predict is not None:
        config.generation.n_predict = args.n_predict
    if args.draft_max is not None:
        config.speculation.n_max = args.draft_max
    if args.n_gpu_layers is not None:
        config.target_model.n_gpu_layers = args.n_gpu_layers

    workflow = SpeculativeDecodingWorkflow(config)
    result = workflow.run(dry_run=args.dry_run)

    if result.success:
        if result.stdout:
            print(result.stdout)
        logger.info("Workflow completed successfully")
        return 0
    else:
        logger.error("Workflow failed (return code: %d)", result.return_code)
        if result.stderr:
            logger.error("stderr: %s", result.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
