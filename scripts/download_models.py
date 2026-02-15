#!/usr/bin/env python3
"""
Download recommended model pairs for speculative decoding.

Fetches compatible target and draft models from HuggingFace Hub.
Models are saved to the local 'models/' directory.

Usage:
    python scripts/download_models.py --list
    python scripts/download_models.py --pair Llama-3.1-8B-Instruct
    python scripts/download_models.py --repo bartowski/Llama-3.2-1B-Instruct-GGUF --file Llama-3.2-1B-Instruct-Q4_K_M.gguf
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.model_downloader import (
    RECOMMENDED_PAIRS,
    download_model,
    list_recommended_pairs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download GGUF models for speculative decoding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--list", action="store_true",
        help="List recommended model pairs and exit",
    )
    parser.add_argument(
        "--pair", type=str, default=None,
        help="Download a recommended target/draft pair by family name",
    )
    parser.add_argument(
        "--repo", type=str, default=None,
        help="HuggingFace repository ID to download from",
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Specific GGUF filename to download from the repository",
    )
    parser.add_argument(
        "--output-dir", type=str, default="models",
        help="Directory to save downloaded models (default: models/)",
    )
    parser.add_argument(
        "--token", type=str, default=None,
        help="HuggingFace API token for gated models",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list:
        list_recommended_pairs()
        return 0

    if args.pair:
        if args.pair not in RECOMMENDED_PAIRS:
            logger.error(
                "Unknown model pair '%s'. Use --list to see available pairs.",
                args.pair,
            )
            return 1

        pair = RECOMMENDED_PAIRS[args.pair]

        logger.info("Downloading target model for %s...", args.pair)
        target_path = download_model(
            repo_id=pair["target"]["repo"],
            filename=pair["target"]["file"],
            output_dir=args.output_dir,
            token=args.token,
        )
        logger.info("Target model saved to: %s", target_path)

        logger.info("Downloading draft model for %s...", args.pair)
        draft_path = download_model(
            repo_id=pair["draft"]["repo"],
            filename=pair["draft"]["file"],
            output_dir=args.output_dir,
            token=args.token,
        )
        logger.info("Draft model saved to: %s", draft_path)

        print(f"\nModels downloaded successfully!")
        print(f"  Target: {target_path}")
        print(f"  Draft:  {draft_path}")
        print(f"\nUpdate your config file with these paths to get started.")
        return 0

    if args.repo and args.file:
        path = download_model(
            repo_id=args.repo,
            filename=args.file,
            output_dir=args.output_dir,
            token=args.token,
        )
        print(f"\nModel downloaded to: {path}")
        return 0

    logger.error("Specify --pair, --list, or both --repo and --file.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
