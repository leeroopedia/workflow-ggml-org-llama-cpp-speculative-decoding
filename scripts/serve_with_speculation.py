#!/usr/bin/env python3
"""
Start llama-server with speculative decoding enabled.

Launches an OpenAI-compatible HTTP server that uses speculative decoding
to accelerate text generation. Clients can connect using any OpenAI SDK
or compatible HTTP client.

Usage:
    python scripts/serve_with_speculation.py --config config/default.yaml
    python scripts/serve_with_speculation.py --config config/default.yaml --host 0.0.0.0 --port 8080
    python scripts/serve_with_speculation.py --help

Example client request (after server is running):
    curl http://localhost:8080/v1/chat/completions \\
        -H "Content-Type: application/json" \\
        -d '{"model": "local", "messages": [{"role": "user", "content": "Hello!"}]}'
"""

import argparse
import logging
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.cli_builder import build_server_command, format_command
from src.utils.config import load_config, validate_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start llama-server with speculative decoding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="Server bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=8080,
        help="Server listen port (default: 8080)",
    )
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
        "--dry-run", action="store_true",
        help="Print the command without executing it",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    logger.info("Loading configuration from: %s", args.config)
    config = load_config(args.config)

    if args.target_model:
        config.target_model.path = args.target_model
    if args.draft_model:
        config.draft_model.path = args.draft_model
    if args.strategy:
        config.strategy = args.strategy

    validate_config(config)

    try:
        cmd = build_server_command(config, host=args.host, port=args.port)
    except FileNotFoundError as e:
        logger.error(str(e))
        return 1

    cmd_str = format_command(cmd)
    logger.info("Server command: %s", cmd_str)

    if args.dry_run:
        print(cmd_str)
        return 0

    logger.info("Starting llama-server on %s:%d ...", args.host, args.port)
    logger.info("Press Ctrl+C to stop the server")

    process = subprocess.Popen(cmd)

    def handle_signal(sig: int, frame: object) -> None:
        logger.info("Shutting down server...")
        process.terminate()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    return_code = process.wait()
    logger.info("Server exited with code %d", return_code)
    return return_code


if __name__ == "__main__":
    sys.exit(main())
