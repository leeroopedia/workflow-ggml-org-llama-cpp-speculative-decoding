"""
Download GGUF models from HuggingFace Hub.

Provides a helper to download compatible target and draft model pairs
for speculative decoding workflows.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def download_model(
    repo_id: str,
    filename: str,
    output_dir: str = "models",
    token: Optional[str] = None,
) -> str:
    """Download a GGUF model file from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repository ID (e.g., 'bartowski/Llama-3.2-1B-Instruct-GGUF').
        filename: Name of the GGUF file in the repository.
        output_dir: Local directory to save the downloaded file.
        token: Optional HuggingFace API token for gated models.

    Returns:
        The local path to the downloaded model file.

    Raises:
        ImportError: If huggingface_hub is not installed.
        Exception: If the download fails.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required for model downloads. "
            "Install it with: pip install huggingface-hub"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s from %s...", filename, repo_id)

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(output_path),
        token=token,
    )

    logger.info("Downloaded model to: %s", local_path)
    return local_path


# Well-known compatible model pairs for speculative decoding.
# Each entry maps a target model family to a recommended draft model.
RECOMMENDED_PAIRS = {
    "Llama-3.1-8B-Instruct": {
        "target": {
            "repo": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        },
        "draft": {
            "repo": "bartowski/Llama-3.2-1B-Instruct-GGUF",
            "file": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        },
    },
    "Llama-3.1-70B-Instruct": {
        "target": {
            "repo": "bartowski/Meta-Llama-3.1-70B-Instruct-GGUF",
            "file": "Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf",
        },
        "draft": {
            "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
            "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        },
    },
    "Qwen2.5-7B-Instruct": {
        "target": {
            "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF",
            "file": "qwen2.5-7b-instruct-q4_k_m.gguf",
        },
        "draft": {
            "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "file": "qwen2.5-0.5b-instruct-q8_0.gguf",
        },
    },
}


def list_recommended_pairs() -> None:
    """Print a table of recommended target/draft model pairs."""
    print("\nRecommended Model Pairs for Speculative Decoding")
    print("=" * 70)
    print(f"{'Model Family':<30} {'Target Size':<15} {'Draft Size':<15}")
    print("-" * 70)
    for family, pair in RECOMMENDED_PAIRS.items():
        target_file = pair["target"]["file"]
        draft_file = pair["draft"]["file"]
        print(f"{family:<30} {target_file:<15} {draft_file:<15}")
    print()
