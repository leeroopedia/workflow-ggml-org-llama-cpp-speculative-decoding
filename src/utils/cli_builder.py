"""
Build llama.cpp CLI commands from workflow configuration.

Translates WorkflowConfig into the command-line arguments expected by
llama.cpp's speculative-simple example or llama-server.
"""

import logging
import shutil
from typing import List, Optional

from src.utils.config import WorkflowConfig

logger = logging.getLogger(__name__)

# Mapping from config strategy names to llama.cpp --spec-type values
STRATEGY_TO_SPEC_TYPE = {
    "draft": None,  # Draft model uses --model-draft, not --spec-type
    "ngram_simple": "ngram-simple",
    "ngram_map_k": "ngram-map-k",
    "ngram_map_k4v": "ngram-map-k4v",
    "ngram_mod": "ngram-mod",
    "ngram_cache": "ngram-cache",
}


def find_executable(name: str, search_paths: Optional[List[str]] = None) -> Optional[str]:
    """Locate a llama.cpp executable on the system.

    Args:
        name: The executable name (e.g., 'llama-speculative-simple').
        search_paths: Additional directories to search.

    Returns:
        The full path to the executable, or None if not found.
    """
    # Check PATH first
    path = shutil.which(name)
    if path:
        return path

    # Check common build locations
    common_locations = [
        "./build/bin",
        "../llama.cpp/build/bin",
        "/usr/local/bin",
    ]
    if search_paths:
        common_locations = search_paths + common_locations

    for directory in common_locations:
        candidate = f"{directory}/{name}"
        path = shutil.which(candidate)
        if path:
            return path

    return None


def build_speculative_simple_command(config: WorkflowConfig) -> List[str]:
    """Build the command to run llama.cpp's speculative-simple example.

    This maps the WorkflowConfig to the CLI flags accepted by the
    speculative-simple binary from llama.cpp.

    Args:
        config: The workflow configuration.

    Returns:
        A list of command-line arguments suitable for subprocess.run().

    Raises:
        FileNotFoundError: If the speculative-simple binary cannot be found.
    """
    exe = find_executable("llama-speculative-simple")
    if not exe:
        raise FileNotFoundError(
            "Could not find 'llama-speculative-simple' binary. "
            "Build llama.cpp first: cmake --build build --target llama-speculative-simple"
        )

    cmd = [exe]

    # Target model
    cmd.extend(["--model", config.target_model.path])
    cmd.extend(["--ctx-size", str(config.target_model.n_ctx)])
    cmd.extend(["--batch-size", str(config.target_model.n_batch)])
    cmd.extend(["--threads", str(config.target_model.n_threads)])

    if config.target_model.n_gpu_layers >= 0:
        cmd.extend(["--n-gpu-layers", str(config.target_model.n_gpu_layers)])

    # Draft model (if using draft strategy)
    if config.strategy == "draft":
        cmd.extend(["--model-draft", config.draft_model.path])
        if config.draft_model.n_gpu_layers >= 0:
            cmd.extend(["--n-gpu-layers-draft", str(config.draft_model.n_gpu_layers)])
        if config.draft_model.n_ctx > 0:
            cmd.extend(["--ctx-size-draft", str(config.draft_model.n_ctx)])

    # Speculation parameters
    cmd.extend(["--draft-max", str(config.speculation.n_max)])
    if config.speculation.n_min > 0:
        cmd.extend(["--draft-min", str(config.speculation.n_min)])

    # N-gram strategy type
    spec_type = STRATEGY_TO_SPEC_TYPE.get(config.strategy)
    if spec_type:
        cmd.extend(["--spec-type", spec_type])
        cmd.extend(["--spec-ngram-size-n", str(config.ngram.size_n)])
        cmd.extend(["--spec-ngram-size-m", str(config.ngram.size_m)])
        if config.ngram.min_hits > 1:
            cmd.extend(["--spec-ngram-min-hits", str(config.ngram.min_hits)])

    # Sampling parameters
    cmd.extend(["--temp", str(config.sampling.temperature)])
    cmd.extend(["--top-k", str(config.sampling.top_k)])
    cmd.extend(["--top-p", str(config.sampling.top_p)])
    cmd.extend(["--min-p", str(config.sampling.min_p)])
    if config.sampling.seed >= 0:
        cmd.extend(["--seed", str(config.sampling.seed)])

    # Generation
    cmd.extend(["--n-predict", str(config.generation.n_predict)])
    cmd.extend(["--prompt", config.generation.prompt])

    if config.generation.use_color:
        cmd.append("--color")

    return cmd


def build_server_command(config: WorkflowConfig, host: str = "127.0.0.1", port: int = 8080) -> List[str]:
    """Build the command to run llama-server with speculative decoding.

    Args:
        config: The workflow configuration.
        host: Server bind address.
        port: Server listen port.

    Returns:
        A list of command-line arguments suitable for subprocess.run().

    Raises:
        FileNotFoundError: If the llama-server binary cannot be found.
    """
    exe = find_executable("llama-server")
    if not exe:
        raise FileNotFoundError(
            "Could not find 'llama-server' binary. "
            "Build llama.cpp first: cmake --build build --target llama-server"
        )

    cmd = [exe]

    # Server settings
    cmd.extend(["--host", host])
    cmd.extend(["--port", str(port)])

    # Target model
    cmd.extend(["--model", config.target_model.path])
    cmd.extend(["--ctx-size", str(config.target_model.n_ctx)])
    cmd.extend(["--batch-size", str(config.target_model.n_batch)])
    cmd.extend(["--threads", str(config.target_model.n_threads)])

    if config.target_model.n_gpu_layers >= 0:
        cmd.extend(["--n-gpu-layers", str(config.target_model.n_gpu_layers)])

    # Draft model
    if config.strategy == "draft":
        cmd.extend(["--model-draft", config.draft_model.path])
        if config.draft_model.n_gpu_layers >= 0:
            cmd.extend(["--n-gpu-layers-draft", str(config.draft_model.n_gpu_layers)])

    # Speculation
    cmd.extend(["--draft-max", str(config.speculation.n_max)])
    if config.speculation.n_min > 0:
        cmd.extend(["--draft-min", str(config.speculation.n_min)])

    # N-gram strategy
    spec_type = STRATEGY_TO_SPEC_TYPE.get(config.strategy)
    if spec_type:
        cmd.extend(["--spec-type", spec_type])
        cmd.extend(["--spec-ngram-size-n", str(config.ngram.size_n)])
        cmd.extend(["--spec-ngram-size-m", str(config.ngram.size_m)])
        if config.ngram.min_hits > 1:
            cmd.extend(["--spec-ngram-min-hits", str(config.ngram.min_hits)])

    return cmd


def format_command(cmd: List[str]) -> str:
    """Format a command list into a human-readable shell command string.

    Args:
        cmd: List of command-line arguments.

    Returns:
        A shell-safe string representation.
    """
    parts = []
    for arg in cmd:
        if " " in arg or '"' in arg or "'" in arg:
            # Quote arguments with special characters
            escaped = arg.replace("'", "'\\''")
            parts.append(f"'{escaped}'")
        else:
            parts.append(arg)
    return " ".join(parts)
