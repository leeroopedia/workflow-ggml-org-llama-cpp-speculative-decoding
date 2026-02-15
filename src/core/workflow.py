"""
Speculative decoding workflow orchestrator.

Implements the five-step workflow:
  1. Select speculation strategy
  2. Load target model
  3. Load draft model (or initialize n-gram structures)
  4. Configure speculation parameters
  5. Run speculative generation

This module coordinates the steps by building and executing the appropriate
llama.cpp CLI commands based on the workflow configuration.
"""

import logging
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Optional

from src.strategies.registry import get_strategy
from src.utils.cli_builder import (
    build_server_command,
    build_speculative_simple_command,
    format_command,
)
from src.utils.config import WorkflowConfig, validate_config

logger = logging.getLogger(__name__)


@dataclass
class WorkflowResult:
    """Result from a speculative decoding workflow run."""

    success: bool
    command: str
    return_code: int = 0
    stdout: str = ""
    stderr: str = ""
    n_predict: int = 0
    n_drafted: int = 0
    n_accepted: int = 0
    acceptance_rate: float = 0.0
    tokens_per_second: float = 0.0


class SpeculativeDecodingWorkflow:
    """Orchestrates the speculative decoding workflow.

    This class implements the five steps of the speculative decoding workflow,
    validating configuration, selecting the strategy, and executing the
    appropriate llama.cpp binary.

    Args:
        config: The workflow configuration.
    """

    def __init__(self, config: WorkflowConfig) -> None:
        self.config = config
        self._strategy_info = None

    def step1_select_strategy(self) -> None:
        """Step 1: Validate and select the speculation strategy.

        Raises:
            ValueError: If the strategy is invalid or misconfigured.
        """
        logger.info("Step 1: Selecting speculation strategy '%s'", self.config.strategy)

        self._strategy_info = get_strategy(self.config.strategy)

        if self._strategy_info.requires_draft_model and not self.config.draft_model.path:
            raise ValueError(
                f"Strategy '{self.config.strategy}' requires a draft model. "
                "Set draft_model.path in the configuration."
            )

        if not self._strategy_info.requires_draft_model:
            logger.info(
                "Using draftless strategy '%s' -- no draft model needed",
                self._strategy_info.display_name,
            )

        logger.info(
            "Strategy: %s -- %s",
            self._strategy_info.display_name,
            self._strategy_info.description[:80] + "...",
        )

    def step2_load_target_model(self) -> None:
        """Step 2: Validate that the target model is accessible.

        The actual model loading happens inside the llama.cpp binary.
        This step verifies the configuration is valid.
        """
        logger.info("Step 2: Validating target model at '%s'", self.config.target_model.path)
        logger.info(
            "  Context size: %d, Batch size: %d, GPU layers: %d, Threads: %d",
            self.config.target_model.n_ctx,
            self.config.target_model.n_batch,
            self.config.target_model.n_gpu_layers,
            self.config.target_model.n_threads,
        )

    def step3_load_draft_model(self) -> None:
        """Step 3: Validate the draft model or n-gram configuration.

        For draft model strategies, checks the draft model path.
        For n-gram strategies, logs the n-gram parameters.
        """
        if self._strategy_info and self._strategy_info.requires_draft_model:
            logger.info("Step 3: Validating draft model at '%s'", self.config.draft_model.path)
            logger.info(
                "  GPU layers: %d, Context size: %s",
                self.config.draft_model.n_gpu_layers,
                self.config.draft_model.n_ctx if self.config.draft_model.n_ctx > 0 else "auto",
            )
        else:
            logger.info("Step 3: Configuring n-gram parameters")
            logger.info(
                "  N-gram size (key): %d, M-gram size (value): %d, Min hits: %d",
                self.config.ngram.size_n,
                self.config.ngram.size_m,
                self.config.ngram.min_hits,
            )

    def step4_configure_speculation(self) -> None:
        """Step 4: Log the speculation parameters."""
        logger.info("Step 4: Configuring speculation parameters")
        logger.info(
            "  Max draft tokens: %d, Min draft tokens: %d",
            self.config.speculation.n_max,
            self.config.speculation.n_min,
        )
        logger.info(
            "  Min probability: %.2f, Split probability: %.2f",
            self.config.speculation.p_min,
            self.config.speculation.p_split,
        )

    def step5_run_generation(self, dry_run: bool = False) -> WorkflowResult:
        """Step 5: Execute speculative generation.

        Builds the CLI command and runs the llama.cpp binary.

        Args:
            dry_run: If True, print the command without executing it.

        Returns:
            A WorkflowResult with execution details.
        """
        logger.info("Step 5: Running speculative generation")

        cmd = build_speculative_simple_command(self.config)
        cmd_str = format_command(cmd)

        logger.info("Command: %s", cmd_str)

        if dry_run:
            logger.info("Dry run -- not executing command")
            return WorkflowResult(success=True, command=cmd_str)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=None,
            )

            return WorkflowResult(
                success=result.returncode == 0,
                command=cmd_str,
                return_code=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        except FileNotFoundError:
            logger.error(
                "llama.cpp binary not found. Build it first with: "
                "cmake --build build --target llama-speculative-simple"
            )
            return WorkflowResult(
                success=False,
                command=cmd_str,
                return_code=-1,
                stderr="Binary not found",
            )
        except subprocess.TimeoutExpired:
            logger.error("Generation timed out")
            return WorkflowResult(
                success=False,
                command=cmd_str,
                return_code=-2,
                stderr="Timeout",
            )

    def run(self, dry_run: bool = False) -> WorkflowResult:
        """Execute the full speculative decoding workflow.

        Runs all five steps in sequence.

        Args:
            dry_run: If True, print the command without executing.

        Returns:
            A WorkflowResult with execution details.
        """
        validate_config(self.config)

        self.step1_select_strategy()
        self.step2_load_target_model()
        self.step3_load_draft_model()
        self.step4_configure_speculation()
        return self.step5_run_generation(dry_run=dry_run)
