"""Configuration for the Kiwi Coding Agent harness."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Runtime configuration for the Kiwi coding agent."""

    workspace: Path = Field(default_factory=lambda: Path.cwd().resolve())
    model: str = Field(
        default_factory=lambda: os.getenv("KIWI_MODEL")
        or os.getenv("AGENTOPS_MODEL", "openai/gpt-4o-mini")
    )
    classifier_model: str | None = Field(
        default_factory=lambda: os.getenv("KIWI_CLASSIFIER_MODEL")
        or os.getenv("AGENTOPS_CLASSIFIER_MODEL")
        or None
    )
    search_model: str = Field(
        default_factory=lambda: os.getenv("KIWI_SEARCH_MODEL", "gemini/gemini-2.5-flash")
    )
    # Reasoning effort sent to the model (none/minimal/low/medium/high/xhigh/max or 0-0.99). None = do not send, so the
    # server's own default applies. Set with KIWI_REASONING_EFFORT, e.g. for a local Inkling-2-Mini served by Strata.
    reasoning_effort: str | None = Field(
        default_factory=lambda: os.getenv("KIWI_REASONING_EFFORT") or None
    )
    enable_safety_classifier: bool = True
    plan_mode: bool = False
    docker_sandbox: bool = False
    docker_image: str = Field(
        default_factory=lambda: os.getenv("KIWI_DOCKER_IMAGE", "alpine:3.20")
    )
    max_steps: int = Field(
        default_factory=lambda: int(
            os.getenv("KIWI_MAX_STEPS") or os.getenv("AGENTOPS_MAX_STEPS", "0")
        )
    )  # 0 = dynamic / unlimited (with loop guard & user interrupt)
    repeat_tool_limit: int = 4
    llm_max_retries: int = 2
    llm_retry_backoff_s: float = 1.5
    max_context_tokens: int = Field(
        default_factory=lambda: int(
            os.getenv("KIWI_MAX_CONTEXT_TOKENS")
            or os.getenv("AGENTOPS_MAX_CONTEXT_TOKENS", "32000")
        )
    )
    command_timeout: int = Field(
        default_factory=lambda: int(
            os.getenv("KIWI_COMMAND_TIMEOUT")
            or os.getenv("AGENTOPS_COMMAND_TIMEOUT", "30")
        )
    )
    max_file_read_bytes: int = 100_000
    max_command_output_chars: int = 12_000
    temperature: float = 0.1
    state_dir: Path | None = None
    allow_network_commands: bool = False
    auto_checkpoint: bool = True

    def resolved_workspace(self) -> Path:
        return self.workspace.expanduser().resolve()

    def resolved_state_dir(self) -> Path:
        if self.state_dir is not None:
            return self.state_dir.expanduser().resolve()
        ws = self.resolved_workspace()
        kiwi_dir = ws / ".kiwi"
        legacy_dir = ws / ".agentops"
        if not kiwi_dir.exists() and legacy_dir.exists():
            return legacy_dir
        return kiwi_dir
