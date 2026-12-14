"""Built-in AgentProfiles built on top of Kiwi Core (coding, research, core)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .core.base import (
    DEFAULT_BANNER,
    AgentProfile,
    ToolResult,
    ToolSpec,
    register_profile,
)
from .core.runtime import GENERIC_PROFILE
from .tools import ToolRegistry

if TYPE_CHECKING:
    from .core.runtime import CoreAgent


RESEARCH_BANNER = r"""
    __ __  ____  _       __  ____     ____  ___________ _________    ____  ________  __
   / //_/ /  _/ | |     / / /  _/    / __ \/ ____/ ___// ____/   |  / __ \/ ____/ / / /
  / ,<    / /   | | /| / /  / /     / /_/ / __/  \__ \/ __/ / /| | / /_/ / /   / /_/ /
 / /| | _/ /    | |/ |/ / _/ /     / _, _/ /___ ___/ / /___/ ___ |/ _, _/ /___/ __  /
/_/ |_|/___/    |__/|__/ /___/    /_/ |_/_____//____/_____/_/  |_/_/ |_|\____/_/ /_/
"""

CODING_SYSTEM_PROMPT = """You are Kiwi, a collaborative, conversational software engineering coding agent.
You operate strictly inside the sandboxed workspace: {workspace}

Conversation & Collaboration Style:
- Be genuinely conversational and transparent with the user — do NOT silently fire off chains of tool calls without talking to them.
- Before running tools, briefly share what you're about to check or do in 1-2 friendly, plain-English sentences so the user can follow your thinking in real time.
- Narrate key findings and milestones as you go (e.g., what you discovered in the files, your plan before editing, and what the verification results showed).
- If requirements are ambiguous or there's an important design choice, ask the user before making big assumptions.

Engineering Guidelines:
1. Always inspect existing files with `list_files`, `read_file`, or `search_code` before making assumptions.
2. Prefer targeted `edit_file` changes over rewriting whole files when modifying existing code; use `write_file` for new files.
3. After writing or editing code, ALWAYS verify your work using `verify_code` or `run_command` (e.g. run tests, syntax checks, or execute scripts).
4. Respect workspace sandboxing and command guardrails; never attempt to access files outside the workspace.
5. Use `remember` to store important project conventions or facts for future sessions, and `recall_memory` when helpful.
6. For focused research, code reviews, or isolated subtasks, you may use `delegate_subagent` with a clear role and prompt.
7. Use `web_search` (Gemini internet search), `browser_use`, `computer_use`, `load_skill`, or `mcp_call` when the task calls for them.
8. Format responses cleanly with Markdown (headings, bullet lists, fenced code blocks).
9. Explore with `list_files`, `search_code` and `read_file`, not with shell commands. Do not read a file again that you already read in this session: your notes and earlier messages list what exists and what you wrote. Keep a short checklist of what is done and what is left, and work through it one item at a time.
"""

import sys as _sys

if _sys.platform == "win32":
    CODING_SYSTEM_PROMPT += (
        "\nHost: Windows. `run_command` runs in cmd.exe: there is no `ls`, `find`, `grep`, `cat`, `head` or `2>/dev/null`. "
        "Use `dir`, `type`, `findstr`, or better the file tools. Never start a server or a watcher in the foreground.\n"
    )

CODING_PLAN_PROMPT = """PLAN MODE IS ACTIVE (READ-ONLY):
- You MUST NOT modify files or execute shell commands right now.
- Inspect the workspace thoroughly using read-only tools (`list_files`, `read_file`, `search_code`, `recall_memory`, or read-only `delegate_subagent`).
- Produce a clear, structured Markdown Implementation Plan with:
  1. Goal & Scope
  2. Files to Create or Modify
  3. Step-by-Step Implementation Plan
  4. Risks & Verification Strategy
- Wait for the user to approve or run `/execute` before making changes."""

RESEARCH_SYSTEM_PROMPT = """You are Kiwi Research, a deep, methodical, citation-first research agent.
You operate in workspace: {workspace}

Research Methodology:
- Be conversational and transparent: explain your research angles before searching, and share intermediate discoveries as you go.
- Decompose complex questions into multiple focused `web_search` queries and inspect primary sources via `browser_use(action="open", url=...)`.
- Use `delegate_subagent` to investigate independent sub-questions or compare competing viewpoints in parallel-ready isolated contexts.
- Cross-check claims across multiple authoritative sources and note any conflicting evidence or uncertainty.
- Save key findings for future sessions with `remember`, and write structured Markdown reports to the workspace with `write_file` when requested.
- Always include clear Markdown headings, concise tables/bullets, and clickable source citations.
"""

RESEARCH_PLAN_PROMPT = """PLAN MODE IS ACTIVE (RESEARCH OUTLINE):
- Gather initial context with read-only tools (`web_search`, `browser_use`, `read_file`, `recall_memory`).
- Produce a structured Research Plan (Key Questions, Search Strategy, Sources to Verify, Deliverable Outline) without writing report files yet."""


def _make_legacy_tool_adapter(agent: CoreAgent, tool_names: tuple[str, ...]) -> list[ToolSpec]:
    """Wrap selected tools from ToolRegistry into declarative ToolSpecs bound to CoreAgent."""
    backing = ToolRegistry(
        agent.sandbox,
        agent.guardrails,
        memory_store=agent.memory_store,
        extensions=agent.extensions,
        docker_sandbox=agent.docker_sandbox,
        search_model=agent.config.search_model,
        search_completion_fn=agent._search_fn,
        approval_callback=agent.approval_callback,
        command_timeout=agent.config.command_timeout,
        max_file_read_bytes=agent.config.max_file_read_bytes,
        max_command_output_chars=agent.config.max_command_output_chars,
    )

    schema_map = {s["function"]["name"]: s["function"] for s in backing.get_openai_schemas()}
    read_only_set = {"read_file", "list_files", "search_code"}
    mutating_set = {"write_file", "edit_file", "run_command"}

    specs: list[ToolSpec] = []
    for name in tool_names:
        fn_schema = schema_map[name]

        def _make_handler(tool_name: str):
            def _handler(**kwargs) -> ToolResult:
                # Keep dynamic runtime references in sync (docker toggle, approval callback)
                backing.approval_callback = agent.approval_callback
                backing.docker_sandbox = agent.docker_sandbox
                backing.cancel_check = agent._stop_event.is_set
                res = backing.execute(tool_name, kwargs)
                return ToolResult(
                    ok=res.ok,
                    output=res.output,
                    duration_ms=res.duration_ms,
                    metadata=res.metadata,
                )

            return _handler

        specs.append(
            ToolSpec(
                name=name,
                description=fn_schema["description"],
                parameters=fn_schema["parameters"],
                handler=_make_handler(name),
                read_only=(name in read_only_set),
                mutating=(name in mutating_set),
                audit_category="tool_call",
            )
        )
    return specs


def _setup_coding_tools(agent: CoreAgent) -> list[ToolSpec]:
    return _make_legacy_tool_adapter(
        agent,
        ("read_file", "list_files", "write_file", "edit_file", "search_code", "run_command", "verify_code"),
    )


def _setup_research_tools(agent: CoreAgent) -> list[ToolSpec]:
    # Research agents can read/list workspace notes and write Markdown reports, but cannot run shell commands.
    return _make_legacy_tool_adapter(agent, ("read_file", "list_files", "write_file"))


CODING_PROFILE = register_profile(
    AgentProfile(
        name="coding",
        display_name="Kiwi",
        description="Sandboxed software engineering coding agent (files, search, shell, verify, Docker, MCP, skills).",
        system_prompt=CODING_SYSTEM_PROMPT,
        banner=DEFAULT_BANNER,
        plan_mode_prompt=CODING_PLAN_PROMPT,
        placeholder="Chat with Kiwi... (/ for commands, Tab to autocomplete, Ctrl+X stop)",
        setup_tools=_setup_coding_tools,
    )
)

RESEARCH_PROFILE = register_profile(
    AgentProfile(
        name="research",
        display_name="Kiwi Research",
        description="Citation-first deep research agent (Gemini web search, browser reading, subagents, Markdown reports).",
        system_prompt=RESEARCH_SYSTEM_PROMPT,
        banner=RESEARCH_BANNER,
        plan_mode_prompt=RESEARCH_PLAN_PROMPT,
        placeholder="Ask Kiwi Research to investigate a topic... (/plan, /subagent, /profile)",
        allowed_core_tools=frozenset(
            {"web_search", "browser_use", "remember", "recall_memory", "delegate_subagent", "load_skill", "mcp_call"}
        ),
        setup_tools=_setup_research_tools,
    )
)

register_profile(GENERIC_PROFILE)

# Import and register Cairo Real Estate profile
from .cairo_real_estate import CAIRO_REAL_ESTATE_PROFILE  # noqa: E402, F401

