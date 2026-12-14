"""CLI entrypoint for the Kiwi coding agent harness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .audit_web import create_audit_server
from .config import AgentConfig
from .core.base import get_profile, list_profiles
from .core.runtime import CoreAgent
from .events import (
    AgentError,
    AgentEvent,
    AssistantMessage,
    StepFinished,
    StepStarted,
    SubagentFinished,
    SubagentStarted,
    SystemNotice,
    ToolCallFinished,
    ToolCallStarted,
)
from .extensions import ExtensionManager
from .guardrails import ApprovalRequest
from .memory import MemoryStore
from . import profiles as _builtin_profiles  # noqa: F401  (registers coding, research, core)
from .tui import KiwiTUI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kiwi",
        description="Kiwi — Sandboxed coding agent with Alpine Docker, MCP, Skills, AGENTS.md, Browser/Computer Use, Gemini Search, and Audit Web UI.",
    )
    parser.add_argument(
        "-p",
        "--profile",
        type=str,
        default="coding",
        help="Agent profile to run: coding, research, cairo_real_estate, core, or 'module.path:PROFILE' (default: coding).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace directory to sandbox Kiwi to (default: current directory).",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="LiteLLM model name (e.g. openai/gpt-4o-mini, anthropic/claude-sonnet-4-20250514, gemini/gemini-2.5-flash).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional per-turn step cap (0 = dynamic / unlimited, the default).",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="Token budget before automatic context compaction.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Default shell command timeout in seconds.",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow network CLI commands in command guardrails and Docker sandbox.",
    )
    parser.add_argument(
        "--no-auto-checkpoint",
        action="store_true",
        help="Disable automatic recovery checkpointing.",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Start in read-only Plan Mode.",
    )
    parser.add_argument(
        "--docker",
        action="store_true",
        help="Run shell commands inside an isolated Alpine Linux Docker container.",
    )
    parser.add_argument(
        "--docker-image",
        type=str,
        default=None,
        help="Docker image for full sandboxing (default: alpine:3.20).",
    )
    parser.add_argument(
        "--search-model",
        type=str,
        default=None,
        help="Gemini model used for internet search via LiteLLM (default: gemini/gemini-2.5-flash).",
    )
    parser.add_argument(
        "--classifier-model",
        type=str,
        default=None,
        help="LiteLLM model used for the safety classification guardrail.",
    )
    parser.add_argument(
        "--no-classifier",
        action="store_true",
        help="Disable the safety classification model guardrail.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        default=None,
        metavar="SESSION_ID",
        help="Resume the latest session for this workspace (or a specific SESSION_ID).",
    )
    parser.add_argument(
        "--once",
        type=str,
        default=None,
        help="Run a single prompt non-interactively and print trace + answer.",
    )
    return parser


def _handle_subcommand(argv: list[str]) -> bool:
    """Handle `kiwi profiles`, `kiwi mcp ...`, `kiwi skill ...`, and `kiwi audit ...` subcommands."""
    if not argv or argv[0] not in {"profiles", "mcp", "skill", "audit"}:
        return False

    cmd = argv[0]
    if cmd == "profiles":
        for p in list_profiles():
            print(f"- {p.name:<10} ({p.display_name}): {p.description}")
        return True
    rest = argv[1:]
    ws = Path.cwd().resolve()
    # Allow optional --workspace before or after subcommand args
    if "--workspace" in rest:
        idx = rest.index("--workspace")
        if idx + 1 < len(rest):
            ws = Path(rest[idx + 1]).expanduser().resolve()
            rest = rest[:idx] + rest[idx + 2 :]

    cfg = AgentConfig(workspace=ws)
    state_dir = cfg.resolved_state_dir()
    ext = ExtensionManager(ws, state_dir)

    if cmd == "mcp":
        if not rest or rest[0] == "list":
            mcps = ext.list_mcps()
            if not mcps:
                print("No MCP servers installed.")
            for m in mcps:
                print(f"- {m.name}: {m.command} {' '.join(m.args)}")
            return True
        if rest[0] == "add" and len(rest) >= 3:
            info = ext.install_mcp(rest[1], rest[2], rest[3:])
            print(f"Installed MCP server '{info.name}' ({info.command} {' '.join(info.args)}).")
            return True
        if rest[0] == "remove" and len(rest) >= 2:
            print("Removed." if ext.remove_mcp(rest[1]) else f"MCP '{rest[1]}' not found.")
            return True
        print("Usage: kiwi mcp [list | add <name> <command> [args...] | remove <name>]")
        return True

    if cmd == "skill":
        if not rest or rest[0] == "list":
            skills = ext.list_skills()
            if not skills:
                print("No skills installed.")
            for s in skills:
                print(f"- {s.name}: {s.description} ({s.path})")
            return True
        if rest[0] == "install" and len(rest) >= 3:
            info = ext.install_skill(rest[1], " ".join(rest[2:]))
            print(f"Installed skill '{info.name}' -> {info.path}")
            return True
        if rest[0] == "remove" and len(rest) >= 2:
            print("Removed." if ext.remove_skill(rest[1]) else f"Skill '{rest[1]}' not found.")
            return True
        print("Usage: kiwi skill [list | install <name> <path-or-text> | remove <name>]")
        return True

    if cmd == "audit":
        port = 8765
        if "--port" in rest:
            idx = rest.index("--port")
            if idx + 1 < len(rest):
                port = int(rest[idx + 1])
        store = MemoryStore(state_dir)
        server = create_audit_server(store, host="127.0.0.1", port=port)
        print(f"Kiwi Audit Log Web UI running at http://127.0.0.1:{port} (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
        return True

    return False


def _print_cli_event(event: AgentEvent) -> None:
    if isinstance(event, StepStarted):
        label = f"Step {event.step}/{event.max_steps}" if event.max_steps > 0 else f"Step {event.step}"
        print(f"\n[{label} | ctx ~{event.context_tokens} tok]")
    elif isinstance(event, ToolCallStarted):
        print(f"  -> {event.tool_name}({event.arguments})")
    elif isinstance(event, ToolCallFinished):
        status = "OK" if event.ok else "ERR"
        print(f"  <- {event.tool_name} [{status} {event.duration_ms:.0f}ms]")
    elif isinstance(event, StepFinished):
        print(f"  [Step {event.step} elapsed: {event.duration_s:.2f}s | LLM {event.llm_duration_s:.2f}s]")
    elif isinstance(event, SubagentStarted):
        print(f"  >> Subagent [{event.role}]: {event.prompt[:100]}")
    elif isinstance(event, SubagentFinished):
        print(f"  << Subagent [{event.role}] ({event.duration_s:.2f}s)")
    elif isinstance(event, AssistantMessage):
        prefix = "\n" if event.is_final else "Kiwi: "
        print(f"{prefix}{event.content}")
    elif isinstance(event, SystemNotice):
        print(f"[Notice] {event.message}")
    elif isinstance(event, AgentError):
        print(f"[Error] {event.message}")


def _cli_approval_prompt(req: ApprovalRequest) -> bool:
    print(f"\n[APPROVAL REQUIRED | risk={req.risk_level}] {req.reason}")
    print(f"  Command: {req.command}")
    try:
        ans = input("  Approve execution? [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in {"y", "yes"}


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if _handle_subcommand(raw_argv):
        return

    args = build_parser().parse_args(raw_argv)

    config_kwargs: dict[str, object] = {
        "workspace": args.workspace.expanduser().resolve(),
        "allow_network_commands": args.allow_network,
        "auto_checkpoint": not args.no_auto_checkpoint,
        "plan_mode": args.plan,
        "docker_sandbox": args.docker,
        "enable_safety_classifier": not args.no_classifier,
    }
    if args.docker_image:
        config_kwargs["docker_image"] = args.docker_image
    if args.search_model:
        config_kwargs["search_model"] = args.search_model
    if args.classifier_model:
        config_kwargs["classifier_model"] = args.classifier_model
    if args.model:
        config_kwargs["model"] = args.model
    elif os.getenv("KIWI_MODEL"):
        config_kwargs["model"] = os.environ["KIWI_MODEL"]
    elif os.getenv("AGENTOPS_MODEL"):
        config_kwargs["model"] = os.environ["AGENTOPS_MODEL"]
    if args.max_steps is not None:
        config_kwargs["max_steps"] = args.max_steps
    if args.max_context_tokens is not None:
        config_kwargs["max_context_tokens"] = args.max_context_tokens
    if args.timeout is not None:
        config_kwargs["command_timeout"] = args.timeout

    config = AgentConfig(**config_kwargs)  # type: ignore[arg-type]
    profile = get_profile(args.profile)
    agent = CoreAgent(config, profile=profile)

    resumed = False
    if args.resume:
        if args.resume == "latest":
            resumed = agent.resume_latest_session() is not None
        else:
            agent.load_session(args.resume)
            resumed = True

    if args.once:
        agent.set_approval_callback(_cli_approval_prompt)
        agent.run_turn(args.once, on_event=_print_cli_event)
        print(f"\nUsage: {agent.usage.format_compact()}")
        return

    app = KiwiTUI(agent, resumed=resumed)
    # Mouse capture is ON by default (wheel scrolls the chat; hold Shift to select text with the terminal).
    # KIWI_NO_MOUSE=1 turns it off so plain drag-select works, but then the wheel does not scroll.
    app.run(mouse=not os.environ.get("KIWI_NO_MOUSE"))


if __name__ == "__main__":
    main()
