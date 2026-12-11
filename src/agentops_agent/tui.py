"""Dark charcoal + green-accented Textual TUI for the AgentOps Course Agent."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.suggester import Suggester
from textual.widgets import Button, Footer, Input, RichLog, Static

from .audit_web import start_audit_server_background
from .core.base import list_profiles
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
    UsageUpdated,
)
from .guardrails import ApprovalRequest

ASCII_BANNER = r"""
    __ __  ____  _       __  ____
   / //_/ /  _/ | |     / / /  _/
  / ,<    / /   | | /| / /  / /
 / /| | _/ /    | |/ |/ / _/ /
/_/ |_|/___/    |__/|__/ /___/
"""

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

# (command, usage, description, takes_arg)
SLASH_COMMANDS: list[tuple[str, str, str, bool]] = [
    ("/help", "/help", "Show available commands", False),
    ("/profile", "/profile [name|mod:attr]", "List or switch agent profile (coding, research, core)", False),
    ("/plan", "/plan [on|off|task]", "Toggle read-only Plan Mode or plan a task", False),
    ("/execute", "/execute", "Exit Plan Mode and execute the plan", False),
    ("/subagent", "/subagent [role |] prompt", "Call an isolated subagent by prompt", True),
    ("/mcp", "/mcp <list|add|remove> ...", "Manage installed MCP servers", True),
    ("/skill", "/skill <list|install|remove>", "Manage installed Skills (SKILL.md)", True),
    ("/audit", "/audit [port]", "Launch cross-session Audit Log Web UI", False),
    ("/docker", "/docker [on|off|image]", "Toggle Alpine Linux Docker sandboxing", False),
    ("/stop", "/stop", "Stop the current run (Ctrl+X)", False),
    ("/queue", "/queue [run|clear]", "Show, send or clear messages queued while the agent works", True),
    ("/continue", "/continue", "Continue an interrupted or errored turn", False),
    ("/resume", "/resume [session_id]", "Resume latest or specified session", False),
    ("/sessions", "/sessions", "List saved sessions", False),
    ("/load", "/load <session_id>", "Load a session and replay history", True),
    ("/max-steps", "/max-steps <N|auto>", "Set per-turn step cap or dynamic", True),
    ("/checkpoint", "/checkpoint [label]", "Save conversation + workspace snapshot", True),
    ("/checkpoints", "/checkpoints", "List saved checkpoints", False),
    ("/restore", "/restore <id>", "Restore a saved checkpoint", True),
    ("/memory", "/memory [query]", "Inspect persistent memories", False),
    ("/compact", "/compact", "Compact conversation context", False),
    ("/copy", "/copy [all]", "Copy the last answer (or the whole chat) to the clipboard (Ctrl+Y)", True),
    ("/model", "/model <name>", "Switch LiteLLM model", True),
    ("/clear", "/clear", "Start a fresh session", False),
    ("/quit", "/quit", "Exit Kiwi", False),
]

HELP_TEXT = "Available slash commands:\n" + "\n".join(
    f"  {usage:<22} {desc}" for _, usage, desc, _ in SLASH_COMMANDS
)


class CopyLog(RichLog):
    """The chat log, plus a plain-text copy of everything written to it, so /copy and Ctrl+Y can put the
    conversation on the clipboard (the log widget itself has no text selection)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.plain_blocks: list[str] = []

    def write(self, content, *args, **kwargs):  # noqa: ANN001
        try:
            buf = io.StringIO()
            Console(file=buf, width=110, color_system=None, force_terminal=False, legacy_windows=False).print(
                Text.from_markup(content) if isinstance(content, str) else content)
            self.plain_blocks.append(buf.getvalue().rstrip())
        except Exception:  # noqa: BLE001 - copying must never break the chat
            pass
        return super().write(content, *args, **kwargs)

    def clear(self):
        self.plain_blocks.clear()
        return super().clear()

    def plain_text(self) -> str:
        return "\n".join(b for b in self.plain_blocks if b is not None).strip()


def read_system_clipboard() -> str:
    """Read the real clipboard (Windows: PowerShell Get-Clipboard). Empty string when unavailable."""
    if sys.platform != "win32":
        return ""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"],
            capture_output=True, timeout=15)
        return r.stdout.decode("utf-8", "replace").rstrip("\r\n")
    except Exception:  # noqa: BLE001
        return ""


def copy_to_system_clipboard(text: str) -> bool:
    """Put text on the real clipboard. Windows: PowerShell Set-Clipboard (UTF-8 safe). Elsewhere the caller also
    sends it through the terminal (OSC 52)."""
    if sys.platform != "win32":
        return False
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "[Console]::InputEncoding=[Text.Encoding]::UTF8; $t=[Console]::In.ReadToEnd(); Set-Clipboard -Value $t"],
            input=text.encode("utf-8"), timeout=15, check=True, capture_output=True)
        return True
    except Exception:  # noqa: BLE001
        return False


_PASTE_TOKEN = re.compile(r"\[Pasted text #(\d+): \d+ lines?\]")


class PasteInput(Input):
    """Prompt line that accepts a multi-line paste. A plain Input keeps only the first line of pasted text; here the
    whole text is stored and shown as a short token ([Pasted text #1: 12 lines]) that is expanded on Enter."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pastes: dict[int, str] = {}

    BINDINGS = [Binding("ctrl+v", "paste_clipboard", "Paste", show=False, priority=True)]

    def action_paste_clipboard(self) -> None:
        """Ctrl+V: read the system clipboard directly, so paste works even if the terminal does not forward it."""
        text = read_system_clipboard()
        if text:
            self.on_paste(events.Paste(text))

    def on_paste(self, event: events.Paste) -> None:
        text = event.text.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in text.strip("\n"):
            self.insert_text_at_cursor(text.strip("\n"))
            event.prevent_default()
            event.stop()
            return
        n = len(self.pastes) + 1
        self.pastes[n] = text.strip("\n")
        lines = self.pastes[n].count("\n") + 1
        self.insert_text_at_cursor(f"[Pasted text #{n}: {lines} lines]")
        event.prevent_default()
        event.stop()

    def expand(self, value: str) -> str:
        out = _PASTE_TOKEN.sub(lambda m: self.pastes.get(int(m.group(1)), m.group(0)), value)
        self.pastes.clear()
        return out


class SlashCommandSuggester(Suggester):
    """Inline ghost-text suggester for slash commands and dynamic IDs."""

    def __init__(self, agent: CoreAgent) -> None:
        super().__init__(use_cache=False, case_sensitive=False)
        self.agent = agent

    async def get_suggestion(self, value: str) -> str | None:
        if not value.startswith("/"):
            return None

        # Complete command name
        if " " not in value:
            low = value.lower()
            for cmd, _, _, _ in SLASH_COMMANDS:
                if cmd.startswith(low) and cmd != low:
                    return cmd
            return None

        # Complete dynamic arguments for /restore, /load, /resume, /max-steps
        parts = value.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/max-steps" and "auto".startswith(arg.lower()) and arg.lower() != "auto":
            return "/max-steps auto"

        if cmd == "/restore":
            for cp in self.agent.list_checkpoints():
                cid = cp["checkpoint_id"]
                if cid.startswith(arg) and cid != arg:
                    return f"/restore {cid}"

        if cmd in {"/load", "/resume"}:
            for sess in self.agent.list_sessions():
                sid = sess["session_id"]
                if sid.startswith(arg) and sid != arg:
                    return f"{cmd} {sid}"

        return None


@dataclass
class _StepTrackerItem:
    step: int
    status: str  # running | done | error
    detail: str
    started_at: float
    ended_at: float | None = None
    recorded_duration_s: float | None = None

    def elapsed_s(self) -> float:
        if self.recorded_duration_s is not None:
            return self.recorded_duration_s
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


class ApprovalModal(ModalScreen[bool]):
    """Modal dialog requesting human approval before running a guarded command."""

    CSS = """
    ApprovalModal {
        align: center middle;
        background: rgba(0, 0, 0, 0.72);
    }

    #approval-dialog {
        width: 78;
        max-width: 92%;
        height: auto;
        background: #161b22;
        border: heavy #22c55e;
        padding: 1 2;
    }

    #approval-title {
        color: #facc15;
        text-style: bold;
        padding-bottom: 1;
    }

    #approval-reason {
        color: #c9d1d9;
        padding-bottom: 1;
    }

    #approval-command {
        background: #0d1117;
        color: #4ade80;
        border: round #30363d;
        padding: 1;
        margin-bottom: 1;
    }

    #approval-buttons {
        height: auto;
        align: right middle;
        padding-top: 1;
    }

    #approval-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [
        Binding("y", "approve", "Approve"),
        Binding("n", "deny", "Deny"),
        Binding("escape", "deny", "Deny"),
    ]

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self.request = request

    def compose(self) -> ComposeResult:
        with Vertical(id="approval-dialog"):
            yield Static(
                f"⚠  HUMAN APPROVAL REQUIRED  [risk: {self.request.risk_level.upper()}]",
                id="approval-title",
            )
            yield Static(self.request.reason, id="approval-reason")
            yield Static(self.request.command, id="approval-command")
            with Horizontal(id="approval-buttons"):
                yield Button("Deny (N)", variant="error", id="btn-deny")
                yield Button("Approve (Y)", variant="success", id="btn-approve")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "btn-approve")


class AgentOpsTUI(App[None]):
    """Terminal UI for the Kiwi Coding Agent harness."""

    TITLE = "Kiwi"
    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }

    #banner-box {
        height: auto;
        background: #11161c;
        border: heavy #22c55e;
        padding: 0 1;
        margin: 0 1;
    }

    #banner-art {
        color: #4ade80;
        text-style: bold;
        content-align: center middle;
        width: 100%;
    }

    #banner-meta {
        color: #8b949e;
        content-align: center middle;
        width: 100%;
        padding-bottom: 0;
    }

    #chat-container {
        height: 1fr;
        margin: 0 1;
        border: round #2ea043;
        background: #0d1117;
    }

    .panel-title {
        background: #161b22;
        color: #4ade80;
        text-style: bold;
        padding: 0 1;
        height: 1;
    }

    #chat-log {
        height: 1fr;
        background: #0d1117;
        color: #e6edf3;
        padding: 1 2;
        scrollbar-color: #22c55e #161b22;
    }

    #step-status-body {
        height: auto;
        background: #11161c;
        color: #c9d1d9;
        border-top: solid #21262d;
        padding: 0 2;
    }

    #stats-bar {
        height: 1;
        background: #161b22;
        color: #86efac;
        border-top: solid #2ea043;
        padding: 0 2;
        margin: 0 1;
        text-style: bold;
    }

    #queue-panel {
        display: none;
        height: auto;
        max-height: 8;
        margin: 0 1;
        padding: 0 2;
        background: #11161c;
        border-left: thick #facc15;
        color: #c9d1d9;
    }

    #queue-panel.visible {
        display: block;
    }

    #slash-menu {
        display: none;
        height: auto;
        max-height: 9;
        margin: 0 1;
        padding: 0 2;
        background: #11161c;
        border: round #2ea043;
        color: #c9d1d9;
    }

    #slash-menu.visible {
        display: block;
    }

    #prompt-input {
        margin: 0 1 0 1;
        background: #161b22;
        color: #f0f6fc;
        border: tall #2ea043;
    }

    #prompt-input:focus {
        border: tall #4ade80;
    }

    Footer {
        background: #161b22;
        color: #8b949e;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+x", "stop_run", "Stop Run"),
        Binding("ctrl+k", "quick_checkpoint", "Checkpoint"),
        Binding("ctrl+l", "clear_view", "Clear Log"),
        Binding("ctrl+y", "copy_answer", "Copy answer"),
        Binding("pageup", "scroll_chat('up')", "Scroll up", show=False, priority=True),
        Binding("pagedown", "scroll_chat('down')", "Scroll down", show=False, priority=True),
    ]

    def __init__(self, agent: CoreAgent, *, resumed: bool = False) -> None:
        super().__init__()
        self.agent = agent
        self._resumed_on_start = resumed
        self._busy = False
        self._queue: list[str] = []
        self._queue_paused = False
        self._turn_failed = False
        self._stop_requested = False
        self._last_answer = ""
        self._spinner_idx = 0
        self._step_items: list[_StepTrackerItem] = []
        self._ac_matches: list[tuple[str, str, str, bool]] = []
        self._ac_index: int = 0
        self._audit_server: object | None = None
        self._audit_url: str = ""
        self.agent.set_approval_callback(self._request_human_approval_from_thread)

    def compose(self) -> ComposeResult:
        with Vertical(id="banner-box"):
            yield Static(self.agent.profile.banner.strip("\n"), id="banner-art")
            yield Static(self._format_meta_line(), id="banner-meta")

        with Vertical(id="chat-container"):
            yield Static(" CONVERSATION • STEPS & TOOL CALLS ", classes="panel-title")
            yield CopyLog(id="chat-log", highlight=True, markup=True, wrap=True)
            yield Static("", id="step-status-body")

        yield Static(self._format_stats_line(), id="stats-bar")
        yield Static("", id="queue-panel")
        yield Static("", id="slash-menu")
        yield PasteInput(
            placeholder=self.agent.profile.placeholder,
            suggester=SlashCommandSuggester(self.agent),
            id="prompt-input",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(1.0, self._refresh_stats)
        self.set_interval(0.12, self._tick_spinner)
        chat = self.query_one("#chat-log", RichLog)
        steps_mode = "dynamic" if self.agent.config.max_steps <= 0 else f"max {self.agent.config.max_steps}"
        chat.write(
            Panel(
                f"[bold #4ade80]Welcome to Kiwi![/]\n\n"
                f"Workspace: [#c9d1d9]{escape(str(self.agent.workspace_root))}[/]\n"
                f"Model: [#86efac]{escape(self.agent.config.model)}[/]  |  "
                f"Steps: [#86efac]{steps_mode}[/]  |  "
                f"Sandbox: [#86efac]{'Docker (' + self.agent.config.docker_image + ')' if self.agent.config.docker_sandbox else 'Workspace'}[/]  |  "
                f"Session: [#8b949e]{self.agent.session_id}[/]\n\n"
                f"Type a message below, [bold #4ade80]/plan[/] for read-only planning, [bold #4ade80]/audit[/] for the Audit Web UI, or [bold #4ade80]/help[/].",
                border_style="#2ea043",
                padding=(1, 2),
            )
        )
        chat.write("")

        if self._resumed_on_start and len(self.agent.messages) > 1:
            self._replay_session_history()

        self._render_step_sidebar()
        self.query_one("#prompt-input", Input).focus()

    def _format_meta_line(self) -> str:
        steps_mode = "dynamic" if self.agent.config.max_steps <= 0 else str(self.agent.config.max_steps)
        mode_tag = "PLAN (read-only)" if self.agent.plan_mode else self.agent.profile.name.upper()
        sandbox_tag = f"Docker:{self.agent.config.docker_image}" if self.agent.config.docker_sandbox else "Local"
        return (
            f"{self.agent.profile.display_name}  •  Mode: {mode_tag}  •  Sandbox: {sandbox_tag}  •  "
            f"Model: {self.agent.config.model}  •  Steps: {steps_mode}  •  "
            f"Session: {self.agent.session_id} ({self.agent.session_status})"
        )

    def _format_stats_line(self) -> str:
        state = "RUNNING (Ctrl+X to stop)" if self._busy else "IDLE"
        mode_prefix = "[PLAN] " if self.agent.plan_mode else ""
        ctx = self.agent.context_manager.estimate(self.agent.messages)
        return f"{mode_prefix}[{state}]  {self.agent.usage.format_compact()}  |  Ctx: ~{ctx:,} tok"

    def _refresh_stats(self) -> None:
        if not self.is_mounted or isinstance(self.screen, ModalScreen):
            return
        try:
            self.query_one("#stats-bar", Static).update(self._format_stats_line())
            self.query_one("#banner-meta", Static).update(self._format_meta_line())
        except Exception:  # noqa: BLE001
            return

    def _tick_spinner(self) -> None:
        if self._busy:
            self._spinner_idx = (self._spinner_idx + 1) % len(SPINNER_FRAMES)
            self._render_step_sidebar()

    def _render_step_sidebar(self) -> None:
        if not self.is_mounted or isinstance(self.screen, ModalScreen):
            return
        try:
            widget = self.query_one("#step-status-body", Static)
        except Exception:  # noqa: BLE001
            return
        spinner = SPINNER_FRAMES[self._spinner_idx]

        if not self._step_items:
            if self._busy:
                widget.update(f"[bold #4ade80]{spinner} Working...[/]")
            else:
                widget.update(f"[#8b949e]● Idle  •  Status: {self.agent.session_status}[/]")
            return

        # Compact inline step trail inside the main conversation window
        chips: list[str] = []
        for item in self._step_items[-6:]:
            elapsed = f"{item.elapsed_s():.1f}s"
            detail = item.detail[:16] + "…" if len(item.detail) > 17 else item.detail
            if item.status == "running":
                chips.append(
                    f"[bold #4ade80]{spinner} Step {item.step}[/] "
                    f"[#86efac]{escape(detail)}[/] [#8b949e]({elapsed})[/]"
                )
            elif item.status == "error":
                chips.append(f"[bold #f87171]✗ Step {item.step}[/] [#8b949e]({elapsed})[/]")
            else:
                chips.append(f"[bold #22c55e]✓[/] [#c9d1d9]Step {item.step}[/] [#8b949e]({elapsed})[/]")

        prefix = f"[bold #4ade80]{spinner}[/] " if self._busy else "[#8b949e]●[/] "
        widget.update(prefix + "  •  ".join(chips))

    def _replay_session_history(self) -> None:
        """Render loaded session messages into the conversation log with clean spacing."""
        chat = self.query_one("#chat-log", RichLog)
        chat.write(
            f"[bold #4ade80]● Resumed session {escape(self.agent.session_id)}[/] "
            f"[#8b949e](status: {escape(self.agent.session_status)}, steps: {self.agent.step_count})[/]"
        )
        chat.write("")

        for msg in self.agent.messages:
            role = msg.get("role")
            content = str(msg.get("content") or "").strip()
            if role == "system":
                continue
            if role == "user":
                chat.write(
                    Panel(
                        Text(content, style="#f0f6fc"),
                        title="[bold #4ade80]YOU[/]",
                        border_style="#30363d",
                        padding=(1, 2),
                    )
                )
                chat.write("")
            elif role == "assistant":
                tcs = msg.get("tool_calls") or []
                if tcs:
                    if content:
                        chat.write(f"[bold #4ade80]AgentOps:[/] [#e6edf3]{escape(content)}[/]")
                        chat.write("")
                    for tc in tcs:
                        fn = tc.get("function", {})
                        chat.write(
                            f"  [bold #22c55e]▶ {escape(str(fn.get('name', '?')))}[/]"
                            f"[#8b949e]({escape(str(fn.get('arguments', '{}'))[:100])})[/]"
                        )
                    chat.write("")
                elif content:
                    chat.write(
                        Panel(
                            Markdown(content),
                            title="[bold #4ade80]AGENTOPS COURSE AGENT[/]",
                            border_style="#2ea043",
                            padding=(1, 2),
                        )
                    )
                    chat.write("")
            elif role == "tool":
                first_line = (content.splitlines()[0] if content else "").strip()[:100]
                name = str(msg.get("name", "tool"))
                chat.write(f"    [#8b949e]↳ {escape(name)}: {escape(first_line)}[/]")
                chat.write("")

        if self.agent.session_status in {"interrupted", "error", "active"}:
            chat.write(
                "[bold #facc15]● This session was interrupted mid-turn. "
                "Type /continue to resume from where it left off.[/]"
            )
            chat.write("")

    # ------------------------------------------------------------------
    # Human-in-the-loop approval bridge (worker thread -> UI modal)
    # ------------------------------------------------------------------

    def _request_human_approval_from_thread(self, request: ApprovalRequest) -> bool:
        done = threading.Event()
        result_box = {"approved": False}

        def _open_modal() -> None:
            chat = self.query_one("#chat-log", RichLog)
            chat.write(
                f"  [bold #facc15]⚠ Approval requested:[/] [#c9d1d9]{escape(request.command)}[/]"
            )

            def _on_dismiss(approved: bool | None) -> None:
                is_ok = bool(approved)
                result_box["approved"] = is_ok
                status_text = "[bold #4ade80]✓ Approved by user[/]" if is_ok else "[bold #f87171]✗ Denied by user[/]"
                chat.write(f"    {status_text}")
                chat.write("")
                done.set()

            modal = ApprovalModal(request)
            result_box["modal"] = modal
            self.push_screen(modal, _on_dismiss)

        self.call_from_thread(_open_modal)
        # Nobody at the keyboard must not freeze the run for hours: after KIWI_APPROVAL_TIMEOUT seconds (default 300)
        # the request is denied, the agent is told, and it can pick another way.
        try:
            wait_s = float(os.environ.get("KIWI_APPROVAL_TIMEOUT", "300"))
        except ValueError:
            wait_s = 300.0
        if not done.wait(timeout=wait_s if wait_s > 0 else None):
            def _expire() -> None:
                modal = result_box.get("modal")
                if modal is not None:
                    try:
                        modal.dismiss(False)
                    except Exception:  # noqa: BLE001
                        done.set()
                self._write_notice(f"No answer to the approval request within {int(wait_s)} s: denied.", "#facc15")

            self.call_from_thread(_expire)
            done.wait(timeout=5)
            return False
        return result_box["approved"]

    def action_stop_run(self) -> None:
        if self._busy:
            self._stop_requested = True
            self.agent.request_stop()
            self._write_notice("Stop requested — saving recovery checkpoint and pausing...", "#facc15")
        else:
            self._write_notice("No active run to stop.", "#8b949e")

    def action_quick_checkpoint(self) -> None:
        cp_id = self.agent.save_checkpoint(label="hotkey-checkpoint")
        self._write_notice(f"Checkpoint saved: {cp_id}")

    def _copy_text(self, text: str, what: str) -> None:
        if not text.strip():
            self._write_notice("Nothing to copy yet.", "#facc15")
            return
        ok = copy_to_system_clipboard(text)
        try:
            self.copy_to_clipboard(text)          # also through the terminal (OSC 52), helps over SSH
        except Exception:  # noqa: BLE001
            pass
        self._write_notice(f"Copied {what} ({len(text):,} characters) to the clipboard." if ok or sys.platform != "win32"
                           else f"Sent {what} to the terminal clipboard only (Windows clipboard unavailable).")

    def action_copy_answer(self) -> None:
        self._copy_text(self._last_answer, "the last answer")

    def action_scroll_chat(self, direction: str) -> None:
        """PageUp / PageDown scroll the chat from the prompt line (works without the mouse)."""
        log = self.query_one("#chat-log", CopyLog)
        if direction == "up":
            log.scroll_page_up(animate=False)
        else:
            log.scroll_page_down(animate=False)

    def action_clear_view(self) -> None:
        self.query_one("#chat-log", RichLog).clear()

    def _write_notice(self, message: str, color: str = "#4ade80") -> None:
        chat = self.query_one("#chat-log", RichLog)
        chat.write(f"[bold {color}]●[/] [{color}]{escape(message)}[/]")
        chat.write("")

    # ------------------------------------------------------------------
    # Slash command autocomplete menu
    # ------------------------------------------------------------------

    def _update_slash_menu(self, value: str) -> None:
        menu = self.query_one("#slash-menu", Static)
        if not value.startswith("/") or " " in value:
            self._ac_matches = []
            self._ac_index = 0
            menu.remove_class("visible")
            return

        prefix = value.lower()
        matches = [item for item in SLASH_COMMANDS if item[0].startswith(prefix)]
        if not matches or (len(matches) == 1 and matches[0][0] == prefix):
            self._ac_matches = []
            self._ac_index = 0
            menu.remove_class("visible")
            return

        self._ac_matches = matches
        if self._ac_index >= len(matches):
            self._ac_index = 0

        lines: list[str] = []
        for idx, (_cmd, usage, desc, _takes_arg) in enumerate(matches[:7]):
            if idx == self._ac_index:
                lines.append(f"[bold #0d1117 on #4ade80] ▸ {escape(usage):<22} {escape(desc)} [/]")
            else:
                lines.append(f"   [bold #4ade80]{escape(usage):<22}[/] [#8b949e]{escape(desc)}[/]")
        if len(matches) > 7:
            lines.append(f"   [#8b949e]… +{len(matches) - 7} more (Tab to complete, ↑/↓ to select)[/]")
        else:
            lines.append("   [#8b949e]Tab: autocomplete  •  ↑/↓: select  •  Esc: close[/]")

        menu.update("\n".join(lines))
        menu.add_class("visible")

    def _hide_slash_menu(self) -> None:
        self._ac_matches = []
        self._ac_index = 0
        self.query_one("#slash-menu", Static).remove_class("visible")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "prompt-input":
            self._update_slash_menu(event.value)

    def on_key(self, event: events.Key) -> None:
        if not self._ac_matches:
            return
        prompt_input = self.query_one("#prompt-input", Input)
        if self.focused is not prompt_input:
            return

        if event.key == "down":
            self._ac_index = (self._ac_index + 1) % len(self._ac_matches)
            self._update_slash_menu(prompt_input.value)
            event.prevent_default()
            event.stop()
        elif event.key == "up":
            self._ac_index = (self._ac_index - 1) % len(self._ac_matches)
            self._update_slash_menu(prompt_input.value)
            event.prevent_default()
            event.stop()
        elif event.key == "tab":
            cmd, _usage, _desc, takes_arg = self._ac_matches[self._ac_index]
            completed = f"{cmd} " if takes_arg else cmd
            prompt_input.value = completed
            prompt_input.cursor_position = len(completed)
            self._hide_slash_menu()
            event.prevent_default()
            event.stop()
        elif event.key == "escape":
            self._hide_slash_menu()
            event.prevent_default()
            event.stop()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        self._hide_slash_menu()
        prompt = event.value.strip()
        if isinstance(event.input, PasteInput):
            prompt = event.input.expand(prompt).strip()
        event.input.value = ""
        if not prompt:
            return

        if prompt.lower() == "/stop":
            self.action_stop_run()
            return

        if prompt.lower().startswith("/queue"):
            self._handle_queue_command(prompt)
            return

        if self._busy:
            if prompt.startswith("/"):
                self._write_notice("A run is active. Commands wait for it: press Ctrl+X or type /stop to interrupt.",
                                   "#facc15")
                return
            # A normal message while the agent works is kept, shown under the chat, and sent when the run ends.
            self._queue.append(prompt)
            self._render_queue()
            return

        if prompt.startswith("/"):
            self._handle_slash_command(prompt)
            self._refresh_stats()
            return

        self._start_user_turn(prompt)

    def _start_user_turn(self, prompt: str) -> None:
        chat = self.query_one("#chat-log", RichLog)
        chat.write(
            Panel(
                Text(prompt, style="#f0f6fc"),
                title="[bold #4ade80]YOU[/]",
                border_style="#30363d",
                padding=(1, 2),
            )
        )
        chat.write("")
        self._step_items.clear()
        self._busy = True
        self._turn_failed = False
        self._stop_requested = False
        self._refresh_stats()
        self._render_step_sidebar()
        self._render_queue()
        self._run_agent_turn(prompt)

    # ------------------------------------------------------------------
    # Message queue (messages typed while the agent is working)
    # ------------------------------------------------------------------

    def _render_queue(self) -> None:
        panel = self.query_one("#queue-panel", Static)
        if not self._queue:
            panel.remove_class("visible")
            panel.update("")
            return
        paused = bool(self._queue_paused)
        head = (f"[bold #facc15]⏸ {len(self._queue)} queued — paused[/] [#8b949e](/queue run to send · /queue clear)[/]"
                if paused else
                f"[bold #facc15]⏳ {len(self._queue)} queued[/] [#8b949e](sent one after the other when the run "
                "ends · Ctrl+X stops · /queue clear)[/]")
        lines = [head]
        for i, text in enumerate(self._queue[:4], 1):
            one = " ".join(text.split())
            one = one if len(one) <= 110 else one[:107] + "..."
            lines.append(f"  [#8b949e]{i}.[/] [#c9d1d9]{escape(one)}[/]")
        if len(self._queue) > 4:
            lines.append(f"  [#8b949e]... +{len(self._queue) - 4} more[/]")
        panel.update("\n".join(lines))
        panel.add_class("visible")

    def _handle_queue_command(self, raw: str) -> None:
        arg = raw[len("/queue"):].strip().lower()
        if arg == "clear":
            n = len(self._queue)
            self._queue.clear()
            self._queue_paused = False
            self._render_queue()
            self._write_notice(f"Cleared {n} queued message(s).")
        elif arg == "run":
            self._queue_paused = False
            self._render_queue()
            if not self._busy:
                self._send_next_queued()
        else:
            self._write_notice(f"{len(self._queue)} message(s) queued." + (" Paused." if self._queue_paused else "")
                               + " Use /queue clear or /queue run.")

    def _send_next_queued(self) -> None:
        if self._busy or not self._queue:
            return
        prompt = self._queue.pop(0)
        self._start_user_turn(prompt)

    def _after_turn_queue(self) -> None:
        """Called when a run ends: send the next queued message, unless the run was stopped or failed."""
        if not self._queue:
            return
        if self._stop_requested or self._turn_failed:
            self._queue_paused = True
            self._render_queue()
            self._write_notice(
                f"{len(self._queue)} message(s) kept in the queue. Type /queue run to send them, /queue clear to drop them.",
                "#facc15")
            return
        self._queue_paused = False
        self._send_next_queued()

    @work(thread=True)
    def _run_agent_turn(self, prompt: str) -> None:
        try:
            self.agent.run_turn(prompt, on_event=self._on_agent_event_thread)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._handle_event, AgentError(str(exc)))
        finally:
            self.call_from_thread(self._finish_turn)

    @work(thread=True)
    def _run_resume_turn(self) -> None:
        try:
            self.agent.resume_turn(on_event=self._on_agent_event_thread)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._handle_event, AgentError(str(exc)))
        finally:
            self.call_from_thread(self._finish_turn)

    @work(thread=True)
    def _run_direct_subagent(self, role: str, prompt: str) -> None:
        try:
            result = self.agent.call_subagent(
                role=role,
                prompt=prompt,
                read_only=self.agent.plan_mode,
                on_event=self._on_agent_event_thread,
            )
            self.call_from_thread(self._render_subagent_panel, role, result.output, result.ok)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._handle_event, AgentError(str(exc)))
        finally:
            self.call_from_thread(self._finish_turn)

    def _render_subagent_panel(self, role: str, output: str, ok: bool) -> None:
        chat = self.query_one("#chat-log", RichLog)
        border = "#2ea043" if ok else "#ef4444"
        chat.write(
            Panel(
                Markdown(output),
                title=f"[bold #4ade80]SUBAGENT • {escape(role.upper())}[/]",
                border_style=border,
                padding=(1, 2),
            )
        )
        chat.write("")

    def _on_agent_event_thread(self, event: AgentEvent) -> None:
        self.call_from_thread(self._handle_event, event)

    def _finish_turn(self) -> None:
        now = time.monotonic()
        for item in self._step_items:
            if item.status == "running":
                item.status = "done"
                item.ended_at = now
        self._busy = False
        self._refresh_stats()
        self._render_step_sidebar()
        self._after_turn_queue()

    def _handle_event(self, event: AgentEvent) -> None:
        chat = self.query_one("#chat-log", RichLog)
        now = time.monotonic()
        if isinstance(event, AgentError):
            self._turn_failed = True

        if isinstance(event, StepStarted):
            # Mark previous step done
            for item in self._step_items:
                if item.status == "running":
                    item.status = "done"
                    item.ended_at = now
            self._step_items.append(
                _StepTrackerItem(
                    step=event.step,
                    status="running",
                    detail="Thinking...",
                    started_at=now,
                )
            )
            self._render_step_sidebar()

            step_label = (
                f"Step {event.step}/{event.max_steps}"
                if event.max_steps > 0
                else f"Step {event.step}"
            )
            chat.write(
                f"[#30363d]──[/] [bold #4ade80]{step_label}[/] "
                f"[#8b949e]• ctx ~{event.context_tokens:,} tok[/] [#30363d]──[/]"
            )
            chat.write("")

        elif isinstance(event, ToolCallStarted):
            if self._step_items:
                self._step_items[-1].detail = event.tool_name
                self._render_step_sidebar()
            args_preview = json.dumps(event.arguments, ensure_ascii=False)
            if len(args_preview) > 140:
                args_preview = args_preview[:140] + "..."
            chat.write(
                f"  [bold #22c55e]▶ {escape(event.tool_name)}[/]"
                f"[#8b949e]({escape(args_preview)})[/]"
            )

        elif isinstance(event, ToolCallFinished):
            icon = "[bold #4ade80]✓[/]" if event.ok else "[bold #f87171]✗[/]"
            first_line = (event.output.splitlines()[0] if event.output else "").strip()
            if len(first_line) > 120:
                first_line = first_line[:120] + "..."
            chat.write(
                f"    {icon} [#c9d1d9]{escape(event.tool_name)}[/] "
                f"[#8b949e]({event.duration_ms:.0f} ms)[/] "
                f"[#86efac]{escape(first_line)}[/]"
            )
            chat.write("")

        elif isinstance(event, StepFinished):
            if self._step_items and self._step_items[-1].step == event.step:
                self._step_items[-1].status = "done"
                self._step_items[-1].ended_at = now
                self._step_items[-1].recorded_duration_s = event.duration_s
                self._render_step_sidebar()
            tool_part = (
                f" • {event.tool_count} tool(s) {event.tool_duration_s:.2f}s"
                if event.tool_count > 0
                else ""
            )
            chat.write(
                f"  [#8b949e]⏱ Step {event.step} completed in {event.duration_s:.2f}s "
                f"(LLM {event.llm_duration_s:.2f}s{tool_part})[/]"
            )
            chat.write("")

        elif isinstance(event, SubagentStarted):
            if self._step_items:
                self._step_items[-1].detail = f"Sub:{event.role}"
                self._render_step_sidebar()
            mode = "read-only" if event.read_only else "read-write"
            chat.write(
                f"  [bold #4ade80]⑂ Subagent [{escape(event.role)}][/] "
                f"[#8b949e]({mode}): {escape(event.prompt[:120])}[/]"
            )

        elif isinstance(event, SubagentFinished):
            icon = "[bold #4ade80]✓[/]" if event.ok else "[bold #f87171]✗[/]"
            chat.write(
                f"    {icon} [#c9d1d9]Subagent [{escape(event.role)}] finished[/] "
                f"[#8b949e]({event.duration_s:.2f}s)[/]"
            )
            chat.write("")

        elif isinstance(event, AssistantMessage):
            if event.is_final:
                self._last_answer = event.content
                if self._step_items:
                    self._step_items[-1].status = "done"
                    self._step_items[-1].detail = "Done"
                    self._step_items[-1].ended_at = now
                    self._render_step_sidebar()
                title = (
                    f"[bold #facc15]PLAN • AGENTOPS COURSE AGENT[/] [#8b949e](step {event.step})[/]"
                    if self.agent.plan_mode
                    else f"[bold #4ade80]AGENTOPS COURSE AGENT[/] [#8b949e](step {event.step})[/]"
                )
                chat.write(
                    Panel(
                        Markdown(event.content),
                        title=title,
                        border_style="#facc15" if self.agent.plan_mode else "#2ea043",
                        padding=(1, 2),
                    )
                )
                chat.write("")
            else:
                chat.write(
                    f"[bold #4ade80]AgentOps:[/] [#e6edf3]{escape(event.content.strip())}[/]"
                )
                chat.write("")

        elif isinstance(event, SystemNotice):
            color = "#facc15" if event.level == "warning" else "#4ade80"
            chat.write(f"  [{color}]ℹ {escape(event.message)}[/]")
            chat.write("")

        elif isinstance(event, AgentError):
            if self._step_items:
                self._step_items[-1].status = "error"
                self._step_items[-1].detail = "Error"
                self._step_items[-1].ended_at = now
                self._render_step_sidebar()
            chat.write(
                Panel(
                    Text(event.message, style="#fecaca"),
                    title="[bold #f87171]ERROR[/]",
                    border_style="#ef4444",
                    padding=(1, 2),
                )
            )
            chat.write("")

        elif isinstance(event, UsageUpdated):
            self._refresh_stats()

    def _handle_slash_command(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        chat = self.query_one("#chat-log", RichLog)

        if cmd in {"/quit", "/exit"}:
            self.exit()
            return

        if cmd == "/help":
            chat.write(Panel(escape(HELP_TEXT), title="[bold #4ade80]COMMANDS[/]", border_style="#2ea043", padding=(1, 2)))
            chat.write("")
            return

        if cmd == "/profile":
            if not arg:
                lines = [
                    f"- {p.name:<10} ({p.display_name}): {p.description}"
                    + ("  [ACTIVE]" if p.name == self.agent.profile.name else "")
                    for p in list_profiles()
                ]
                chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]AGENT PROFILES[/]", border_style="#2ea043", padding=(1, 2)))
                chat.write("")
                return
            try:
                prof = self.agent.switch_profile(arg)
                self.query_one("#banner-art", Static).update(prof.banner.strip("\n"))
                self.query_one("#prompt-input", Input).placeholder = prof.placeholder
                self._refresh_stats()
                self._write_notice(
                    f"Switched profile to '{prof.name}' ({prof.display_name}) — tools: {', '.join(self.agent.tools.list_tool_names())}."
                )
            except Exception as exc:  # noqa: BLE001
                self._write_notice(str(exc), "#f87171")
            return

        # Dispatch custom profile-defined slash commands
        if cmd in self.agent.profile.slash_commands:
            _usage, _desc, handler = self.agent.profile.slash_commands[cmd]
            output = handler(self.agent, arg)
            if output:
                self._write_notice(output)
            return

        if cmd == "/plan":
            low = arg.lower()
            if not arg:
                self.agent.set_plan_mode(not self.agent.plan_mode)
                state = "ON (read-only planning)" if self.agent.plan_mode else "OFF (build mode)"
                self._write_notice(f"Plan Mode is now {state}.", "#facc15" if self.agent.plan_mode else "#4ade80")
                return
            if low in {"on", "true", "enable"}:
                self.agent.set_plan_mode(True)
                self._write_notice("Plan Mode enabled (read-only). Ask for a plan or run /execute when ready.", "#facc15")
                return
            if low in {"off", "false", "disable"}:
                self.agent.set_plan_mode(False)
                self._write_notice("Plan Mode disabled — full build mode active.")
                return
            # /plan <task> enables plan mode and runs the planning prompt immediately
            self.agent.set_plan_mode(True)
            self._write_notice("Plan Mode enabled (read-only) — generating implementation plan...", "#facc15")
            chat.write(
                Panel(
                    Text(arg, style="#f0f6fc"),
                    title="[bold #facc15]PLAN REQUEST[/]",
                    border_style="#facc15",
                    padding=(1, 2),
                )
            )
            chat.write("")
            self._step_items.clear()
            self._busy = True
            self._refresh_stats()
            self._render_step_sidebar()
            self._run_agent_turn(arg)
            return

        if cmd == "/execute":
            self.agent.set_plan_mode(False)
            self._write_notice("Plan Mode disabled — executing approved plan...")
            self._step_items.clear()
            self._busy = True
            self._refresh_stats()
            self._render_step_sidebar()
            self._run_agent_turn("Proceed and execute the approved implementation plan step by step, verifying your changes.")
            return

        if cmd == "/subagent":
            if not arg:
                self._write_notice("Usage: /subagent [Role |] <prompt>", "#facc15")
                return
            if "|" in arg:
                role_part, prompt_part = arg.split("|", 1)
                role = role_part.strip() or "Subagent"
                sub_prompt = prompt_part.strip()
            else:
                role = "Specialist"
                sub_prompt = arg
            if not sub_prompt:
                self._write_notice("Usage: /subagent [Role |] <prompt>", "#facc15")
                return
            self._step_items.clear()
            self._step_items.append(
                _StepTrackerItem(step=1, status="running", detail=f"Sub:{role}", started_at=time.monotonic())
            )
            self._busy = True
            self._refresh_stats()
            self._render_step_sidebar()
            self._run_direct_subagent(role, sub_prompt)
            return

        if cmd == "/mcp":
            sub_parts = arg.split()
            action = sub_parts[0].lower() if sub_parts else "list"
            if action == "list":
                mcps = self.agent.extensions.list_mcps()
                if not mcps:
                    self._write_notice("No MCP servers installed. Use: /mcp add <name> <command> [args...]")
                    return
                lines = [f"- {m.name}: {m.command} {' '.join(m.args)}" for m in mcps]
                chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]MCP SERVERS[/]", border_style="#2ea043", padding=(1, 2)))
                chat.write("")
                return
            if action == "add" and len(sub_parts) >= 3:
                name, command, mcp_args = sub_parts[1], sub_parts[2], sub_parts[3:]
                self.agent.extensions.install_mcp(name, command, mcp_args)
                self.agent.refresh_system_prompt()
                self._write_notice(f"Installed MCP server '{name}' ({command} {' '.join(mcp_args)}).")
                return
            if action == "remove" and len(sub_parts) >= 2:
                ok = self.agent.extensions.remove_mcp(sub_parts[1])
                self.agent.refresh_system_prompt()
                self._write_notice(f"Removed MCP server '{sub_parts[1]}'." if ok else f"MCP server '{sub_parts[1]}' not found.")
                return
            self._write_notice("Usage: /mcp list | /mcp add <name> <command> [args...] | /mcp remove <name>", "#facc15")
            return

        if cmd == "/skill":
            sub_parts = arg.split(maxsplit=2)
            action = sub_parts[0].lower() if sub_parts else "list"
            if action == "list":
                skills = self.agent.extensions.list_skills()
                if not skills:
                    self._write_notice("No skills installed. Use: /skill install <name> <path-or-instructions>")
                    return
                lines = [f"- {s.name}: {s.description} ({s.path})" for s in skills]
                chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]INSTALLED SKILLS[/]", border_style="#2ea043", padding=(1, 2)))
                chat.write("")
                return
            if action == "install" and len(sub_parts) >= 3:
                info = self.agent.extensions.install_skill(sub_parts[1], sub_parts[2])
                self.agent.refresh_system_prompt()
                self._write_notice(f"Installed skill '{info.name}' -> {info.path}")
                return
            if action == "remove" and len(sub_parts) >= 2:
                ok = self.agent.extensions.remove_skill(sub_parts[1])
                self.agent.refresh_system_prompt()
                self._write_notice(f"Removed skill '{sub_parts[1]}'." if ok else f"Skill '{sub_parts[1]}' not found.")
                return
            self._write_notice("Usage: /skill list | /skill install <name> <path-or-text> | /skill remove <name>", "#facc15")
            return

        if cmd == "/audit":
            if self._audit_url:
                self._write_notice(f"Audit Log Web UI is already running at: {self._audit_url}")
                return
            port = int(arg) if arg.isdigit() else 8765
            try:
                srv, url = start_audit_server_background(self.agent.memory_store, port=port)
                self._audit_server = srv
                self._audit_url = url
                self._write_notice(f"Audit Log Web UI running at: {url}")
            except OSError as exc:
                self._write_notice(f"Could not start Audit Web UI on port {port}: {exc}", "#f87171")
            return

        if cmd == "/docker":
            low = arg.lower()
            if not arg:
                self.agent.set_docker_sandbox(not self.agent.config.docker_sandbox)
            elif low in {"on", "true", "enable"}:
                self.agent.set_docker_sandbox(True)
            elif low in {"off", "false", "disable"}:
                self.agent.set_docker_sandbox(False)
            else:
                self.agent.set_docker_sandbox(True, image=arg)
            state = f"ON ({self.agent.config.docker_image})" if self.agent.config.docker_sandbox else "OFF (local workspace)"
            self._write_notice(f"Alpine Docker sandbox is now {state}.")
            return

        if cmd == "/continue":
            if len(self.agent.messages) <= 1:
                self._write_notice("No active conversation to continue.", "#facc15")
                return
            self._step_items.clear()
            self._busy = True
            self._refresh_stats()
            self._render_step_sidebar()
            self._run_resume_turn()
            return

        if cmd == "/resume":
            try:
                if arg:
                    data = self.agent.load_session(arg)
                else:
                    data = self.agent.resume_latest_session()
                    if data is None:
                        self._write_notice("No previous sessions found for this workspace.", "#facc15")
                        return
                chat.clear()
                self._step_items.clear()
                self._replay_session_history()
                self._render_step_sidebar()
            except KeyError as exc:
                self._write_notice(str(exc), "#f87171")
            return

        if cmd == "/max-steps":
            if not arg:
                mode = "auto (unlimited dynamic)" if self.agent.config.max_steps <= 0 else str(self.agent.config.max_steps)
                self._write_notice(f"Current max steps: {mode}")
                return
            if arg.lower() in {"auto", "0", "unlimited", "none"}:
                self.agent.config.max_steps = 0
                self._write_notice("Step limit set to dynamic (unlimited).")
                return
            try:
                val = int(arg)
                if val < 0:
                    raise ValueError
                self.agent.config.max_steps = val
                self._write_notice(f"Max steps per turn set to {val}.")
            except ValueError:
                self._write_notice("Usage: /max-steps <positive-integer|auto>", "#facc15")
            return

        if cmd == "/checkpoint":
            cp_id = self.agent.save_checkpoint(label=arg)
            self._write_notice(f"Saved checkpoint '{cp_id}' ({arg or 'manual'}).")
            return

        if cmd == "/checkpoints":
            cps = self.agent.list_checkpoints()
            if not cps:
                self._write_notice("No checkpoints saved yet.")
                return
            lines = [
                f"{c['checkpoint_id']}  |  step {c['step']}  |  {c['label']}  |  {c['created_at']}"
                for c in cps
            ]
            chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]CHECKPOINTS[/]", border_style="#2ea043", padding=(1, 2)))
            chat.write("")
            return

        if cmd == "/restore":
            if not arg:
                self._write_notice("Usage: /restore <checkpoint_id>", "#facc15")
                return
            try:
                meta = self.agent.restore_checkpoint(arg)
                self._write_notice(
                    f"Restored checkpoint '{meta['checkpoint_id']}' "
                    f"(files restored: {meta['files_restored']}, removed: {meta['files_removed']})."
                )
            except KeyError as exc:
                self._write_notice(str(exc), "#f87171")
            return

        if cmd == "/sessions":
            sessions = self.agent.list_sessions()
            if not sessions:
                self._write_notice("No saved sessions yet.")
                return
            lines = [
                f"{s['session_id']}  |  {s.get('status', 'completed'):<11}  |  steps:{s.get('step_count', 0):<3}  |  {s['model']}  |  {s['title'] or '(untitled)'}  |  {s['updated_at']}"
                for s in sessions
            ]
            chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]SESSIONS[/]", border_style="#2ea043", padding=(1, 2)))
            chat.write("")
            return

        if cmd == "/load":
            if not arg:
                self._write_notice("Usage: /load <session_id>", "#facc15")
                return
            try:
                self.agent.load_session(arg)
                chat.clear()
                self._step_items.clear()
                self._replay_session_history()
                self._render_step_sidebar()
            except KeyError as exc:
                self._write_notice(str(exc), "#f87171")
            return

        if cmd == "/memory":
            items = self.agent.memory_store.search_memories(query=arg, limit=20)
            if not items:
                self._write_notice("No persistent memories found.")
                return
            lines = [f"- [{m['key']}] ({m['tags'] or 'general'}): {m['content']}" for m in items]
            chat.write(Panel(escape("\n".join(lines)), title="[bold #4ade80]PERSISTENT MEMORY[/]", border_style="#2ea043", padding=(1, 2)))
            chat.write("")
            return

        if cmd == "/copy":
            if arg.strip().lower() == "all":
                self._copy_text(self.query_one("#chat-log", CopyLog).plain_text(), "the whole chat")
            else:
                self._copy_text(self._last_answer, "the last answer")
            return

        if cmd == "/compact":
            note = self.agent.compact_context()
            self._write_notice(note)
            return

        if cmd == "/model":
            if not arg:
                self._write_notice(f"Current model: {self.agent.config.model}")
                return
            self.agent.set_model(arg)
            self._write_notice(f"Switched model to '{arg}'.")
            return

        if cmd == "/clear":
            new_id = self.agent.reset_session()
            self._step_items.clear()
            self.query_one("#chat-log", RichLog).clear()
            self._render_step_sidebar()
            self._write_notice(f"Started new session '{new_id}'.")
            return

        self._write_notice(f"Unknown command: '{cmd}'. Type /help for available commands.", "#facc15")


KiwiTUI = AgentOpsTUI
