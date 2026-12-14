"""Sandboxed toolset for the AgentOps Course Coding Agent."""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import py_compile
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import litellm

from .browser_use import BrowserComputerController
from .docker_sandbox import DockerSandbox
from .extensions import ExtensionManager
from .guardrails import ApprovalRequest, CommandGuardrails
from .sandbox import SandboxViolationError, WorkspaceSandbox


def kill_process_tree(proc: "subprocess.Popen") -> None:
    """Kill a command AND everything it started (dev servers, watchers). subprocess's own kill() only ends the
    shell, and a surviving child keeps the output pipes open so the caller waits forever."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass


def run_bounded(command: str, *, cwd: str, env: dict | None, timeout: float,
                cancel_check: Callable[[], bool] | None = None) -> tuple[int | None, str, str, str]:
    """Run a shell command with a hard wall-clock limit. Returns (returncode, stdout, stderr, status) where status is
    "done", "timeout" or "cancelled". No stdin (an interactive prompt cannot hang it), own process group, whole tree
    killed on timeout or cancel, partial output kept."""
    import tempfile
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    # output goes to temp files, not pipes: a child that outlives the shell cannot block us on a pipe
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        proc = subprocess.Popen(command, shell=True, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=fo, stderr=fe, **kw)
        deadline = time.monotonic() + timeout
        status = "done"
        while proc.poll() is None:
            if cancel_check is not None and cancel_check():
                status = "cancelled"
                break
            if time.monotonic() >= deadline:
                status = "timeout"
                break
            time.sleep(0.2)
        if status != "done":
            kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        fo.seek(0); fe.seek(0)
        out = fo.read().decode("utf-8", "replace")
        err = fe.read().decode("utf-8", "replace")
        return proc.returncode, out, err, status


@dataclass
class ToolResult:
    """Standardized result returned by every agent tool."""

    ok: bool
    output: str
    duration_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_message_content(self) -> str:
        prefix = "" if self.ok else "[ERROR] "
        return f"{prefix}{self.output}"


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
        return b"\x00" in chunk
    except OSError:
        return True


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return (
        f"{text[:half]}\n\n... [{omitted} characters omitted] ...\n\n{text[-half:]}"
    )


READ_ONLY_TOOLS = frozenset(
    {
        "read_file",
        "list_files",
        "search_code",
        "recall_memory",
        "delegate_subagent",
        "load_skill",
        "web_search",
    }
)


class ToolRegistry:
    """Executes coding agent tools within a sandboxed workspace."""

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        guardrails: CommandGuardrails,
        *,
        memory_store: Any | None = None,
        extensions: ExtensionManager | None = None,
        docker_sandbox: DockerSandbox | None = None,
        search_model: str = "gemini/gemini-2.5-flash",
        search_completion_fn: Callable[..., Any] | None = None,
        approval_callback: Callable[[ApprovalRequest], bool] | None = None,
        subagent_runner: Callable[[str, str, bool, int], ToolResult] | None = None,
        command_timeout: int = 30,
        max_file_read_bytes: int = 100_000,
        max_command_output_chars: int = 12_000,
    ) -> None:
        self.sandbox = sandbox
        self.guardrails = guardrails
        self.memory_store = memory_store
        self.extensions = extensions
        self.docker_sandbox = docker_sandbox
        self.search_model = search_model
        self._search_completion_fn = search_completion_fn or litellm.completion
        self.browser_controller = BrowserComputerController(sandbox)
        self.approval_callback = approval_callback
        self.subagent_runner = subagent_runner
        self.command_timeout = command_timeout
        self.max_file_read_bytes = max_file_read_bytes
        self.max_command_output_chars = max_command_output_chars

        self._handlers: dict[str, Callable[..., ToolResult]] = {
            "read_file": self.read_file,
            "list_files": self.list_files,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "search_code": self.search_code,
            "run_command": self.run_command,
            "verify_code": self.verify_code,
            "remember": self.remember,
            "recall_memory": self.recall_memory,
            "delegate_subagent": self.delegate_subagent,
            "load_skill": self.load_skill,
            "mcp_call": self.mcp_call,
            "web_search": self.web_search,
            "browser_use": self.browser_use,
            "computer_use": self.computer_use,
        }

    def get_openai_schemas(self, *, read_only: bool = False) -> list[dict[str, Any]]:
        """Return LiteLLM / OpenAI-compatible function tool schemas."""
        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a text file from the workspace with line numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path inside the workspace."},
                            "start_line": {"type": "integer", "description": "1-based start line (optional)."},
                            "end_line": {"type": "integer", "description": "1-based inclusive end line (optional)."},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and directories in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Subdirectory path (default '.')."},
                            "glob_pattern": {"type": "string", "description": "Optional filename glob filter (default '*')."},
                            "recursive": {"type": "boolean", "description": "Recurse into subdirectories (default true)."},
                            "max_results": {"type": "integer", "description": "Maximum entries to return (default 200)."},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file in the workspace. Parent directories are created automatically.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path inside the workspace."},
                            "content": {"type": "string", "description": "Full content to write."},
                            "overwrite": {"type": "boolean", "description": "Allow overwriting an existing file (default true)."},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Edit an existing file by replacing an exact target snippet with replacement text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path inside the workspace."},
                            "target": {"type": "string", "description": "Exact existing text to replace."},
                            "replacement": {"type": "string", "description": "Replacement text."},
                            "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false; requires unique match when false)."},
                        },
                        "required": ["path", "target", "replacement"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search for a text or regex pattern across files in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Text or regex pattern to search for."},
                            "path": {"type": "string", "description": "Subdirectory or file to search (default '.')."},
                            "is_regex": {"type": "boolean", "description": "Treat query as a regular expression (default false)."},
                            "case_sensitive": {"type": "boolean", "description": "Case-sensitive search (default false)."},
                            "file_glob": {"type": "string", "description": "Filename filter glob (default '*')."},
                            "max_results": {"type": "integer", "description": "Maximum matching lines (default 100)."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command inside the sandboxed workspace subject to safety guardrails.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to execute."},
                            "timeout": {"type": "integer", "description": "Timeout in seconds (optional)."},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "verify_code",
                    "description": "Verify written code via syntax checking, test execution, or a custom verification command.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Optional relative file or directory path to verify."},
                            "command": {"type": "string", "description": "Optional explicit verification command (e.g. 'pytest' or 'python main.py')."},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "remember",
                    "description": "Save an important fact, preference, or architectural note to persistent cross-session memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string", "description": "Short unique identifier for this memory."},
                            "content": {"type": "string", "description": "Fact or note to remember across sessions."},
                            "tags": {"type": "string", "description": "Optional comma-separated tags."},
                        },
                        "required": ["key", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_memory",
                    "description": "Search or list persistent cross-session memories.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Optional search keyword (empty returns recent memories)."},
                            "limit": {"type": "integer", "description": "Maximum memories to return (default 10)."},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delegate_subagent",
                    "description": "Spawn a focused subagent with its own isolated context to handle a delegated prompt (e.g., code review, research, test writing, refactoring).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "description": "Short role title for the subagent (e.g. 'Code Reviewer', 'Researcher', 'Test Writer')."},
                            "prompt": {"type": "string", "description": "Clear task prompt for the subagent and what it should return."},
                            "read_only": {"type": "boolean", "description": "Restrict subagent to read-only inspection tools (default true)."},
                            "max_steps": {"type": "integer", "description": "Maximum steps for the subagent (default 10)."},
                        },
                        "required": ["role", "prompt"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "load_skill",
                    "description": "Load the full instructions of an installed Skill (SKILL.md).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Name of the installed skill."},
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mcp_call",
                    "description": "Interact with an installed MCP stdio server: list its tools or call a specific tool.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": {"type": "string", "description": "Installed MCP server name."},
                            "action": {"type": "string", "description": "'list_tools' or 'call_tool'."},
                            "tool_name": {"type": "string", "description": "Tool name (required for 'call_tool')."},
                            "arguments": {"type": "object", "description": "JSON arguments object for the MCP tool."},
                        },
                        "required": ["server", "action"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the internet using the Gemini Models API (Google Search grounding) through LiteLLM.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Internet search query."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "browser_use",
                    "description": "Control a headless browser (open URL, extract text, click selector, type text, take screenshot).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "description": "open | extract | click | type | screenshot"},
                            "url": {"type": "string", "description": "Target http(s) URL."},
                            "selector": {"type": "string", "description": "CSS selector for extract/click/type."},
                            "text": {"type": "string", "description": "Text to type."},
                            "path": {"type": "string", "description": "Workspace relative PNG path for screenshot."},
                        },
                        "required": ["action"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "computer_use",
                    "description": "Capture desktop screenshots or perform human-approved computer-use actions (click, type, key).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "description": "screenshot | click | type | key"},
                            "x": {"type": "integer", "description": "Screen X coordinate for click."},
                            "y": {"type": "integer", "description": "Screen Y coordinate for click."},
                            "text": {"type": "string", "description": "Text or key to send."},
                            "path": {"type": "string", "description": "Workspace relative PNG path for screenshot."},
                        },
                        "required": ["action"],
                    },
                },
            },
        ]
        if read_only:
            return [s for s in schemas if s["function"]["name"] in READ_ONLY_TOOLS]
        return schemas

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        read_only: bool = False,
    ) -> ToolResult:
        """Dispatch a tool call by name with timing and error handling."""
        start = time.perf_counter()
        if read_only and name not in READ_ONLY_TOOLS:
            return ToolResult(
                ok=False,
                output=(
                    f"Tool '{name}' is disabled in Plan / Read-Only Mode. "
                    "Use /plan off or /execute to allow file edits and command execution."
                ),
            )
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(ok=False, output=f"Unknown tool: '{name}'")

        try:
            result = handler(**arguments)
        except SandboxViolationError as exc:
            result = ToolResult(ok=False, output=f"Sandbox violation: {exc}")
        except TypeError as exc:
            result = ToolResult(ok=False, output=f"Invalid arguments for '{name}': {exc}")
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(ok=False, output=f"Tool '{name}' failed: {exc}")

        result.duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return result

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> ToolResult:
        resolved = self.sandbox.resolve_path(path, must_exist=True)
        if resolved.is_dir():
            return ToolResult(ok=False, output=f"'{path}' is a directory, not a file.")
        if _is_binary_file(resolved):
            return ToolResult(ok=False, output=f"'{path}' appears to be a binary file.")

        size = resolved.stat().st_size
        if size > self.max_file_read_bytes and start_line is None and end_line is None:
            raw_bytes = resolved.read_bytes()[: self.max_file_read_bytes]
            text = raw_bytes.decode("utf-8", errors="replace")
            truncated_note = f"\n... [Truncated at {self.max_file_read_bytes} bytes; use start_line/end_line to read more]"
        else:
            text = resolved.read_text(encoding="utf-8", errors="replace")
            truncated_note = ""

        lines = text.splitlines()
        total_lines = len(lines)
        s = max(1, start_line or 1)
        e = min(total_lines, end_line or total_lines)
        if s > total_lines and total_lines > 0:
            return ToolResult(
                ok=False,
                output=f"start_line {s} exceeds total line count ({total_lines}) in '{path}'.",
            )

        selected = lines[s - 1 : e]
        numbered = "\n".join(f"{idx:>4} | {line}" for idx, line in enumerate(selected, start=s))
        header = f"File: {self.sandbox.rel_path(resolved)} (lines {s}-{e} of {total_lines})\n"
        return ToolResult(
            ok=True,
            output=f"{header}{numbered}{truncated_note}",
            metadata={"path": self.sandbox.rel_path(resolved), "total_lines": total_lines},
        )

    def list_files(
        self,
        path: str = ".",
        glob_pattern: str = "*",
        recursive: bool = True,
        max_results: int = 200,
    ) -> ToolResult:
        resolved = self.sandbox.resolve_path(path, must_exist=True)
        if not resolved.is_dir():
            return ToolResult(ok=False, output=f"'{path}' is not a directory.")

        entries: list[str] = []
        iterator = resolved.rglob("*") if recursive else resolved.iterdir()
        for item in sorted(iterator):
            if self.sandbox.is_ignored(item):
                continue
            if not fnmatch.fnmatch(item.name, glob_pattern):
                continue
            rel = self.sandbox.rel_path(item)
            if item.is_dir():
                entries.append(f"{rel}/")
            else:
                size = item.stat().st_size
                entries.append(f"{rel} ({size} B)")
            if len(entries) >= max_results:
                entries.append(f"... [truncated at {max_results} entries]")
                break

        if not entries:
            return ToolResult(ok=True, output=f"No files found in '{self.sandbox.rel_path(resolved)}'.")
        return ToolResult(
            ok=True,
            output="\n".join(entries),
            metadata={"count": len(entries)},
        )

    def write_file(
        self,
        path: str,
        content: str,
        overwrite: bool = True,
    ) -> ToolResult:
        resolved = self.sandbox.resolve_path(path, must_exist=False)
        if resolved.exists() and resolved.is_dir():
            return ToolResult(ok=False, output=f"Cannot write to directory '{path}'.")
        if resolved.exists() and not overwrite:
            return ToolResult(ok=False, output=f"File '{path}' already exists and overwrite=False.")

        old_text = resolved.read_text(encoding="utf-8", errors="replace") if resolved.exists() else None
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")

        rel = self.sandbox.rel_path(resolved)
        line_count = len(content.splitlines())
        if old_text is None:
            return ToolResult(
                ok=True,
                output=f"Created '{rel}' ({line_count} lines, {len(content)} bytes).",
                metadata={"path": rel, "action": "created"},
            )

        diff = "".join(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
            )
        )
        summary = f"Updated '{rel}' ({line_count} lines)."
        if diff:
            summary += f"\n{_truncate(diff, 3000)}"
        return ToolResult(
            ok=True,
            output=summary,
            metadata={"path": rel, "action": "updated"},
        )

    def edit_file(
        self,
        path: str,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> ToolResult:
        resolved = self.sandbox.resolve_path(path, must_exist=True)
        if resolved.is_dir():
            return ToolResult(ok=False, output=f"'{path}' is a directory.")
        if not target:
            return ToolResult(ok=False, output="target text must not be empty.")

        original = resolved.read_text(encoding="utf-8", errors="replace")
        occurrences = original.count(target)
        if occurrences == 0:
            return ToolResult(
                ok=False,
                output=f"Target snippet not found in '{self.sandbox.rel_path(resolved)}'.",
            )
        if occurrences > 1 and not replace_all:
            return ToolResult(
                ok=False,
                output=(
                    f"Target snippet matched {occurrences} times in '{self.sandbox.rel_path(resolved)}'. "
                    "Provide more surrounding context or set replace_all=true."
                ),
            )

        updated = original.replace(target, replacement) if replace_all else original.replace(target, replacement, 1)
        resolved.write_text(updated, encoding="utf-8")

        rel = self.sandbox.rel_path(resolved)
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=2,
            )
        )
        return ToolResult(
            ok=True,
            output=f"Edited '{rel}' ({occurrences if replace_all else 1} replacement(s)).\n{_truncate(diff, 3000)}",
            metadata={"path": rel, "replacements": occurrences if replace_all else 1},
        )

    def search_code(
        self,
        query: str,
        path: str = ".",
        is_regex: bool = False,
        case_sensitive: bool = False,
        file_glob: str = "*",
        max_results: int = 100,
    ) -> ToolResult:
        if not query:
            return ToolResult(ok=False, output="Search query must not be empty.")

        resolved = self.sandbox.resolve_path(path, must_exist=True)
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            pattern = re.compile(query if is_regex else re.escape(query), flags)
        except re.error as exc:
            return ToolResult(ok=False, output=f"Invalid regex pattern: {exc}")

        files = [resolved] if resolved.is_file() else sorted(resolved.rglob("*"))
        matches: list[str] = []

        for file_path in files:
            if not file_path.is_file() or self.sandbox.is_ignored(file_path):
                continue
            if not fnmatch.fnmatch(file_path.name, file_glob):
                continue
            if _is_binary_file(file_path):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            rel = self.sandbox.rel_path(file_path)
            for line_no, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{rel}:{line_no}: {line.strip()}")
                    if len(matches) >= max_results:
                        matches.append(f"... [truncated at {max_results} matches]")
                        return ToolResult(
                            ok=True,
                            output="\n".join(matches),
                            metadata={"matches": max_results, "truncated": True},
                        )

        if not matches:
            return ToolResult(ok=True, output=f"No matches found for '{query}'.", metadata={"matches": 0})
        return ToolResult(
            ok=True,
            output="\n".join(matches),
            metadata={"matches": len(matches), "truncated": False},
        )

    def run_command(self, command: str, timeout: int | None = None) -> ToolResult:
        verdict = self.guardrails.evaluate(command)
        if verdict.decision == "block":
            return ToolResult(
                ok=False,
                output=verdict.reason,
                metadata={"guardrail": "blocked", "risk_level": verdict.risk_level},
            )

        approved_by_human = False
        if verdict.decision == "ask_approval":
            if self.approval_callback is None:
                return ToolResult(
                    ok=False,
                    output=f"{verdict.reason} (no human approver configured; blocked by default).",
                    metadata={"guardrail": "approval_required", "risk_level": verdict.risk_level},
                )
            req = ApprovalRequest(
                command=command,
                reason=verdict.reason,
                risk_level=verdict.risk_level,
            )
            if not self.approval_callback(req):
                return ToolResult(
                    ok=False,
                    output=f"Command denied by user: {verdict.reason}",
                    metadata={"guardrail": "denied_by_user", "risk_level": verdict.risk_level},
                )
            approved_by_human = True

        effective_timeout = min(timeout or self.command_timeout, 120)
        used_docker = False
        try:
            if self.docker_sandbox is not None:
                used_docker = True
                proc = self.docker_sandbox.run(command, timeout=effective_timeout)
            else:
                rc, so, se, status = run_bounded(
                    command, cwd=str(self.sandbox.root), env=self.guardrails.build_safe_env(),
                    timeout=effective_timeout, cancel_check=getattr(self, "cancel_check", None))
                if status != "done":
                    partial = (f"STDOUT:\n{so}" if so else "") + (f"\nSTDERR:\n{se}" if se else "")
                    why = ("Stopped by the user" if status == "cancelled"
                           else f"Command killed after {effective_timeout}s (it did not finish)")
                    return ToolResult(
                        ok=False,
                        output=(f"{why}: {command}\n"
                                "The command and everything it started were ended. Do not start servers or watchers "
                                "in the foreground (http.server, npm start, dev servers): a static site needs no "
                                "server, open the file directly, or check it with a short command that exits." + "\n"
                                + _truncate(partial, self.max_command_output_chars)),
                        metadata={"timeout": effective_timeout, "status": status, "docker": used_docker},
                    )
                proc = subprocess.CompletedProcess(command, rc, so, se)
        except subprocess.TimeoutExpired:
            return ToolResult(
                ok=False,
                output=f"Command timed out after {effective_timeout}s: {command}",
                metadata={"timeout": effective_timeout, "docker": used_docker},
            )
        except FileNotFoundError as exc:
            return ToolResult(
                ok=False,
                output=f"Command runner unavailable ({exc}). Is Docker installed?",
                metadata={"docker": used_docker},
            )

        combined = ""
        if proc.stdout:
            combined += f"STDOUT:\n{proc.stdout}"
        if proc.stderr:
            if combined:
                combined += "\n"
            combined += f"STDERR:\n{proc.stderr}"
        if not combined:
            combined = "(no output)"

        combined = _truncate(combined, self.max_command_output_chars)
        return ToolResult(
            ok=(proc.returncode == 0),
            output=f"Exit code: {proc.returncode}\n{combined}",
            metadata={
                "exit_code": proc.returncode,
                "risk_level": verdict.risk_level,
                "approved_by_human": approved_by_human,
            },
        )

    def verify_code(
        self,
        path: str | None = None,
        command: str | None = None,
    ) -> ToolResult:
        """Verify syntax, run tests, or run a custom verification command."""
        if command:
            return self.run_command(command)

        if path:
            resolved = self.sandbox.resolve_path(path, must_exist=True)
            rel = self.sandbox.rel_path(resolved)

            if resolved.is_file():
                suffix = resolved.suffix.lower()
                if suffix == ".py":
                    try:
                        py_compile.compile(str(resolved), doraise=True)
                    except py_compile.PyCompileError as exc:
                        return ToolResult(ok=False, output=f"Python syntax error in '{rel}':\n{exc}")

                    # If it's a pytest file, run pytest on it automatically.
                    if resolved.name.startswith("test_") or resolved.name.endswith("_test.py"):
                        return self.run_command(f"{sys.executable} -m pytest -q {rel}")
                    return ToolResult(ok=True, output=f"Python syntax check passed for '{rel}'.")

                if suffix == ".json":
                    try:
                        json.loads(resolved.read_text(encoding="utf-8"))
                        return ToolResult(ok=True, output=f"JSON validation passed for '{rel}'.")
                    except json.JSONDecodeError as exc:
                        return ToolResult(ok=False, output=f"Invalid JSON in '{rel}': {exc}")

                if suffix in {".js", ".mjs", ".cjs"}:
                    return self.run_command(f"node --check {rel}")

                return ToolResult(ok=True, output=f"File '{rel}' exists ({resolved.stat().st_size} bytes); no specific verifier for '{suffix}'.")

            # Directory target: run pytest if Python tests exist
            return self.run_command(f"{sys.executable} -m pytest -q {rel}")

        # Default workspace verification: pytest if tests exist, else compileall
        if (self.sandbox.root / "tests").is_dir() or any(self.sandbox.root.glob("test_*.py")):
            return self.run_command(f"{sys.executable} -m pytest -q")
        return self.run_command(f"{sys.executable} -m compileall -q .")

    def remember(self, key: str, content: str, tags: str = "") -> ToolResult:
        if self.memory_store is None:
            return ToolResult(ok=False, output="Persistent memory store is not configured.")
        self.memory_store.save_memory(key=key, content=content, tags=tags)
        return ToolResult(ok=True, output=f"Saved persistent memory '{key}'.")

    def recall_memory(self, query: str = "", limit: int = 10) -> ToolResult:
        if self.memory_store is None:
            return ToolResult(ok=False, output="Persistent memory store is not configured.")
        items = self.memory_store.search_memories(query=query, limit=limit)
        if not items:
            return ToolResult(ok=True, output="No matching memories found.")
        lines = [f"- [{m['key']}] ({m['tags'] or 'general'}): {m['content']}" for m in items]
        return ToolResult(ok=True, output="\n".join(lines), metadata={"count": len(items)})

    def delegate_subagent(
        self,
        role: str,
        prompt: str,
        read_only: bool = True,
        max_steps: int = 10,
    ) -> ToolResult:
        if self.subagent_runner is None:
            return ToolResult(ok=False, output="Subagent delegation is not available in this context.")
        return self.subagent_runner(role, prompt, read_only, max_steps)

    def load_skill(self, name: str) -> ToolResult:
        if self.extensions is None:
            return ToolResult(ok=False, output="Skills manager is not configured.")
        try:
            content = self.extensions.load_skill(name)
            return ToolResult(ok=True, output=content, metadata={"skill": name})
        except KeyError as exc:
            return ToolResult(ok=False, output=str(exc))

    def mcp_call(
        self,
        server: str,
        action: str = "list_tools",
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> ToolResult:
        if self.extensions is None:
            return ToolResult(ok=False, output="MCP manager is not configured.")
        act = action.strip().lower()
        try:
            if act == "list_tools":
                tools = self.extensions.list_mcp_tools(server)
                return ToolResult(
                    ok=True,
                    output=json.dumps(tools, indent=2),
                    metadata={"server": server, "action": "list_tools", "count": len(tools)},
                )
            if act == "call_tool":
                if not tool_name:
                    return ToolResult(ok=False, output="tool_name is required for mcp_call(action='call_tool').")
                res = self.extensions.call_mcp_tool(server, tool_name, arguments or {})
                return ToolResult(
                    ok=True,
                    output=_truncate(json.dumps(res, indent=2), self.max_command_output_chars),
                    metadata={"server": server, "tool": tool_name},
                )
            return ToolResult(ok=False, output=f"Unknown mcp_call action '{action}'. Use 'list_tools' or 'call_tool'.")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(ok=False, output=f"MCP call failed: {exc}")

    def web_search(self, query: str) -> ToolResult:
        """Search the internet via Gemini Google Search grounding through LiteLLM."""
        if not query.strip():
            return ToolResult(ok=False, output="Search query must not be empty.")
        try:
            resp = self._search_completion_fn(
                model=self.search_model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Search the web and provide a concise, factual, up-to-date answer with sources for:\n{query}"
                        ),
                    }
                ],
                tools=[{"googleSearch": {}}],
            )
            msg = resp.choices[0].message
            answer = (getattr(msg, "content", None) or "").strip()

            # Extract Gemini grounding citations if present
            sources: list[str] = []
            for container in (resp, msg, getattr(msg, "provider_specific_fields", None)):
                if container is None:
                    continue
                gm = getattr(container, "vertex_ai_grounding_metadata", None) or getattr(
                    container, "grounding_metadata", None
                )
                if isinstance(container, dict):
                    gm = container.get("vertex_ai_grounding_metadata") or container.get("grounding_metadata")
                if isinstance(gm, list):
                    for entry in gm:
                        chunks = entry.get("groundingChunks", []) if isinstance(entry, dict) else []
                        for ch in chunks:
                            web = ch.get("web", {}) if isinstance(ch, dict) else {}
                            uri = web.get("uri")
                            title = web.get("title") or uri
                            if uri:
                                sources.append(f"- [{title}]({uri})")
                elif isinstance(gm, dict):
                    for ch in gm.get("groundingChunks", []):
                        web = ch.get("web", {}) if isinstance(ch, dict) else {}
                        uri = web.get("uri")
                        title = web.get("title") or uri
                        if uri:
                            sources.append(f"- [{title}]({uri})")

            output = answer or "(no search summary returned)"
            if sources:
                unique_sources = list(dict.fromkeys(sources))[:10]
                output += "\n\nSources:\n" + "\n".join(unique_sources)
            return ToolResult(
                ok=True,
                output=_truncate(output, self.max_command_output_chars),
                metadata={"model": self.search_model, "query": query, "sources": len(sources)},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                ok=False,
                output=f"Gemini web search failed ({self.search_model}): {exc}",
                metadata={"model": self.search_model},
            )

    def browser_use(
        self,
        action: str,
        url: str | None = None,
        selector: str | None = None,
        text: str | None = None,
        path: str | None = None,
    ) -> ToolResult:
        ok, output = self.browser_controller.browser_action(
            action, url=url, selector=selector, text=text, path=path
        )
        return ToolResult(ok=ok, output=_truncate(output, self.max_command_output_chars), metadata={"action": action})

    def computer_use(
        self,
        action: str,
        x: int | None = None,
        y: int | None = None,
        text: str | None = None,
        path: str | None = None,
    ) -> ToolResult:
        act = action.strip().lower()
        if act in {"click", "type", "key"}:
            if self.approval_callback is None:
                return ToolResult(
                    ok=False,
                    output=f"Computer-use action '{act}' requires human approval (no approver configured).",
                )
            req = ApprovalRequest(
                command=f"computer_use(action={act}, x={x}, y={y}, text={text!r})",
                reason=f"Desktop computer-use action '{act}' requires explicit human approval.",
                risk_level="high",
            )
            if not self.approval_callback(req):
                return ToolResult(ok=False, output=f"Computer-use action '{act}' denied by user.")

        ok, output = self.browser_controller.computer_action(act, x=x, y=y, text=text, path=path)
        return ToolResult(ok=ok, output=output, metadata={"action": act})
