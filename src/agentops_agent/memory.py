"""In-session context management, cross-session SQLite memory, and checkpointing."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .sandbox import WorkspaceSandbox


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate token count for a list of chat messages."""
    total_chars = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            total_chars += len(json.dumps(content))
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg["tool_calls"]))
        total_chars += 16  # message framing overhead
    return max(1, total_chars // 4)


EXTRACTED_KNOWLEDGE_HEADER = "[Extracted Verbatim Knowledge — Do Not Summarize]"
NARRATIVE_SUMMARY_HEADER = "[Compacted Narrative Summary of Earlier Turns]"


class ContextManager:
    """Middle-out two-pass context manager:
    1. Preserve the system prompt verbatim.
    2. Preserve the oldest `keep_initial` (default 10) conversation messages intact.
    3. Preserve the newest `keep_recent` (default 10) conversation messages intact.
    4. Scan the full context to extract all relevant knowledge WITHOUT summarization.
    5. Summarize only the compacted middle turns between head and tail.
    """

    def __init__(
        self,
        max_context_tokens: int = 32_000,
        keep_recent: int = 10,
        keep_initial: int = 10,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.keep_recent = keep_recent
        self.keep_initial = keep_initial
        # Token estimates are chars/4, which is far too optimistic for code and JSON-escaped text, and the tool
        # definitions sent with every request are not part of `messages` at all. So the estimate is scaled by a
        # factor learned from the server's own prompt_tokens (calibrate()), and the tool schemas are added.
        self.calibration = 1.35          # conservative until the first real usage number arrives
        self.tools_chars = 0

    def set_tools(self, tool_schemas: list[dict[str, Any]] | None) -> None:
        """Remember how large the tool definitions are (they are sent with every request)."""
        self.tools_chars = len(json.dumps(tool_schemas or []))

    def base_estimate(self, messages: list[dict[str, Any]]) -> int:
        """Uncalibrated estimate: messages plus tool definitions, 4 characters per token."""
        return estimate_tokens(messages) + self.tools_chars // 4

    def estimate(self, messages: list[dict[str, Any]]) -> int:
        return int(self.base_estimate(messages) * self.calibration)

    def calibrate(self, base_estimate: int, actual_prompt_tokens: int) -> None:
        """Learn the real tokens-per-estimate ratio from the server's usage (smoothed, kept in 0.8 .. 3.5)."""
        if base_estimate <= 0 or actual_prompt_tokens <= 0:
            return
        ratio = max(0.8, min(3.5, actual_prompt_tokens / base_estimate))
        self.calibration = 0.5 * self.calibration + 0.5 * ratio

    def needs_compaction(self, messages: list[dict[str, Any]]) -> bool:
        return self.estimate(messages) > int(self.max_context_tokens * 0.75)

    @staticmethod
    def shrink_bulky(messages: list[dict[str, Any]], keep_last: int = 2, arg_limit: int = 500,
                     out_limit: int = 1500) -> list[dict[str, Any]]:
        """Lossless-enough shrink of old bulky payloads: the content a write_file/edit_file call carried (it is on
        disk already) and long tool outputs are replaced by a short marker; the newest `keep_last` messages stay
        whole. Returns new message dicts, the input list is not changed."""
        out: list[dict[str, Any]] = []
        cut = max(0, len(messages) - keep_last)
        for i, m in enumerate(messages):
            if i >= cut or m.get("role") == "system":
                out.append(m)
                continue
            m2 = dict(m)
            if m2.get("tool_calls"):
                calls = []
                for tc in m2["tool_calls"]:
                    tc = dict(tc) if isinstance(tc, dict) else tc
                    fn = dict(tc.get("function", {})) if isinstance(tc, dict) else None
                    if fn is not None and isinstance(fn.get("arguments"), str) and len(fn["arguments"]) > arg_limit:
                        try:
                            args = json.loads(fn["arguments"])
                            for k, v in list(args.items()):
                                if isinstance(v, str) and len(v) > arg_limit:
                                    args[k] = f"[{len(v)} characters omitted; already applied]"
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                        except (ValueError, TypeError, AttributeError):
                            fn["arguments"] = fn["arguments"][:arg_limit] + f"...[{len(fn['arguments'])} chars cut]"
                        tc["function"] = fn
                    calls.append(tc)
                m2["tool_calls"] = calls
            content = m2.get("content")
            if m2.get("role") == "tool" and isinstance(content, str) and len(content) > out_limit:
                half = out_limit // 2
                omitted = len(content) - out_limit
                m2["content"] = content[:half] + "\n...[" + str(omitted) + " characters omitted]...\n" + content[-half:]
            out.append(m2)
        return out

    def extract_verbatim_knowledge(
        self,
        messages: list[dict[str, Any]],
        extract_fn: Callable[[str], str] | None = None,
    ) -> str:
        """Pass 1: Scan full context and extract exact, lossless knowledge without summarization."""
        prior_blocks: list[str] = []
        user_requirements: list[str] = []
        files_modified: list[str] = []
        files_inspected: list[str] = []
        commands_and_checks: list[str] = []
        errors_and_blockers: list[str] = []
        saved_memories: list[str] = []
        raw_context_lines: list[str] = []

        for msg in messages:
            role = msg.get("role", "")
            content = str(msg.get("content") or "").strip()

            # Carry forward previously extracted verbatim knowledge untouched
            if role == "system" and content.startswith(EXTRACTED_KNOWLEDGE_HEADER):
                prior_body = content[len(EXTRACTED_KNOWLEDGE_HEADER) :].strip()
                if prior_body:
                    prior_blocks.append(prior_body)
                continue

            if role == "system":
                continue

            if role == "user" and content:
                user_requirements.append(content)
                raw_context_lines.append(f"USER: {content}")
                continue

            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}

                    if name in {"write_file", "edit_file"} and args.get("path"):
                        files_modified.append(f"{name}: {args['path']}")
                    elif name in {"read_file", "search_code"} and args.get("path"):
                        files_inspected.append(f"{name}: {args['path']}")
                    elif name == "run_command" and args.get("command"):
                        commands_and_checks.append(f"cmd: {args['command']}")
                    elif name == "verify_code":
                        target = args.get("command") or args.get("path") or "workspace"
                        commands_and_checks.append(f"verify: {target}")
                    elif name == "remember" and args.get("key"):
                        saved_memories.append(f"{args['key']}: {args.get('content', '')}")
                if content:
                    raw_context_lines.append(f"ASSISTANT: {content[:600]}")
                continue

            if role == "tool" and content:
                tname = str(msg.get("name", "tool"))
                first_line = content.splitlines()[0].strip()[:240]
                if content.startswith("[ERROR]") or "Exit code:" in first_line and not first_line.endswith("Exit code: 0"):
                    errors_and_blockers.append(f"{tname}: {first_line}")
                elif "FAIL" in content or "Traceback" in content or "AssertionError" in content:
                    errors_and_blockers.append(f"{tname}: {first_line}")
                raw_context_lines.append(f"TOOL({tname}): {first_line}")

        # The block is MERGED by section, not nested: earlier blocks are parsed back into their sections, lines are
        # de-duplicated, every line is cut to 300 characters, and the whole block is kept inside a budget tied to the
        # context window (otherwise every compaction made it bigger until it alone filled a small window).
        order = ["Exact User Requirements", "Files Created / Modified", "Files Inspected", "Commands & Verification",
                 "Observed Errors / Failures", "Recorded Decisions & Facts", "Additional Extracted Facts (Verbatim)"]
        merged: dict[str, list[str]] = {name: [] for name in order}

        def _add(section: str, line: str) -> None:
            line = " ".join(line.split()) if len(line) > 300 else line.rstrip()
            line = line[:300]
            if line.strip() and line not in merged.setdefault(section, []):
                merged[section].append(line)

        for body in prior_blocks:
            current = order[0]
            for ln in body.splitlines():
                if ln.startswith("## "):
                    title = ln[3:].strip()
                    if title != "Prior Extracted Knowledge":
                        current = title
                    continue
                _add(current, ln.lstrip("- ").strip() if ln.startswith("- ") else ln)
        for section, items in (
            ("Exact User Requirements", user_requirements),
            ("Files Created / Modified", files_modified),
            ("Files Inspected", files_inspected),
            ("Commands & Verification", commands_and_checks),
            ("Observed Errors / Failures", errors_and_blockers),
            ("Recorded Decisions & Facts", saved_memories),
        ):
            for it in items:
                _add(section, it)

        # Optional LLM lossless fact extractor: its newest answer replaces the older one (not appended again)
        if extract_fn is not None and raw_context_lines:
            try:
                llm_facts = extract_fn("\n".join(raw_context_lines)).strip()
                if llm_facts:
                    merged["Additional Extracted Facts (Verbatim)"] = []
                    for ln in llm_facts.splitlines():
                        _add("Additional Extracted Facts (Verbatim)", ln)
            except Exception:  # noqa: BLE001
                pass

        # Budget: about 15 % of the window in characters (4 chars per token), at least 3000 characters
        budget = max(3000, int(self.max_context_tokens * 4 * 0.15))

        def _size() -> int:
            return sum(len(x) + 3 for lines in merged.values() for x in lines) + 40 * len(merged)

        while _size() > budget:
            biggest = max(merged, key=lambda k: sum(len(x) for x in merged[k]))
            if not merged[biggest]:
                break
            merged[biggest].pop(0)               # drop the OLDEST line of the largest section

        sections: list[str] = []
        for name in list(order) + [k for k in merged if k not in order]:
            lines = merged.get(name) or []
            if lines:
                sections.append(f"## {name}\n" + "\n".join(f"- {x}" for x in lines))
        return "\n\n".join(sections).strip()

    def repack_system_blocks(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Re-merge the extracted-knowledge block(s) inside the size budget and cap the narrative summary. Sessions saved
        by older versions can hold a block that alone fills a small context window."""
        knowledge = [m for m in messages if m.get("role") == "system"
                     and str(m.get("content") or "").startswith(EXTRACTED_KNOWLEDGE_HEADER)]
        out: list[dict[str, Any]] = []
        done = False
        cap = max(2000, int(self.max_context_tokens * 4 * 0.08))
        for m in messages:
            content = str(m.get("content") or "")
            if m.get("role") == "system" and content.startswith(EXTRACTED_KNOWLEDGE_HEADER):
                if not done:
                    body = self.extract_verbatim_knowledge(knowledge)
                    out.append({"role": "system", "content": EXTRACTED_KNOWLEDGE_HEADER + "\n" + body})
                    done = True
                continue
            if m.get("role") == "system" and content.startswith(NARRATIVE_SUMMARY_HEADER) and len(content) > cap:
                m = {**m, "content": content[:cap] + "\n...[older summary cut]"}
            out.append(m)
        return out

    def compact(
        self,
        messages: list[dict[str, Any]],
        summary_fn: Callable[[str], str] | None = None,
        extract_fn: Callable[[str], str] | None = None,
        aggressive: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """Middle-out two-pass compaction:
        1. Keep primary system prompt verbatim.
        2. Keep the oldest `keep_initial` (default 10) messages intact.
        3. Keep the newest `keep_recent` (default 10) messages intact.
        4. Extract all relevant knowledge from the full context without summarization.
        5. Summarize only the middle turns between head and tail.
        """
        # 0. Shrink old bulky payloads first (file contents already on disk, long tool outputs). On a small
        #    context window this alone often frees enough; `aggressive` also keeps fewer messages whole.
        before_shrink = self.estimate(messages)
        messages = self.shrink_bulky(messages, keep_last=2 if aggressive else 4)
        keep_initial, keep_recent = (2, 4) if aggressive else (self.keep_initial, self.keep_recent)

        # 1. Preserve primary system prompt verbatim
        system_msgs = [m for m in messages[:1] if m.get("role") == "system"]
        raw_body = messages[len(system_msgs) :]

        # Separate any previous compaction system blocks from actual conversation turns
        prior_summaries: list[str] = []
        convo: list[dict[str, Any]] = []
        for m in raw_body:
            content = str(m.get("content") or "").strip()
            if m.get("role") == "system" and content.startswith(EXTRACTED_KNOWLEDGE_HEADER):
                continue  # Carried forward verbatim by extract_verbatim_knowledge(messages)
            if m.get("role") == "system" and content.startswith(NARRATIVE_SUMMARY_HEADER):
                body_txt = content[len(NARRATIVE_SUMMARY_HEADER) :].strip()
                if body_txt:
                    prior_summaries.append(body_txt)
                continue
            convo.append(m)

        if len(convo) <= keep_initial + keep_recent:
            messages = self.repack_system_blocks(messages)
            return messages, (f"Shrank old file contents and long outputs (~{before_shrink:,} -> ~{self.estimate(messages):,} tokens).")

        # 2. Compute safe head boundary (never split an assistant tool_calls from its tool results)
        head_end = min(keep_initial, len(convo))
        while head_end < len(convo) and convo[head_end].get("role") == "tool":
            head_end += 1

        # 3. Compute safe tail boundary (never orphan a leading 'tool' message)
        tail_start = max(head_end, len(convo) - keep_recent)
        while tail_start < len(convo) and convo[tail_start].get("role") == "tool":
            tail_start += 1

        if tail_start - head_end <= 1:
            messages = self.repack_system_blocks(messages)
            return messages, (f"Shrank old file contents and long outputs (~{before_shrink:,} -> ~{self.estimate(messages):,} tokens).")

        head = convo[:head_end]
        middle = convo[head_end:tail_start]
        recent = convo[tail_start:]

        # 4. Pass 1 — Full-context verbatim knowledge extraction (no summarization)
        extracted_knowledge = self.extract_verbatim_knowledge(messages, extract_fn=extract_fn)

        # 5. Pass 2 — Summarize ONLY the middle narrative turns
        transcript_lines: list[str] = []
        for prev in prior_summaries:
            transcript_lines.append(f"EARLIER SUMMARY: {prev}")
        for m in middle:
            role = m.get("role", "unknown")
            content = str(m.get("content") or "").strip()
            if len(content) > 400:
                content = content[:400] + "..."
            if m.get("tool_calls"):
                names = [tc.get("function", {}).get("name", "?") for tc in m["tool_calls"]]
                transcript_lines.append(f"{role.upper()} called tools: {', '.join(names)}")
            elif content:
                transcript_lines.append(f"{role.upper()}: {content}")

        raw_transcript = "\n".join(transcript_lines)
        if summary_fn is not None and raw_transcript:
            try:
                summary_text = summary_fn(raw_transcript).strip()
            except Exception:  # noqa: BLE001
                summary_text = self._fallback_summary(transcript_lines)
        else:
            summary_text = self._fallback_summary(transcript_lines)

        summary_text = summary_text[: max(2000, int(self.max_context_tokens * 4 * 0.08))]
        new_messages: list[dict[str, Any]] = [*system_msgs, *head]
        if extracted_knowledge:
            new_messages.append(
                {
                    "role": "system",
                    "content": f"{EXTRACTED_KNOWLEDGE_HEADER}\n{extracted_knowledge}",
                }
            )
        if summary_text:
            new_messages.append(
                {
                    "role": "system",
                    "content": f"{NARRATIVE_SUMMARY_HEADER}\n{summary_text}",
                }
            )
        new_messages.extend(recent)

        before = before_shrink
        after = self.estimate(new_messages)
        return (
            new_messages,
            f"Compacted {len(middle)} middle messages (kept first {len(head)} + last {len(recent)}) "
            f"with verbatim knowledge extraction (~{before:,} -> ~{after:,} tokens).",
        )

    @staticmethod
    def _fallback_summary(lines: list[str]) -> str:
        if len(lines) <= 16:
            return "\n".join(lines)
        return "\n".join(lines[:8] + [f"... ({len(lines) - 16} earlier entries omitted) ..."] + lines[-8:])


class MemoryStore:
    """SQLite-backed storage for cross-session memory, sessions, and checkpoints."""

    MAX_SNAPSHOT_FILE_BYTES = 512_000

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "agentops.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    model TEXT NOT NULL,
                    title TEXT DEFAULT '',
                    status TEXT DEFAULT 'completed',
                    step_count INTEGER DEFAULT 0,
                    messages_json TEXT NOT NULL,
                    usage_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    messages_json TEXT NOT NULL,
                    files_snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT DEFAULT '{}',
                    duration_ms REAL DEFAULT 0.0
                );
                """
            )
            # Lightweight schema migration for existing DBs
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "status" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN status TEXT DEFAULT 'completed'")
            if "step_count" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN step_count INTEGER DEFAULT 0")

    # ------------------------------------------------------------------
    # Persistent cross-session memories
    # ------------------------------------------------------------------

    def save_memory(self, key: str, content: str, tags: str = "") -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (key, content, tags, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    tags = excluded.tags,
                    updated_at = excluded.updated_at
                """,
                (key.strip(), content.strip(), tags.strip(), now),
            )

    def search_memories(self, query: str = "", limit: int = 10) -> list[dict[str, Any]]:
        q = f"%{query.strip()}%"
        with self._connect() as conn:
            if query.strip():
                rows = conn.execute(
                    """
                    SELECT key, content, tags, updated_at
                    FROM memories
                    WHERE key LIKE ? OR content LIKE ? OR tags LIKE ?
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (q, q, q, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT key, content, tags, updated_at
                    FROM memories
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, key: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (key,))
            return cur.rowcount > 0

    def format_memories_for_prompt(self, limit: int = 12) -> str:
        items = self.search_memories("", limit=limit)
        if not items:
            return ""
        lines = [f"- {m['key']}: {m['content']}" for m in items]
        return "Persistent cross-session memories:\n" + "\n".join(lines)

    # ------------------------------------------------------------------
    # Sessions (save / resume across runs)
    # ------------------------------------------------------------------

    def save_session(
        self,
        *,
        session_id: str,
        workspace: str,
        model: str,
        messages: list[dict[str, Any]],
        usage: dict[str, Any],
        title: str = "",
        status: str = "completed",
        step_count: int = 0,
    ) -> None:
        now = _utc_now()
        if not title:
            for msg in messages:
                if msg.get("role") == "user" and msg.get("content"):
                    title = str(msg["content"]).strip().splitlines()[0][:60]
                    break
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, workspace, model, title, status, step_count, messages_json, usage_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    model = excluded.model,
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                    status = excluded.status,
                    step_count = excluded.step_count,
                    messages_json = excluded.messages_json,
                    usage_json = excluded.usage_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    workspace,
                    model,
                    title,
                    status,
                    step_count,
                    json.dumps(messages),
                    json.dumps(usage),
                    now,
                    now,
                ),
            )

    def load_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["messages"] = json.loads(data.pop("messages_json"))
        data["usage"] = json.loads(data.pop("usage_json"))
        return data

    def load_latest_session(self, workspace: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if workspace:
                row = conn.execute(
                    """
                    SELECT * FROM sessions
                    WHERE workspace = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (workspace,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC, rowid DESC LIMIT 1"
                ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["messages"] = json.loads(data.pop("messages_json"))
        data["usage"] = json.loads(data.pop("usage_json"))
        return data

    def list_sessions(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, workspace, model, title, status, step_count, updated_at
                FROM sessions
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Checkpointing (conversation + workspace file snapshots)
    # ------------------------------------------------------------------

    def _snapshot_workspace(self, sandbox: WorkspaceSandbox) -> dict[str, str]:
        snapshot: dict[str, str] = {}
        for item in sorted(sandbox.root.rglob("*")):
            if not item.is_file() or sandbox.is_ignored(item):
                continue
            try:
                if item.stat().st_size > self.MAX_SNAPSHOT_FILE_BYTES:
                    continue
                raw = item.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                snapshot[sandbox.rel_path(item)] = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
        return snapshot

    def create_checkpoint(
        self,
        *,
        session_id: str,
        label: str,
        step: int,
        messages: list[dict[str, Any]],
        sandbox: WorkspaceSandbox,
        max_auto_checkpoints: int = 30,
    ) -> str:
        checkpoint_id = f"cp-{uuid.uuid4().hex[:8]}"
        snapshot = self._snapshot_workspace(sandbox)
        now = _utc_now()
        resolved_label = label or f"step-{step}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (checkpoint_id, session_id, label, step, messages_json, files_snapshot_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    session_id,
                    resolved_label,
                    step,
                    json.dumps(messages),
                    json.dumps(snapshot),
                    now,
                ),
            )
            # Prune oldest auto-checkpoints to keep SQLite lean
            if resolved_label.startswith("auto-"):
                conn.execute(
                    """
                    DELETE FROM checkpoints
                    WHERE label LIKE 'auto-%'
                      AND checkpoint_id NOT IN (
                        SELECT checkpoint_id FROM checkpoints
                        WHERE label LIKE 'auto-%'
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                      )
                    """,
                    (max_auto_checkpoints,),
                )
        return checkpoint_id

    def list_checkpoints(self, session_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT checkpoint_id, session_id, label, step, created_at
                    FROM checkpoints
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT checkpoint_id, session_id, label, step, created_at
                    FROM checkpoints
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def restore_checkpoint(
        self,
        checkpoint_id: str,
        sandbox: WorkspaceSandbox,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Restore conversation history and workspace files to a saved checkpoint."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found.")

        messages: list[dict[str, Any]] = json.loads(row["messages_json"])
        snapshot: dict[str, str] = json.loads(row["files_snapshot_json"])

        # Remove workspace text files that were created after the checkpoint
        removed = 0
        for item in sorted(sandbox.root.rglob("*")):
            if not item.is_file() or sandbox.is_ignored(item):
                continue
            rel = sandbox.rel_path(item)
            if rel not in snapshot:
                try:
                    raw = item.read_bytes()
                    if b"\x00" not in raw[:4096] and len(raw) <= self.MAX_SNAPSHOT_FILE_BYTES:
                        item.unlink()
                        removed += 1
                except OSError:
                    pass

        # Restore snapshotted files
        restored = 0
        for rel, content in snapshot.items():
            target = sandbox.resolve_path(rel, must_exist=False)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            restored += 1

        meta = {
            "checkpoint_id": checkpoint_id,
            "label": row["label"],
            "step": row["step"],
            "files_restored": restored,
            "files_removed": removed,
        }
        return messages, meta

    # ------------------------------------------------------------------
    # Cross-session Audit Log
    # ------------------------------------------------------------------

    def log_audit_event(
        self,
        *,
        session_id: str,
        workspace: str,
        event_type: str,
        actor: str,
        status: str,
        summary: str,
        details: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO audit_log (timestamp, session_id, workspace, event_type, actor, status, summary, details_json, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    session_id,
                    workspace,
                    event_type,
                    actor,
                    status,
                    summary[:500],
                    json.dumps(details or {}, default=str)[:8000],
                    round(float(duration_ms), 2),
                ),
            )
            return int(cur.lastrowid or 0)

    def query_audit_logs(
        self,
        *,
        session_id: str = "",
        event_type: str = "",
        status: str = "",
        query: str = "",
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id.strip():
            clauses.append("session_id = ?")
            params.append(session_id.strip())
        if event_type.strip():
            clauses.append("event_type = ?")
            params.append(event_type.strip())
        if status.strip():
            clauses.append("status = ?")
            params.append(status.strip())
        if query.strip():
            clauses.append("(summary LIKE ? OR details_json LIKE ? OR actor LIKE ?)")
            like = f"%{query.strip()}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM audit_log {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["details"] = json.loads(d.pop("details_json") or "{}")
            except json.JSONDecodeError:
                d["details"] = {}
            results.append(d)
        return results

    def audit_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
            sessions = conn.execute("SELECT COUNT(DISTINCT session_id) FROM audit_log").fetchone()[0]
            blocked = conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE status IN ('blocked', 'denied', 'error')"
            ).fetchone()[0]
            by_session = conn.execute(
                """
                SELECT session_id, COUNT(*) AS events, MAX(timestamp) AS last_seen
                FROM audit_log
                GROUP BY session_id
                ORDER BY MAX(id) DESC
                LIMIT 30
                """
            ).fetchall()
        return {
            "total_events": int(total),
            "sessions_count": int(sessions),
            "flagged_events": int(blocked),
            "sessions": [dict(r) for r in by_session],
        }

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return round(sorted_vals[0], 2)
        k = (len(sorted_vals) - 1) * (pct / 100.0)
        f = int(k)
        c = min(f + 1, len(sorted_vals) - 1)
        val = sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)
        return round(val, 2)

    def audit_analytics(self, session_id: str = "") -> dict[str, Any]:
        """Compute latency percentiles (p50/p90/p95/p99), categorization, and over-time series."""
        where = "WHERE session_id = ?" if session_id.strip() else ""
        params = (session_id.strip(),) if session_id.strip() else ()

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, timestamp, event_type, status, duration_ms, details_json FROM audit_log {where} ORDER BY id ASC",
                params,
            ).fetchall()

        durations: list[float] = []
        latency_series: list[dict[str, Any]] = []
        by_type: dict[str, int] = {}
        by_status: dict[str, int] = {}
        buckets: dict[str, dict[str, int]] = {}

        for row in rows:
            etype = str(row["event_type"])
            status = str(row["status"])
            dur = float(row["duration_ms"] or 0.0)
            ts = str(row["timestamp"])
            minute_bucket = ts[:16]  # YYYY-MM-DD HH:MM

            by_type[etype] = by_type.get(etype, 0) + 1
            by_status[status] = by_status.get(status, 0) + 1

            b = buckets.setdefault(
                minute_bucket,
                {"total": 0, "prompts": 0, "tools": 0, "other": 0, "flagged": 0},
            )
            b["total"] += 1
            if etype == "prompt":
                b["prompts"] += 1
            elif etype in {"tool_call", "web_search", "browser", "mcp", "subagent"}:
                b["tools"] += 1
            else:
                b["other"] += 1
            if status in {"blocked", "denied", "error"}:
                b["flagged"] += 1

            if dur > 0:
                durations.append(dur)
                latency_series.append(
                    {
                        "id": int(row["id"]),
                        "timestamp": ts[11:19] if len(ts) >= 19 else ts,
                        "event_type": etype,
                        "duration_ms": round(dur, 2),
                    }
                )

        sorted_d = sorted(durations)
        percentiles = {
            "count": len(sorted_d),
            "avg_ms": round(sum(sorted_d) / len(sorted_d), 2) if sorted_d else 0.0,
            "p50_ms": self._percentile(sorted_d, 50),
            "p90_ms": self._percentile(sorted_d, 90),
            "p95_ms": self._percentile(sorted_d, 95),
            "p99_ms": self._percentile(sorted_d, 99),
            "max_ms": round(sorted_d[-1], 2) if sorted_d else 0.0,
        }

        over_time = [
            {"bucket": k, **v} for k, v in sorted(buckets.items())[-30:]
        ]

        return {
            "percentiles": percentiles,
            "by_type": [{"type": k, "count": v} for k, v in sorted(by_type.items(), key=lambda x: -x[1])],
            "by_status": [{"status": k, "count": v} for k, v in sorted(by_status.items(), key=lambda x: -x[1])],
            "over_time": over_time,
            "latency_series": latency_series[-60:],
        }
