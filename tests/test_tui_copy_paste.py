"""TUI copy/paste: a multi-line paste is kept whole (shown as a token, expanded on Enter), and /copy, Ctrl+Y put the
last answer or the whole chat on the clipboard.

Runs with pytest-asyncio-free plumbing:  .venv\\Scripts\\python.exe tests\\test_tui_copy_paste.py
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace

from textual import events

from agentops_agent import profiles  # noqa: F401
from agentops_agent import tui as tui_mod
from agentops_agent.core import AgentConfig, CoreAgent
from agentops_agent.tui import CopyLog, KiwiTUI, PasteInput


def _resp(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def _run() -> None:
    copied: list[str] = []
    tui_mod.copy_to_system_clipboard = lambda text: (copied.append(text) or True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        agent = CoreAgent(AgentConfig(workspace=Path(d), auto_checkpoint=False), profile="core",
                          completion_fn=lambda **_: _resp("The answer is 42."))
        app = KiwiTUI(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            inp = app.query_one(PasteInput)
            inp.focus()
            # multi-line paste is kept whole
            inp.on_paste(events.Paste("first line\nsecond line\nthird line"))
            assert "[Pasted text #1: 3 lines]" in inp.value, inp.value
            inp.value = "explain this: " + inp.value
            assert inp.expand(inp.value) == "explain this: first line\nsecond line\nthird line"
            inp.value = ""
            # a normal question reaches the model; the answer can be copied
            inp.value = "what is the answer?"
            await pilot.press("enter")
            for _ in range(60):
                await pilot.pause(0.1)
                if app._last_answer:
                    break
            assert app._last_answer == "The answer is 42.", app._last_answer
            await pilot.press("ctrl+y")
            await pilot.pause(0.2)
            assert copied and copied[-1] == "The answer is 42.", copied
            inp.value = "/copy all"
            await pilot.press("enter")
            await pilot.pause(0.3)
            whole = app.query_one("#chat-log", CopyLog).plain_text()
            assert "what is the answer?" in whole and "The answer is 42." in whole, whole[:300]
            assert copied[-1].count("The answer is 42.") >= 1 and "what is the answer?" in copied[-1]


def test_tui_copy_and_paste() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    test_tui_copy_and_paste()
    print("PASS test_tui_copy_and_paste")


async def _run_queue() -> None:
    import threading
    gate = threading.Event()
    seen: list[str] = []

    def completion(**kwargs):
        seen.append(kwargs["messages"][-1]["content"])
        if len(seen) == 1:
            gate.wait(10)
        return _resp(f"answer {len(seen)}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        agent = CoreAgent(AgentConfig(workspace=Path(d), auto_checkpoint=False), profile="core", completion_fn=completion)
        app = KiwiTUI(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            inp = app.query_one(PasteInput)
            inp.focus()
            inp.value = "first"
            await pilot.press("enter")
            await pilot.pause(0.5)
            for text in ("second", "third"):
                inp.value = text
                await pilot.press("enter")
                await pilot.pause(0.2)
            assert app._queue == ["second", "third"], app._queue
            assert app.query_one("#queue-panel").has_class("visible")
            gate.set()
            for _ in range(100):
                await pilot.pause(0.1)
                if len(seen) == 3 and not app._busy:
                    break
            assert seen == ["first", "second", "third"], seen
            assert app._queue == [] and not app.query_one("#queue-panel").has_class("visible")


def test_message_queue_runs_in_order() -> None:
    asyncio.run(_run_queue())


if __name__ == "__main__" and True:
    test_message_queue_runs_in_order()
    print("PASS test_message_queue_runs_in_order")


async def _run_approval_timeout() -> None:
    import os
    import threading
    from agentops_agent.guardrails import ApprovalRequest

    os.environ["KIWI_APPROVAL_TIMEOUT"] = "1"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        agent = CoreAgent(AgentConfig(workspace=Path(d), auto_checkpoint=False), profile="core",
                          completion_fn=lambda **_: _resp("x"))
        app = KiwiTUI(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            box: dict = {}
            t = threading.Thread(target=lambda: box.setdefault(
                "r", app._request_human_approval_from_thread(ApprovalRequest(command="dir /s", reason="t", risk_level="high"))))
            t.start()
            for _ in range(60):
                await pilot.pause(0.1)
                if "r" in box:
                    break
            t.join(5)
            assert box.get("r") is False, box
            assert "denied" in app.query_one("#chat-log", CopyLog).plain_text()
    os.environ.pop("KIWI_APPROVAL_TIMEOUT", None)


def test_approval_times_out() -> None:
    asyncio.run(_run_approval_timeout())


if __name__ == "__main__" and True:
    test_approval_times_out()
    print("PASS test_approval_times_out")
