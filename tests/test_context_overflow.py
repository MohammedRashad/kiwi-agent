"""Context-window safety: calibrated token estimate, shrinking of old bulky payloads, automatic recovery when the
server says the request was larger than its window.

Runs with pytest, or on its own:  .venv\\Scripts\\python.exe tests\\test_context_overflow.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentops_agent import profiles  # noqa: F401
from agentops_agent.core import AgentConfig, CoreAgent
from agentops_agent.memory import ContextManager


def _resp(content: str, prompt_tokens: int = 15) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=10, total_tokens=prompt_tokens + 10),
    )


def _big_write_call(i: int) -> dict[str, Any]:
    args = {"path": f"src/f{i}.css", "content": "x" * 6000}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(args)}}]}


def test_shrink_bulky_keeps_newest_whole_and_old_payloads_short() -> None:
    msgs = [{"role": "system", "content": "s"}]
    for i in range(6):
        msgs.append(_big_write_call(i))
        msgs.append({"role": "tool", "name": "write_file", "tool_call_id": f"c{i}", "content": "ok " + "y" * 4000})
    out = ContextManager.shrink_bulky(msgs, keep_last=2)
    assert len(out) == len(msgs)
    old_args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert "characters omitted" in old_args and "src/f0.css" in old_args and len(old_args) < 400
    assert "characters omitted" in out[2]["content"] and len(out[2]["content"]) < 1700
    assert out[-1]["content"] == msgs[-1]["content"]          # the newest messages stay whole
    assert len(msgs[1]["tool_calls"][0]["function"]["arguments"]) > 6000   # the input list is not changed


def test_estimate_counts_tools_and_learns_from_server_usage() -> None:
    cm = ContextManager(max_context_tokens=16000)
    msgs = [{"role": "system", "content": "a" * 4000}, {"role": "user", "content": "b" * 4000}]
    plain = cm.estimate(msgs)
    cm.set_tools([{"type": "function", "function": {"name": "t", "description": "d" * 8000, "parameters": {}}}])
    assert cm.estimate(msgs) > plain + 1500                    # tool definitions are counted
    base = cm.base_estimate(msgs)
    for _ in range(6):
        cm.calibrate(base, base * 2)                           # the server says it is twice as many tokens
    assert 1.8 < cm.calibration < 2.1
    assert cm.needs_compaction(msgs) == (cm.estimate(msgs) > int(16000 * 0.75))


def test_overflow_error_is_recovered_not_fatal() -> None:
    calls = {"n": 0}

    def completion(**kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("litellm.BadRequestError: OpenAIException - request exceeds the context window: "
                               "prompt (16444 tokens) leaves no room to answer in the context (16384)")
        return _resp("Done after shrinking.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        agent = CoreAgent(AgentConfig(workspace=Path(d), auto_checkpoint=False), profile="core",
                          completion_fn=completion)
        for i in range(5):
            agent.messages.append(_big_write_call(i))
            agent.messages.append({"role": "tool", "name": "write_file", "tool_call_id": f"c{i}", "content": "ok"})
        events: list[Any] = []
        text = agent.run_turn("continue", on_event=events.append)
    assert text == "Done after shrinking."
    assert calls["n"] == 2
    notes = [getattr(e, "message", "") for e in events if type(e).__name__ == "SystemNotice"]
    assert any("larger than the model's context window" in n for n in notes), notes
    assert not any(type(e).__name__ == "AgentError" for e in events)


def test_knowledge_block_does_not_grow_with_every_compaction() -> None:
    from agentops_agent.memory import EXTRACTED_KNOWLEDGE_HEADER
    cm = ContextManager(max_context_tokens=16384)
    cm.calibration = 1.0
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "s"}]
    sizes = []
    for rnd in range(8):
        for i in range(14):
            msgs.append({"role": "user", "content": f"round {rnd} request {i} " + "detail " * 40})
            msgs.append(_big_write_call(rnd * 100 + i))
            msgs.append({"role": "tool", "name": "write_file", "tool_call_id": f"c{rnd * 100 + i}", "content": "ok"})
        msgs, _ = cm.compact(msgs)
        block = [m for m in msgs if str(m.get("content", "")).startswith(EXTRACTED_KNOWLEDGE_HEADER)]
        sizes.append(len(block[0]["content"]))
    limit = max(3000, int(16384 * 4 * 0.15)) + 400
    assert max(sizes) <= limit, sizes
    assert sizes[-1] <= sizes[2] * 1.3 + 500, sizes          # it levels off instead of growing each round


def test_old_oversized_session_is_repacked() -> None:
    from agentops_agent.memory import EXTRACTED_KNOWLEDGE_HEADER
    cm = ContextManager(max_context_tokens=16384)
    huge = EXTRACTED_KNOWLEDGE_HEADER + "\n## Exact User Requirements\n" + "\n".join(
        f"- request number {i} " + "x" * 200 for i in range(200))
    msgs = [{"role": "system", "content": "s"}, {"role": "system", "content": huge}, {"role": "user", "content": "hi"}]
    out, _ = cm.compact(msgs)
    assert len(out[1]["content"]) < len(huge) / 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
