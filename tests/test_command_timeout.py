"""run_bounded: a command that starts a long-lived child (like a dev server) is killed on time, with its children."""
from __future__ import annotations

import sys
import tempfile
import time

from agentops_agent.tools import run_bounded

PY = sys.executable.replace("\\", "/")


def test_server_like_command_is_killed_on_time() -> None:
    cmd = f'"{PY}" -c "import time; print(\'up\', flush=True); time.sleep(300)"'
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        rc, out, err, status = run_bounded(cmd, cwd=d, env=None, timeout=3)
    assert status == "timeout" and time.monotonic() - t0 < 15
    assert "up" in out                       # partial output is kept


def test_cancel_and_normal_exit() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        t0 = time.monotonic()
        _, _, _, st = run_bounded(f'"{PY}" -c "import time; time.sleep(300)"', cwd=d, env=None, timeout=60,
                                  cancel_check=lambda: time.monotonic() - t0 > 1)
        assert st == "cancelled"
        rc, out, _, st = run_bounded(f'"{PY}" -c "print(5)"', cwd=d, env=None, timeout=20)
        assert (rc, st, out.strip()) == (0, "done", "5")


if __name__ == "__main__":
    test_server_like_command_is_killed_on_time(); print("PASS 1")
    test_cancel_and_normal_exit(); print("PASS 2")
