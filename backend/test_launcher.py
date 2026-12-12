"""Integration test for the native-messaging launcher.

Spawns extension/native/launcher.py exactly like Chrome does (4-byte
little-endian length-prefixed JSON on stdin/stdout), asks it to start the
backend, then stops it. The launcher really boots server.py — including model
loading — so this is marked ``integration`` and skipped unless
KAMI_RUN_INTEGRATION=1 is set (see conftest.py).

Run manually:  KAMI_RUN_INTEGRATION=1 python -m pytest test_launcher.py -v
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

import pytest

pytestmark = pytest.mark.integration

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCHER = os.path.abspath(os.path.join(HERE, "..", "extension", "native", "launcher.py"))

START_DEADLINE_S = 240   # first run may load model weights
STOP_DEADLINE_S = 15


def _send(proc, obj):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    proc.stdin.write(struct.pack("<I", len(data)) + data)
    proc.stdin.flush()


def _read(proc, deadline):
    """Read one length-prefixed message, skipping {type:log} lines.

    Returns None on EOF (launcher exited).
    """
    while True:
        assert time.monotonic() < deadline, \
            "timed out waiting for a launcher response"
        header = proc.stdout.read(4)
        if not header:
            return None
        (length,) = struct.unpack("<I", header)
        msg = json.loads(proc.stdout.read(length).decode("utf-8"))
        if msg.get("type") != "log":
            return msg


def test_launcher_starts_and_stops_backend():
    assert os.path.exists(LAUNCHER), f"launcher missing at {LAUNCHER}"

    errfile = tempfile.NamedTemporaryFile(
        "w+", suffix=".log", delete=False, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, LAUNCHER],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errfile,
    )
    try:
        _send(proc, {"type": "start"})
        deadline = time.monotonic() + START_DEADLINE_S
        msg = _read(proc, deadline)
        assert msg is not None, "launcher exited before answering 'start'"
        assert msg["type"] in ("started", "already_up"), \
            f"launcher error: {msg}"
        assert "ws://" in msg.get("wsUrl", ""), f"bad wsUrl: {msg}"

        _send(proc, {"type": "stop"})
        try:
            rc = proc.wait(timeout=STOP_DEADLINE_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            pytest.fail(f"launcher did not exit within {STOP_DEADLINE_S}s of 'stop'")
        assert rc == 0, f"launcher exited with code {rc}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except Exception:
                pass
        errfile.flush()
        errfile.seek(0)
        err = errfile.read()
        errfile.close()
        if err.strip():
            print("\n--- launcher stderr ---\n" + err)
        os.unlink(errfile.name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))