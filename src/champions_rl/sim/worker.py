"""Python handle on one `showdown_tools/sim_worker.js` process.

The worker runs many battles inside one Node process by calling Showdown's `Battle`
class directly. We talk to it with line-delimited JSON: one line out holding a batch of
commands, one line back holding the matching batch of responses. Batching keeps the
pipe round-trips per decision low when a worker hosts many concurrent battles.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, List, Optional, Sequence

import orjson

from champions_rl.config import SHOWDOWN_DIR, SHOWDOWN_TOOLS_DIR

WORKER_SCRIPT = SHOWDOWN_TOOLS_DIR / "sim_worker.js"


class SimWorkerError(RuntimeError):
    pass


class SimWorker:
    """One Node simulator process. Not thread-safe; use one per Python process/thread."""

    def __init__(self, node: str = "node", showdown_dir: Optional[str] = None):
        env = dict(os.environ)
        env["SHOWDOWN_DIR"] = str(showdown_dir or SHOWDOWN_DIR)
        self._proc = subprocess.Popen(
            [node, str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            bufsize=1 << 16,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout

    def request(self, commands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Send a batch of commands and return their responses, in order."""
        if not commands:
            return []
        self.send(commands)
        return self.receive()

    def send(self, commands: Sequence[Dict[str, Any]]) -> None:
        """Queue a batch without waiting. Exactly one receive() must follow each send()."""
        try:
            self._stdin.write(orjson.dumps(list(commands)) + b"\n")
            self._stdin.flush()
        except OSError as err:  # the worker died; report its exit code, not a pipe error
            raise SimWorkerError(f"sim worker exited (code {self._proc.poll()})") from err

    def receive(self) -> List[Dict[str, Any]]:
        line = self._stdout.readline()
        if not line:
            code = self._proc.poll()
            raise SimWorkerError(f"sim worker exited (code {code})")
        replies = orjson.loads(line)
        if isinstance(replies, dict):  # the worker could not parse our line at all
            raise SimWorkerError(replies.get("error", str(replies)))
        for reply in replies:
            if "error" in reply:
                raise SimWorkerError(reply["error"])
        return replies

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._stdin.close()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()

    def __enter__(self) -> "SimWorker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
