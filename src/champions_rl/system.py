"""Small OS helpers for long unattended runs."""

from __future__ import annotations

import sys


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (no-op elsewhere). It ends
    with the process; a sleep the user starts still happens."""
    if sys.platform != "win32":
        return
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
