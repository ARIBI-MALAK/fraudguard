"""PID-aware exclusive file locks for batch/evaluation (D5.9).

A lock belonging to a living process is never removed. ``force=true`` may
clear a lock only when the recorded PID is confirmed dead.

On Windows, liveness uses ``OpenProcess`` (``os.kill(pid, 0)`` can hang on
some invalid PIDs). If the OS cannot tell, the owner is treated as alive.
"""

from __future__ import annotations

import os
from pathlib import Path


def process_is_alive(pid: int) -> bool | None:
    """Return True if the PID exists, False if dead, None if unknown."""
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_process_is_alive(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None


def _windows_process_is_alive(pid: int) -> bool | None:
    import ctypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    ERROR_ACCESS_DENIED = 5
    ERROR_INVALID_PARAMETER = 87
    handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    err = int(ctypes.windll.kernel32.GetLastError())
    if err == ERROR_ACCESS_DENIED:
        return True
    if err == ERROR_INVALID_PARAMETER:
        return False
    return None


def parse_lock_pid(lock_path: Path) -> int | None:
    if not lock_path.is_file():
        return None
    try:
        text = lock_path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("pid="):
            try:
                return int(line.split("=", 1)[1].strip())
            except ValueError:
                return None
    return None


def write_owner_lock(lock_path: Path, dataset_id: str) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(lock_path), flags)
    except FileExistsError:
        raise
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{dataset_id}\npid={os.getpid()}\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def release_owner_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def lock_held_by_live_process(lock_path: Path) -> bool:
    """True when a lock exists and must not be stolen (live or unknown owner)."""
    if not lock_path.is_file():
        return False
    pid = parse_lock_pid(lock_path)
    if pid is None:
        return True
    alive = process_is_alive(pid)
    if alive is True:
        return True
    if alive is None:
        return True
    return False


def can_clear_lock(*, force: bool, lock_path: Path) -> bool:
    """Whether ``force`` may remove this lock. Never true for a live owner."""
    if not lock_path.is_file():
        return True
    if not force:
        return False
    if lock_held_by_live_process(lock_path):
        return False
    return True
