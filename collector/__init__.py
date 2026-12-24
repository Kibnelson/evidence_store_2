"""Best-effort per-process capture onto a bounded background queue."""

import atexit
import json
import os
import queue
import socket
import sys
import threading
import time
import uuid
from multiprocessing.util import Finalize
from pathlib import Path

from schema import STREAMS

_writer = None
_lock = threading.Lock()
_disabled = False


def _after_fork():
    global _writer, _lock, _disabled
    _writer = None
    _lock = threading.Lock()
    _disabled = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _write_health(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Writer:
    def __init__(self, raw, role, worker, capacity):
        if not raw.is_absolute() or not (raw / "manifest.json").is_file():
            raise ValueError("KVTRACE_DIR must name an initialized absolute raw directory")
        if capacity < 1:
            raise ValueError("KVTRACE_QUEUE_SIZE must be positive")
        self.pid = os.getpid()
        self.src = f"{self.pid}-{uuid.uuid4().hex}"
        self.role = role
        self.worker = worker
        self.start_ns = time.monotonic_ns()
        self.directory = raw / "streams" / self.src
        self.directory.mkdir(parents=True, mode=0o700)
        self.health = raw / "health" / f"{self.src}.json"
        self.queue = queue.Queue(maxsize=capacity)
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.seq = 0
        self.written = 0
        self.dropped = 0
        self.write_errors = 0
        self._snapshot(closed=False)
        self.thread = threading.Thread(target=self._write, name="kvtrace-writer", daemon=True)
        self.thread.start()

    def _snapshot(self, *, closed):
        _write_health(self.health, {
            "src": self.src,
            "host": socket.gethostname(),
            "role": self.role,
            "worker": self.worker,
            "pid": self.pid,
            "clock": "host_monotonic",
            "start_ns": self.start_ns,
            "seq": self.seq,
            "written": self.written,
            "dropped": self.dropped,
            "write_errors": self.write_errors,
            "closed": closed,
        })

    def emit(self, event, stream, payload):
        with self.lock:
            if self.stopping.is_set():
                return False
            self.seq += 1
            record = {**payload, "src": self.src, "seq": self.seq,
                      "ns": time.monotonic_ns(), "event": event}
            try:
                self.queue.put_nowait((stream, record))
                return True
            except queue.Full:
                self.dropped += 1
                return False

    def _write(self):
        files = {}
        try:
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    stream, record = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    line = json.dumps(record, allow_nan=False, separators=(",", ":"))
                    if stream not in files:
                        files[stream] = (self.directory / f"{stream}.jsonl").open(
                            "a", encoding="utf-8", buffering=1)
                    files[stream].write(line + "\n")
                    self.written += 1
                except (OSError, ValueError, TypeError):
                    self.write_errors += 1
        finally:
            for handle in files.values():
                try:
                    handle.close()
                except OSError:
                    self.write_errors += 1
            try:
                self._snapshot(closed=True)
            except OSError:
                # The initial open health record still makes this incomplete.
                pass

    def close(self):
        with self.lock:
            self.stopping.set()
        self.thread.join(timeout=10)


def start():
    """Register the current process once, outside the timed request path."""
    global _writer, _disabled
    directory = os.environ.get("KVTRACE_DIR")
    if not directory or _disabled:
        return None
    with _lock:
        if _disabled:
            return None
        if _writer is None:
            try:
                _writer = Writer(
                    Path(directory), os.environ.get("KVTRACE_ROLE", "unknown"),
                    os.environ.get("KVTRACE_WORKER"),
                    int(os.environ.get("KVTRACE_QUEUE_SIZE", "8192")),
                )
                Finalize(None, _writer.close, exitpriority=20)
            except (OSError, ValueError) as error:
                _disabled = True
                print(f"KV tracing writer unavailable: {error}", file=sys.stderr)
        return _writer


def emit(event, *, stream="events", **payload):
    """Queue an observation. Callers supply detached JSON-compatible values."""
    if stream not in STREAMS or not isinstance(event, str) or not event:
        return False
    writer = _writer or start()
    return writer.emit(event, stream, payload) if writer else False


def close():
    """Finish this process's writer if present."""
    writer = _writer
    if writer is not None:
        writer.close()


atexit.register(close)
