"""Per-rank, thread-safe, buffered JSONL writer.

vLLM with TP=N spawns N worker processes. Each process gets its own writer
instance and its own `rankR.<mode>.jsonl` file, so processes never contend
for the same file handle. Within a process, multiple dispatcher threads
(possible under `--async-scheduling`) share one writer via a lock.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
from typing import Any, Optional

from opscope.config import Config


class RankWriter:
    """Buffered JSONL writer for a single (rank, file_kind) tuple."""

    def __init__(self, path: str, flush_every: int = 256) -> None:
        self.path = path
        self._buffer: list[str] = []
        self._flush_every = max(1, flush_every)
        self._lock = threading.Lock()
        self._closed = False
        self._fh: Optional[Any] = None

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fh = open(path, "a", buffering=1024 * 1024, encoding="utf-8")

    def write_record(self, record: dict) -> None:
        if self._closed:
            return
        line = json.dumps(record, separators=(",", ":"), default=_json_default)
        with self._lock:
            self._buffer.append(line)
            if len(self._buffer) >= self._flush_every:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._flush_locked()
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None
            self._closed = True

    def _flush_locked(self) -> None:
        if not self._buffer or self._fh is None:
            return
        self._fh.write("\n".join(self._buffer))
        self._fh.write("\n")
        self._fh.flush()
        self._buffer.clear()


class DumperWriter:
    """Owns the trace and/or unique writers for the current process."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.trace: Optional[RankWriter] = None
        self.unique: Optional[RankWriter] = None

        if cfg.writes_trace:
            self.trace = RankWriter(
                os.path.join(cfg.out_dir, f"rank{cfg.rank}.trace.jsonl"),
                flush_every=cfg.flush_every,
            )
        if cfg.writes_unique:
            self.unique = RankWriter(
                os.path.join(cfg.out_dir, f"rank{cfg.rank}.unique.jsonl"),
                flush_every=cfg.flush_every,
            )

        atexit.register(self.close)

    def write_trace(self, record: dict) -> None:
        if self.trace is not None:
            self.trace.write_record(record)

    def write_unique(self, record: dict) -> None:
        if self.unique is not None:
            self.unique.write_record(record)

    def close(self) -> None:
        if self.trace is not None:
            self.trace.close()
        if self.unique is not None:
            self.unique.close()


def _json_default(obj: Any) -> Any:
    """Last-resort serializer for record values we did not normalize."""
    try:
        return str(obj)
    except Exception:
        return repr(obj)
