"""Environment-driven configuration for opscope.

All settings are read once at plugin install time from environment variables.
Anything not specified falls back to a sensible default.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional


_MODE_TRACE = "trace"
_MODE_DEDUP = "dedup"
_MODE_BOTH = "both"
_VALID_MODES = {_MODE_TRACE, _MODE_DEDUP, _MODE_BOTH}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_optional_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _env_regex(name: str) -> Optional[re.Pattern]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return re.compile(raw)
    except re.error:
        return None


def _env_rank_set(name: str) -> Optional[set[int]]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    out: set[int] = set()
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            out.add(int(chunk))
        except ValueError:
            continue
    return out or None


@dataclass
class Config:
    """All runtime settings for the dumper."""

    enabled: bool = True
    out_dir: str = ""
    mode: str = _MODE_BOTH
    skip_warmup_steps: int = 0
    max_calls: Optional[int] = None
    op_allowlist: Optional[re.Pattern] = None
    op_denylist: Optional[re.Pattern] = None
    capture_ranks: Optional[set[int]] = None
    capture_callsite: bool = False
    flush_every: int = 256
    record_strides: bool = True
    record_outputs: bool = True

    capture_triton: bool = True

    rank: int = 0
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S"))

    @property
    def writes_trace(self) -> bool:
        return self.mode in (_MODE_TRACE, _MODE_BOTH)

    @property
    def writes_unique(self) -> bool:
        return self.mode in (_MODE_DEDUP, _MODE_BOTH)


def _detect_rank() -> int:
    for key in ("LOCAL_RANK", "RANK", "VLLM_DP_RANK", "OMPI_COMM_WORLD_RANK"):
        raw = os.environ.get(key)
        if raw is None or raw == "":
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return 0


def load_config_from_env() -> Config:
    """Construct a `Config` from the current process environment."""

    enabled = _env_bool("OPSCOPE_ENABLED", default=True)

    mode = os.environ.get("OPSCOPE_MODE", _MODE_BOTH).strip().lower()
    if mode not in _VALID_MODES:
        mode = _MODE_BOTH

    run_id = os.environ.get("OPSCOPE_RUN_ID") or time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.environ.get("OPSCOPE_DIR") or f"/tmp/opscope_dumps/{run_id}"

    return Config(
        enabled=enabled,
        out_dir=out_dir,
        mode=mode,
        skip_warmup_steps=_env_int("OPSCOPE_SKIP_WARMUP_STEPS", 0),
        max_calls=_env_optional_int("OPSCOPE_MAX_CALLS"),
        op_allowlist=_env_regex("OPSCOPE_OP_ALLOWLIST"),
        op_denylist=_env_regex("OPSCOPE_OP_DENYLIST"),
        capture_ranks=_env_rank_set("OPSCOPE_RANKS"),
        capture_callsite=_env_bool("OPSCOPE_CALLSITE", default=False),
        flush_every=_env_int("OPSCOPE_FLUSH_EVERY", 256),
        record_strides=_env_bool("OPSCOPE_RECORD_STRIDES", default=True),
        record_outputs=_env_bool("OPSCOPE_RECORD_OUTPUTS", default=True),
        capture_triton=_env_bool("OPSCOPE_CAPTURE_TRITON", default=True),
        rank=_detect_rank(),
        run_id=run_id,
    )


def should_capture_rank(cfg: Config) -> bool:
    if cfg.capture_ranks is None:
        return True
    return cfg.rank in cfg.capture_ranks
