"""Triton kernel launch capture.

Triton kernels go around the PyTorch dispatcher entirely — every
`my_kernel[grid](*args, **kwargs)` invocation lowers to a direct
`JITFunction.run(...)` call which jumps straight into the C launcher.
That means `TorchDispatchMode` (which is how the rest of opscope works)
will never see them.

This module fills the gap with a single class-level monkey-patch of
`triton.runtime.jit.JITFunction.run`. Because every variant of
`kernel[grid](*args)`, `kernel.run(...)`, and `kernel.warmup(...)`
funnels through `run`, one patch catches every launch in the process —
no per-kernel registration needed.

What we record per launch:

* `op`           - ``triton::<kernel_name>``
* `kind`         - ``"triton"`` (lets merge/summary/gen_tests split paths)
* `args`/`kwargs` — shape/dtype/device for tensors, value for scalars and
  `tl.constexpr`s.
* `grid`         - resolved to a 3-tuple of ints
* `meta`         - ``{"num_warps", "num_stages", "src"}`` pulled from the
  decorator + the original Python source location.

Per-launch dedup uses ``(kernel_name, arg_signature, sorted(kwargs))``;
strides are excluded from the dedup key (same convention as dispatcher
ops) so contiguous and non-contiguous launches collapse together.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from opscope import step_counter
from opscope.config import Config, should_capture_rank
from opscope.signature import arg_signature, describe_value
from opscope.writer import DumperWriter

_logger = logging.getLogger(__name__)

_installed: bool = False
_original_run = None
_recorder: Optional["TritonRecorder"] = None


def install_triton_hook(cfg: Config, writer: DumperWriter) -> bool:
    """Patch `triton.runtime.jit.JITFunction.run`. Returns True iff installed.

    Best-effort: returns False (and logs at INFO) when triton isn't
    importable or when `cfg.capture_triton` is False.
    """
    global _installed, _original_run, _recorder

    if _installed:
        return True
    if not getattr(cfg, "capture_triton", True):
        return False

    try:
        from triton.runtime.jit import JITFunction
    except Exception as e:
        _logger.info("opscope: triton not importable (%s); skipping triton hook", e)
        return False

    if not hasattr(JITFunction, "run"):
        _logger.info("opscope: JITFunction has no `run` method; skipping triton hook")
        return False

    _recorder = TritonRecorder(cfg, writer)
    _original_run = JITFunction.run

    def _opscope_run(self, *args, grid=None, warmup=False, **kwargs):
        try:
            _recorder.record(self, args, kwargs, grid=grid, warmup=warmup)
        except Exception as e:
            _logger.debug("opscope: triton record failed: %s", e)
        return _original_run(self, *args, grid=grid, warmup=warmup, **kwargs)

    _opscope_run.__opscope_triton_hook__ = True  # type: ignore[attr-defined]
    JITFunction.run = _opscope_run  # type: ignore[assignment]
    _installed = True
    _logger.info(
        "opscope: triton hook installed (kernel launches will be recorded "
        "as `triton::<name>` with kind=triton)"
    )
    return True


def uninstall_triton_hook() -> None:
    """Restore the original `JITFunction.run`. Safe to call when not installed."""
    global _installed, _original_run, _recorder

    if not _installed:
        return
    try:
        from triton.runtime.jit import JITFunction

        if _original_run is not None:
            JITFunction.run = _original_run  # type: ignore[assignment]
    except Exception:
        pass
    _installed = False
    _original_run = None
    _recorder = None


def is_installed() -> bool:
    return _installed


class TritonRecorder:
    """Encapsulates the per-launch recording logic."""

    def __init__(self, cfg: Config, writer: DumperWriter) -> None:
        self.cfg = cfg
        self.writer = writer
        self._call_count = 0
        self._call_count_lock = threading.Lock()
        self._seen_signatures: set = set()
        self._seen_lock = threading.Lock()
        self._capture_active = should_capture_rank(cfg)

    def record(
        self,
        jit_fn: Any,
        args: tuple,
        kwargs: dict,
        *,
        grid: Any,
        warmup: bool,
    ) -> None:
        if not (self.cfg.enabled and self._capture_active):
            return
        if warmup:
            # warmup runs do JIT pre-compile only - no real launch.
            return

        step = step_counter.get_step()
        if step < self.cfg.skip_warmup_steps:
            return

        kernel_name = _kernel_name(jit_fn)
        op_name = f"triton::{kernel_name}"

        if self.cfg.op_denylist is not None and self.cfg.op_denylist.search(op_name):
            return
        if self.cfg.op_allowlist is not None and not self.cfg.op_allowlist.search(op_name):
            return

        if self.cfg.max_calls is not None:
            with self._call_count_lock:
                if self._call_count >= self.cfg.max_calls:
                    return
                self._call_count += 1

        # Field order matches dispatcher records (see ShapeDumpMode._build_record):
        # identity (op, kind) first, then call data (args/kwargs/grid/meta),
        # then context (rank/step), and finally the timestamp.
        record = {
            "op": op_name,
            "kind": "triton",
            "args": [
                describe_value(a, record_strides=self.cfg.record_strides)
                for a in args
            ],
            "kwargs": {
                str(k): describe_value(v, record_strides=self.cfg.record_strides)
                for k, v in kwargs.items()
            },
            "grid": _describe_grid(grid),
            "meta": _kernel_meta(jit_fn),
            "rank": self.cfg.rank,
            "step": step,
            "ts": time.time(),
        }

        if self.cfg.writes_trace:
            self.writer.write_trace(record)

        if self.cfg.writes_unique:
            sig = _triton_signature(op_name, args, kwargs)
            try:
                hash(sig)
            except TypeError:
                sig = repr(sig)
            with self._seen_lock:
                if sig in self._seen_signatures:
                    return
                self._seen_signatures.add(sig)
            self.writer.write_unique(record)


def _kernel_name(jit_fn: Any) -> str:
    for attr_path in (("fn", "__name__"), ("__name__",)):
        target = jit_fn
        ok = True
        for attr in attr_path:
            target = getattr(target, attr, None)
            if target is None:
                ok = False
                break
        if ok and isinstance(target, str) and target:
            return target
    return type(jit_fn).__name__


def _describe_grid(grid: Any) -> Any:
    if grid is None:
        return None
    if callable(grid):
        return {"k": "callable", "repr": _safe_repr(grid)}
    if isinstance(grid, int):
        return [int(grid), 1, 1]
    if isinstance(grid, (list, tuple)):
        out = [int(g) if isinstance(g, int) else _safe_repr(g) for g in grid]
        # canonicalize to length-3 like triton does internally
        while len(out) < 3:
            out.append(1)
        return out
    return {"k": "other", "repr": _safe_repr(grid)}


def _kernel_meta(jit_fn: Any) -> dict:
    meta: dict = {}
    for attr in ("num_warps", "num_stages", "num_ctas", "debug", "noinline"):
        val = getattr(jit_fn, attr, None)
        if val is not None and not callable(val):
            meta[attr] = val
    fn = getattr(jit_fn, "fn", None)
    if fn is not None:
        mod = getattr(fn, "__module__", None)
        if mod:
            meta["module"] = mod
        code = getattr(fn, "__code__", None)
        if code is not None:
            meta["src"] = f"{code.co_filename}:{code.co_firstlineno}"
    return meta


def _triton_signature(op_name: str, args: tuple, kwargs: dict) -> tuple:
    """Signature key for dedup. Mirrors `call_signature` but unwraps
    `tl.constexpr` values so they participate as plain scalars.
    """
    try:
        import triton.language as tl  # type: ignore

        def unwrap(v: Any) -> Any:
            if isinstance(v, tl.constexpr):
                return v.value
            return v
    except Exception:
        def unwrap(v: Any) -> Any:
            return v

    return (
        op_name,
        tuple(arg_signature(unwrap(a)) for a in args),
        tuple(sorted((str(k), arg_signature(unwrap(v))) for k, v in kwargs.items())),
    )


def _safe_repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:
        return f"<unreprable {type(value).__name__}>"
    return text if len(text) <= 200 else text[:200] + "..."


__all__ = [
    "install_triton_hook",
    "uninstall_triton_hook",
    "is_installed",
    "TritonRecorder",
]
