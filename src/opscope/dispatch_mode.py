"""`ShapeDumpMode` — a `TorchDispatchMode` that records every op call.

The mode sits below autograd, so it sees every dispatcher call (both aten
primitives and any custom op registered through `torch.library`, which is
how vLLM exposes `torch.ops._C`, `_rocm_C`, `vllm`, and `aiter`).

For each call we record:

* op qualified name
* every positional / keyword argument's shape/dtype/device (tensors) or
  literal value (scalars/lists/dicts)
* outputs' shape/dtype/device
* TP rank, forward step, timestamp, optional callsite

The mode itself contains no I/O; it delegates to a `DumperWriter` so the
writer's thread-safety and lifecycle are isolated.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Optional

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from opscope import step_counter, triton_hook
from opscope.config import Config, should_capture_rank
from opscope.signature import (
    call_signature,
    describe_outputs,
    describe_value,
    op_qualname,
)
from opscope.writer import DumperWriter

_logger = logging.getLogger(__name__)


class ShapeDumpMode(TorchDispatchMode):
    """Dispatcher hook that records op-call metadata."""

    # Required so torch routes HigherOrderOperator calls (auto_functionalized,
    # cond, while_loop, ...) through `__torch_dispatch__`. Without this flag,
    # torch raises NotImplementedError the first time a HOP shows up - which
    # happens, for example, inside Inductor's pattern matcher during compile.
    supports_higher_order_operators = True

    def __init__(self, cfg: Config, writer: Optional[DumperWriter] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.writer = writer if writer is not None else DumperWriter(cfg)
        self._call_count = 0
        self._call_count_lock = threading.Lock()
        self._seen_signatures: set = set()
        self._seen_lock = threading.Lock()
        self._capture_active = should_capture_rank(cfg)
        self._triton_installed: bool = False

    def __enter__(self):
        out = super().__enter__()
        if self.cfg.capture_triton and self._capture_active:
            self._triton_installed = triton_hook.install_triton_hook(
                self.cfg, self.writer
            )
        return out

    def __exit__(self, *exc_info):
        if self._triton_installed:
            triton_hook.uninstall_triton_hook()
            self._triton_installed = False
        return super().__exit__(*exc_info)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        if _is_higher_order_operator(func):
            # HOPs wrap subgraphs that we don't try to introspect here.
            # Forward unconditionally; any regular ops invoked inside the
            # HOP's traced subgraph will still flow back through this mode.
            return func(*args, **kwargs)

        if not (self.cfg.enabled and self._capture_active):
            return func(*args, **kwargs)

        try:
            out = func(*args, **kwargs)
        except Exception:
            raise

        try:
            self._maybe_record(func, args, kwargs, out)
        except Exception as e:
            _logger.debug("opscope record failed for %s: %s", func, e)
        return out

    def _maybe_record(self, func, args, kwargs, out) -> None:
        step = step_counter.get_step()
        if step < self.cfg.skip_warmup_steps:
            return

        op_name = op_qualname(func)

        if self.cfg.op_denylist is not None and self.cfg.op_denylist.search(op_name):
            return
        if self.cfg.op_allowlist is not None and not self.cfg.op_allowlist.search(op_name):
            return

        if self.cfg.max_calls is not None:
            with self._call_count_lock:
                if self._call_count >= self.cfg.max_calls:
                    return
                self._call_count += 1

        record = self._build_record(op_name, args, kwargs, out, step)

        if self.cfg.writes_trace:
            self.writer.write_trace(record)

        if self.cfg.writes_unique:
            sig = call_signature(op_name, args, kwargs)
            try:
                hash(sig)
            except TypeError:
                sig = repr(sig)
            with self._seen_lock:
                if sig in self._seen_signatures:
                    return
                self._seen_signatures.add(sig)
            self.writer.write_unique(record)

    def _build_record(
        self,
        op_name: str,
        args: tuple,
        kwargs: dict,
        out: Any,
        step: int,
    ) -> dict:
        # Field order is chosen for human readability when tailing/grepping
        # JSONL: identity (`op`) first, then the call data (`args`/`kwargs`/
        # `outputs`), then context (`rank`/`step`), and finally the
        # timestamp. JSON parsers don't care about key order, so this is
        # purely a UX choice for log readers.
        record: dict = {
            "op": op_name,
            "args": [
                describe_value(a, record_strides=self.cfg.record_strides) for a in args
            ],
            "kwargs": {
                str(k): describe_value(v, record_strides=self.cfg.record_strides)
                for k, v in kwargs.items()
            },
        }

        if self.cfg.record_outputs:
            try:
                record["outputs"] = describe_outputs(
                    out, record_strides=self.cfg.record_strides
                )
            except Exception:
                record["outputs"] = []

        record["rank"] = self.cfg.rank
        record["step"] = step
        record["ts"] = time.time()

        if self.cfg.capture_callsite:
            record["callsite"] = _find_user_callsite()

        return record

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


def _is_higher_order_operator(func: Any) -> bool:
    """True if `func` is a `torch._ops.HigherOrderOperator`."""
    try:
        from torch._ops import HigherOrderOperator

        return isinstance(func, HigherOrderOperator)
    except Exception:
        return False


_VLLM_FRAME_HINT = "/vllm/"
_DUMPER_FRAME_HINT = "/opscope/"


def _find_user_callsite() -> Optional[str]:
    """Return the first non-dumper, non-torch-internal frame as 'path:lineno'."""
    frame = sys._getframe(1)
    skipped = 0
    while frame is not None and skipped < 64:
        filename = frame.f_code.co_filename
        if (
            _DUMPER_FRAME_HINT not in filename
            and "torch/utils/_python_dispatch" not in filename
            and "torch/overrides" not in filename
        ):
            return f"{filename}:{frame.f_lineno}"
        frame = frame.f_back
        skipped += 1
    return None


__all__ = ["ShapeDumpMode"]
