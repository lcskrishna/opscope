"""Normalize ops and arguments into a canonical, JSON-friendly form.

The same module is used twice:

1. `describe_value` produces the per-argument dict written to JSONL.
2. `arg_signature` produces a hashable tuple used for in-process dedup.

A `tensor` argument is represented as a dict with `shape`, `dtype`, `device`
and (optionally) `stride`. A scalar/int/float/bool/None argument is recorded
as its literal value. Sequences are recurse-normalized.
"""

from __future__ import annotations

from typing import Any, Iterable

try:
    import torch
except ImportError:  # pragma: no cover - torch is required at runtime
    torch = None  # type: ignore[assignment]


_DTYPE_SHORT = {
    "torch.float32": "f32",
    "torch.float64": "f64",
    "torch.float16": "f16",
    "torch.bfloat16": "bf16",
    "torch.float8_e4m3fn": "f8e4m3",
    "torch.float8_e5m2": "f8e5m2",
    "torch.int8": "i8",
    "torch.int16": "i16",
    "torch.int32": "i32",
    "torch.int64": "i64",
    "torch.uint8": "u8",
    "torch.bool": "bool",
    "torch.complex64": "c64",
    "torch.complex128": "c128",
}


def short_dtype(dtype: "torch.dtype") -> str:
    name = str(dtype)
    return _DTYPE_SHORT.get(name, name.replace("torch.", ""))


def op_qualname(func: Any) -> str:
    """Best-effort canonical name for an OpOverload / OpOverloadPacket."""
    name = getattr(func, "name", None)
    if callable(name):
        try:
            return name()
        except Exception:
            pass
    if isinstance(name, str) and name:
        return name
    overload = getattr(func, "_overloadname", None)
    packet = getattr(func, "_overloadpacket", None)
    if packet is not None:
        packet_name = getattr(packet, "_qualified_op_name", None) or str(packet)
        if overload:
            return f"{packet_name}.{overload}"
        return str(packet_name)
    return str(func)


def describe_value(value: Any, *, record_strides: bool = True) -> Any:
    """Convert a runtime value into a JSON-serializable description."""
    if torch is not None and isinstance(value, torch.Tensor):
        rec = {
            "k": "tensor",
            "shape": list(value.shape),
            "dtype": short_dtype(value.dtype),
            "device": str(value.device),
        }
        if record_strides:
            try:
                rec["stride"] = list(value.stride())
            except Exception:
                pass
        if value.requires_grad:
            rec["requires_grad"] = True
        return rec
    if torch is not None and isinstance(value, torch.dtype):
        return {"k": "dtype", "value": short_dtype(value)}
    if torch is not None and isinstance(value, torch.device):
        return {"k": "device", "value": str(value)}
    if torch is not None and isinstance(value, torch.memory_format):
        return {"k": "memory_format", "value": str(value)}
    if torch is not None and isinstance(value, torch.layout):
        return {"k": "layout", "value": str(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"k": "scalar", "value": value}
    if isinstance(value, (list, tuple)):
        return {
            "k": "list",
            "items": [describe_value(v, record_strides=record_strides) for v in value],
        }
    if isinstance(value, dict):
        return {
            "k": "dict",
            "items": {
                str(k): describe_value(v, record_strides=record_strides)
                for k, v in value.items()
            },
        }
    return {"k": "other", "type": type(value).__name__, "repr": _safe_repr(value)}


def _safe_repr(value: Any) -> str:
    try:
        text = repr(value)
    except Exception:
        return f"<unreprable {type(value).__name__}>"
    return text if len(text) <= 200 else text[:200] + "..."


def describe_outputs(out: Any, *, record_strides: bool = False) -> list:
    """Flatten the output to a list of tensor descriptions when possible."""
    if torch is not None and isinstance(out, torch.Tensor):
        return [describe_value(out, record_strides=record_strides)]
    if isinstance(out, (list, tuple)):
        flat: list = []
        for v in out:
            flat.extend(describe_outputs(v, record_strides=record_strides))
        return flat
    return [describe_value(out, record_strides=record_strides)]


def arg_signature(value: Any) -> Any:
    """Return a hashable canonical signature for a single argument.

    Tensors collapse to (shape, dtype, device); strides intentionally
    excluded so contiguous and non-contiguous calls dedup together.
    Sequences become tuples; dicts become sorted tuples of items.
    """
    if torch is not None and isinstance(value, torch.Tensor):
        return (
            "T",
            tuple(value.shape),
            short_dtype(value.dtype),
            str(value.device),
        )
    if torch is not None and isinstance(value, torch.dtype):
        return ("dt", short_dtype(value))
    if torch is not None and isinstance(value, torch.device):
        return ("dv", str(value))
    if value is None or isinstance(value, (bool, int, float, str)):
        return ("s", value)
    if isinstance(value, (list, tuple)):
        return ("L", tuple(arg_signature(v) for v in value))
    if isinstance(value, dict):
        return (
            "D",
            tuple(sorted((str(k), arg_signature(v)) for k, v in value.items())),
        )
    return ("o", type(value).__name__)


def call_signature(
    op_name: str,
    args: Iterable[Any],
    kwargs: dict[str, Any],
) -> tuple:
    """Hashable signature for a full op call (used to dedup)."""
    return (
        op_name,
        tuple(arg_signature(a) for a in args),
        tuple(sorted((k, arg_signature(v)) for k, v in kwargs.items())),
    )
