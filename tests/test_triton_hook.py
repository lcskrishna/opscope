"""Tests for the Triton kernel-launch capture hook.

Three layers of testing, in order of preference:

1. Real Triton kernel launched on a CUDA/ROCm GPU (the "for real" path).
   Only runs when triton is importable *and* `torch.cuda.is_available()`.
2. Hook installation / uninstallation against the real `JITFunction`
   class (no kernel launch). Verifies idempotency and clean teardown.
3. Pure-Python smoke test that ``OPSCOPE_CAPTURE_TRITON=0`` disables the
   feature, regardless of whether triton is installed.
"""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

from opscope import step_counter, triton_hook
from opscope.config import Config


# ---------- a tiny kernel + its launch wrapper, defined once ----------

@triton.jit
def _opscope_add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(z_ptr + offsets, x + y, mask=mask)


def _launch_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    z = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 128),)
    _opscope_add_kernel[grid](x, y, z, n, BLOCK_SIZE=128)
    return z


# ---------- helpers ----------

def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------- Test 1: real GPU launch end-to-end ----------

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="triton kernel launch needs a CUDA/ROCm device",
)


@requires_gpu
def test_triton_real_kernel_launch_recorded(tmp_path):
    """End-to-end: ShapeDumpMode.__enter__ also installs the triton hook,
    so a real `kernel[grid](...)` launch lands in the JSONL.
    """
    from opscope.dispatch_mode import ShapeDumpMode

    step_counter.reset_for_tests()
    triton_hook.uninstall_triton_hook()

    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="both",
        flush_every=1,
        capture_triton=True,
    )
    mode = ShapeDumpMode(cfg)
    mode.__enter__()
    try:
        x = torch.randn(1024, device="cuda", dtype=torch.float32)
        y = torch.randn(1024, device="cuda", dtype=torch.float32)
        z = _launch_add(x, y)
        torch.cuda.synchronize()
    finally:
        mode.__exit__(None, None, None)
        mode.close()

    trace = _read_jsonl(str(tmp_path / "rank0.trace.jsonl"))
    triton_records = [r for r in trace if r.get("kind") == "triton"]
    assert triton_records, "no triton records captured"

    rec = triton_records[0]
    assert rec["op"] == "triton::_opscope_add_kernel"
    assert rec["kind"] == "triton"
    assert rec["grid"][0] == triton.cdiv(1024, 128)
    assert rec["grid"][1] == 1 and rec["grid"][2] == 1

    tensor_args = [a for a in rec["args"] if isinstance(a, dict) and a.get("k") == "tensor"]
    assert len(tensor_args) >= 3
    assert tensor_args[0]["shape"] == [1024]
    assert tensor_args[0]["dtype"] == "f32"
    assert "cuda" in tensor_args[0]["device"]

    meta = rec.get("meta") or {}
    assert "module" in meta
    assert "src" in meta and ":" in meta["src"]
    assert torch.allclose(z, x + y)


@requires_gpu
def test_triton_dedup_collapses_identical_launches(tmp_path):
    """`mode=dedup` should record only one unique entry across N identical
    launches of the same kernel with same shapes/dtypes/grid/constexprs.
    """
    from opscope.dispatch_mode import ShapeDumpMode

    step_counter.reset_for_tests()
    triton_hook.uninstall_triton_hook()

    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="dedup",
        flush_every=1,
        capture_triton=True,
    )
    mode = ShapeDumpMode(cfg)
    mode.__enter__()
    try:
        for _ in range(7):
            x = torch.randn(1024, device="cuda", dtype=torch.float32)
            y = torch.randn(1024, device="cuda", dtype=torch.float32)
            _launch_add(x, y)
        torch.cuda.synchronize()
    finally:
        mode.__exit__(None, None, None)
        mode.close()

    unique = _read_jsonl(str(tmp_path / "rank0.unique.jsonl"))
    triton_unique = [r for r in unique if r.get("kind") == "triton"]
    assert len(triton_unique) == 1, (
        f"expected 1 deduped triton sig, got {len(triton_unique)}"
    )


# ---------- Test 2: hook install/uninstall idempotency ----------

def test_hook_install_uninstall_idempotent(tmp_path):
    """install -> install -> uninstall -> uninstall must be safe and
    leave `JITFunction.run` exactly as we found it.
    """
    from triton.runtime.jit import JITFunction
    from opscope.writer import DumperWriter

    original = JITFunction.run

    cfg = Config(enabled=True, out_dir=str(tmp_path), mode="trace", flush_every=1)
    writer = DumperWriter(cfg)

    try:
        assert triton_hook.install_triton_hook(cfg, writer) is True
        assert triton_hook.is_installed() is True
        assert triton_hook.install_triton_hook(cfg, writer) is True  # idempotent

        patched = JITFunction.run
        assert getattr(patched, "__opscope_triton_hook__", False) is True
        assert patched is not original

        triton_hook.uninstall_triton_hook()
        triton_hook.uninstall_triton_hook()  # idempotent
        assert triton_hook.is_installed() is False
        assert JITFunction.run is original
    finally:
        if triton_hook.is_installed():
            triton_hook.uninstall_triton_hook()
        writer.close()


def test_hook_respects_capture_triton_false(tmp_path):
    """`Config(capture_triton=False)` makes install_triton_hook a no-op."""
    from triton.runtime.jit import JITFunction
    from opscope.writer import DumperWriter

    original = JITFunction.run

    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="trace",
        flush_every=1,
        capture_triton=False,
    )
    writer = DumperWriter(cfg)
    try:
        assert triton_hook.install_triton_hook(cfg, writer) is False
        assert triton_hook.is_installed() is False
        assert JITFunction.run is original
    finally:
        writer.close()


def test_shape_dump_mode_skips_triton_when_disabled(tmp_path):
    """`ShapeDumpMode.__enter__` must respect `cfg.capture_triton=False`."""
    from triton.runtime.jit import JITFunction
    from opscope.dispatch_mode import ShapeDumpMode

    original = JITFunction.run
    step_counter.reset_for_tests()
    triton_hook.uninstall_triton_hook()

    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="trace",
        flush_every=1,
        capture_triton=False,
    )
    mode = ShapeDumpMode(cfg)
    mode.__enter__()
    try:
        assert JITFunction.run is original
        assert triton_hook.is_installed() is False
    finally:
        mode.__exit__(None, None, None)
        mode.close()


# ---------- Test 3: env-var integration ----------

def test_config_reads_opscope_capture_triton_env(monkeypatch):
    from opscope.config import load_config_from_env

    monkeypatch.setenv("OPSCOPE_CAPTURE_TRITON", "0")
    cfg = load_config_from_env()
    assert cfg.capture_triton is False

    monkeypatch.setenv("OPSCOPE_CAPTURE_TRITON", "1")
    cfg = load_config_from_env()
    assert cfg.capture_triton is True

    monkeypatch.delenv("OPSCOPE_CAPTURE_TRITON")
    cfg = load_config_from_env()
    assert cfg.capture_triton is True  # default


# ---------- Test 4: merge + gen_tests handle triton records ----------

@requires_gpu
def test_merge_and_gen_tests_handles_triton(tmp_path):
    """End-to-end: capture a triton kernel, merge to catalog, generate
    test scaffolding, and verify the triton-specific test template was
    used (imports `_resolve_kernel`, references `grid_tuple`).
    """
    from opscope.dispatch_mode import ShapeDumpMode
    from opscope.merge import merge_directory
    from opscope.gen_tests import generate

    step_counter.reset_for_tests()
    triton_hook.uninstall_triton_hook()

    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()

    cfg = Config(
        enabled=True,
        out_dir=str(dump_dir),
        mode="both",
        flush_every=1,
        capture_triton=True,
    )
    mode = ShapeDumpMode(cfg)
    mode.__enter__()
    try:
        x = torch.randn(512, device="cuda", dtype=torch.float32)
        y = torch.randn(512, device="cuda", dtype=torch.float32)
        _launch_add(x, y)
        torch.cuda.synchronize()
    finally:
        mode.__exit__(None, None, None)
        mode.close()

    catalog = merge_directory(str(dump_dir))
    assert catalog["triton_kernels"] >= 1
    assert catalog["triton_signatures"] >= 1

    triton_entries = [
        op for op in catalog["ops"]
        if op.startswith("triton::")
    ]
    assert triton_entries, f"catalog has no triton ops; ops={list(catalog['ops'])[:5]}"

    catalog_path = tmp_path / "catalog.json"
    with open(catalog_path, "w") as fh:
        json.dump(catalog, fh)
    tests_dir = tmp_path / "generated"
    written = generate(str(catalog_path), str(tests_dir))
    assert written >= 1

    triton_test_files = [
        f for f in os.listdir(tests_dir)
        if f.startswith("test_triton")
    ]
    assert triton_test_files, f"no triton test file generated; files={os.listdir(tests_dir)}"

    test_src = (tests_dir / triton_test_files[0]).read_text()
    assert "_resolve_kernel" in test_src
    assert "grid_tuple" in test_src
    assert "KERNEL_IMPORT" in test_src
