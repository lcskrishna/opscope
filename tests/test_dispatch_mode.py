"""End-to-end tests for the dumper using a tiny `nn.Module`.

We push `ShapeDumpMode` for the duration of a forward pass, then read
the per-rank JSONL files back to verify:

* every aten op the model invokes is captured,
* dedup mode collapses repeated identical signatures, and
* the merge + gen_tests CLIs produce a valid catalog and tests dir.
"""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")

from opscope import step_counter
from opscope.config import Config
from opscope.dispatch_mode import ShapeDumpMode
from opscope.merge import merge_directory
from opscope.gen_tests import generate
from opscope.signature import call_signature, describe_value


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin1 = torch.nn.Linear(8, 16)
        self.lin2 = torch.nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lin1(x)
        x = torch.nn.functional.gelu(x)
        x = self.lin2(x)
        return x


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_describe_value_tensor():
    t = torch.randn(2, 3, dtype=torch.float16)
    desc = describe_value(t)
    assert desc["k"] == "tensor"
    assert desc["shape"] == [2, 3]
    assert desc["dtype"] == "f16"
    assert desc["device"] == "cpu"


def test_call_signature_dedups_same_shapes():
    a = torch.randn(4, 4)
    b = torch.randn(4, 4)
    sig_a = call_signature("aten.mm.default", (a, a), {})
    sig_b = call_signature("aten.mm.default", (b, b), {})
    assert sig_a == sig_b


def test_dispatch_mode_passes_higher_order_operator(tmp_path):
    """Regression: vLLM with torch.compile triggers HigherOrderOperator
    (auto_functionalized) inside Inductor's pattern matcher. Our mode must
    forward HOPs without raising NotImplementedError.
    """
    auto_functionalized = pytest.importorskip(
        "torch._higher_order_ops.auto_functionalize"
    ).auto_functionalized

    lib = torch.library.Library("opscope_test", "DEF")
    lib.define("inc_(Tensor(a!) x) -> ()")

    def inc_impl(x: torch.Tensor) -> None:
        x.add_(1.0)

    lib.impl("inc_", inc_impl, "CPU")
    op = torch.ops.opscope_test.inc_.default

    step_counter.reset_for_tests()
    cfg = Config(enabled=True, out_dir=str(tmp_path), mode="trace", flush_every=1)
    mode = ShapeDumpMode(cfg)
    x = torch.zeros(4)
    try:
        with mode:
            auto_functionalized(op, x=x)
    finally:
        mode.close()
        del lib


def test_dispatch_mode_captures_forward(tmp_path):
    step_counter.reset_for_tests()
    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="both",
        skip_warmup_steps=0,
        flush_every=1,
        record_strides=False,
    )
    mode = ShapeDumpMode(cfg)
    model = TinyModel().eval()
    x = torch.randn(2, 8)

    with torch.no_grad():
        with mode:
            _ = model(x)
            _ = model(x)
    mode.close()

    trace = _read_jsonl(os.path.join(str(tmp_path), "rank0.trace.jsonl"))
    unique = _read_jsonl(os.path.join(str(tmp_path), "rank0.unique.jsonl"))

    assert len(trace) > 0, "trace must contain at least one op call"
    assert len(unique) > 0, "unique must contain at least one op call"
    assert len(unique) < len(trace), "running the model twice should dedup"

    ops = {r["op"] for r in trace}
    assert any("mm" in op or "addmm" in op or "linear" in op for op in ops), (
        f"expected a matmul-flavored op in trace, got {sorted(ops)[:20]}"
    )

    for record in trace:
        assert "op" in record and isinstance(record["op"], str)
        assert "args" in record and isinstance(record["args"], list)
        assert "rank" in record


def test_merge_and_gen_tests_pipeline(tmp_path):
    step_counter.reset_for_tests()
    cfg = Config(
        enabled=True,
        out_dir=str(tmp_path),
        mode="dedup",
        skip_warmup_steps=0,
        flush_every=1,
        record_strides=False,
    )
    mode = ShapeDumpMode(cfg)
    model = TinyModel().eval()

    with torch.no_grad():
        with mode:
            _ = model(torch.randn(2, 8))
            _ = model(torch.randn(4, 8))
    mode.close()

    catalog = merge_directory(str(tmp_path), source="unique")
    assert catalog["unique_ops"] > 0
    assert catalog["unique_signatures"] >= catalog["unique_ops"]

    catalog_path = tmp_path / "catalog.json"
    with open(catalog_path, "w", encoding="utf-8") as fh:
        json.dump(catalog, fh)

    out_dir = tmp_path / "generated"
    written = generate(str(catalog_path), str(out_dir))
    assert written == catalog["unique_ops"]
    assert (out_dir / "_helpers.py").exists()
    assert (out_dir / "conftest.py").exists()
    assert not (out_dir / "__init__.py").exists(), (
        "hyphen-friendly mode shouldn't write __init__.py"
    )
    test_files = [p for p in os.listdir(out_dir) if p.startswith("test_")]
    assert len(test_files) == written

    # Every generated test must be a valid module: compile + import the file
    # in a fresh namespace from a directory whose name has hyphens (matches
    # the user's `op-dumps-example/generated-tests/` layout).
    import importlib.util
    import shutil

    hyphen_dir = tmp_path / "hyphen-named-tests"
    shutil.copytree(out_dir, hyphen_dir)
    for fname in os.listdir(hyphen_dir):
        if not fname.startswith("test_") or not fname.endswith(".py"):
            continue
        path = hyphen_dir / fname
        spec = importlib.util.spec_from_file_location(
            "_gen_check_" + fname[:-3], path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert hasattr(module, "SIGS")
