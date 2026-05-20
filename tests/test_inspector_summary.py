"""Tests for `ModelOpInspector` and the summary helpers."""

from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch")

from opscope import (
    ModelOpInspector,
    summarize_catalog,
    summarize_directory,
)
from opscope import step_counter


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


def test_inspector_capture_writes_dumps(tmp_path):
    step_counter.reset_for_tests()
    inspector = ModelOpInspector(out_dir=str(tmp_path), mode="both", flush_every=1)
    model = TinyModel().eval()
    with torch.no_grad():
        with inspector.capture():
            _ = model(torch.randn(2, 8))

    assert os.path.exists(tmp_path / "rank0.trace.jsonl")
    assert os.path.exists(tmp_path / "rank0.unique.jsonl")
    # at least one op was recorded
    with open(tmp_path / "rank0.trace.jsonl") as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    assert lines
    assert all("op" in r for r in lines)


def test_inspector_run_and_pipeline(tmp_path):
    step_counter.reset_for_tests()
    inspector = ModelOpInspector(out_dir=str(tmp_path), mode="dedup", flush_every=1)
    model = TinyModel().eval()
    with torch.no_grad():
        inspector.run(model, torch.randn(2, 8))
        inspector.run(model, torch.randn(4, 8))

    catalog = inspector.build_catalog()
    assert catalog["unique_ops"] > 0
    summary = inspector.summary()
    assert summary["totals"]["unique_ops"] == catalog["unique_ops"]
    assert "aten" in summary["categories"]

    gen_dir = tmp_path / "generated"
    written = inspector.generate_tests(str(gen_dir))
    assert written == catalog["unique_ops"]


def test_inspector_reentrant(tmp_path):
    step_counter.reset_for_tests()
    inspector = ModelOpInspector(out_dir=str(tmp_path), mode="trace", flush_every=1)
    model = TinyModel().eval()
    with torch.no_grad():
        with inspector.capture():
            with inspector.capture():
                _ = model(torch.randn(2, 8))
            assert inspector.is_active()
        assert not inspector.is_active()

    with open(tmp_path / "rank0.trace.jsonl") as fh:
        assert sum(1 for _ in fh) > 0


def test_inspector_attach_to_model_class(tmp_path):
    step_counter.reset_for_tests()

    sys_mod = __import__("sys").modules
    fake_name = "opscope_test_fake_model"
    import types

    fake = types.ModuleType(fake_name)
    captured: dict = {}

    class FakeModel:
        def forward(self, x):
            captured["call"] = True
            return x + 1

    fake.FakeModel = FakeModel
    sys_mod[fake_name] = fake

    inspector = ModelOpInspector.attach_to_model_class(
        fake_name, "FakeModel", method="forward", out_dir=str(tmp_path), mode="trace"
    )

    instance = FakeModel()
    _ = instance.forward(torch.randn(3))
    assert captured.get("call") is True

    inspector_again = ModelOpInspector.attach_to_model_class(
        fake_name, "FakeModel", method="forward", out_dir=str(tmp_path), mode="trace"
    )
    assert isinstance(inspector_again, ModelOpInspector)


def test_summarize_directory(tmp_path):
    step_counter.reset_for_tests()
    inspector = ModelOpInspector(out_dir=str(tmp_path), mode="both", flush_every=1)
    with torch.no_grad():
        inspector.run(TinyModel().eval(), torch.randn(2, 8))

    summary = summarize_directory(str(tmp_path))
    assert summary["totals"]["trace_records"] > 0
    assert summary["totals"]["unique_signatures"] > 0
    assert summary["totals"]["unique_ops"] > 0
    assert summary["per_op"], "per_op should not be empty"
    assert all({"op", "category", "calls", "unique_sigs"} <= set(r) for r in summary["per_op"])


def test_plugin_targeted_install_via_env(tmp_path, monkeypatch):
    """`OPSCOPE_TARGET=module:Class` should wrap that class's forward via
    `ModelOpInspector`, not install a global dispatch mode.
    """
    import sys
    import types

    from opscope import plugin

    fake_name = "opscope_test_target_module"
    fake = types.ModuleType(fake_name)

    class TargetModel:
        def forward(self, x):
            return x * 2

    fake.TargetModel = TargetModel
    sys.modules[fake_name] = fake

    monkeypatch.setenv("OPSCOPE_DIR", str(tmp_path))
    monkeypatch.setenv("OPSCOPE_MODE", "trace")
    monkeypatch.setenv("OPSCOPE_TARGET", f"{fake_name}:TargetModel.forward")
    monkeypatch.setenv("OPSCOPE_FLUSH_EVERY", "1")
    step_counter.reset_for_tests()
    plugin.uninstall()
    try:
        plugin.install()
        _ = TargetModel().forward(torch.randn(4))
    finally:
        plugin.uninstall()

    trace = tmp_path / "rank0.trace.jsonl"
    assert trace.exists() and trace.stat().st_size > 0


def _install_fake_framework(name: str, models_modname: str, class_name: str):
    """Build an in-memory fake SGLang/vLLM-style module tree."""
    import sys
    import types

    pkg_names = [name]
    for part in models_modname.split(".")[len(name.split(".")):]:
        pkg_names.append(f"{pkg_names[-1]}.{part}")

    for pn in pkg_names:
        if pn not in sys.modules:
            mod = types.ModuleType(pn)
            mod.__path__ = []  # mark as package
            sys.modules[pn] = mod

    leaf = sys.modules[models_modname]

    class FakeModel:
        called = 0

        def forward(self, x):
            type(self).called += 1
            return x * 2

    setattr(leaf, class_name, FakeModel)
    return FakeModel


def test_inspector_attach_to_sglang_architecture(tmp_path):
    step_counter.reset_for_tests()
    FakeModel = _install_fake_framework(
        "sglang", "sglang.srt.models.fake_dsv2", "FakeDSV2ForCausalLM"
    )

    inspector = ModelOpInspector.attach_to_sglang_architecture(
        "FakeDSV2ForCausalLM",
        out_dir=str(tmp_path),
        mode="trace",
        flush_every=1,
    )
    assert isinstance(inspector, ModelOpInspector)

    instance = FakeModel()
    _ = instance.forward(torch.randn(4))
    assert FakeModel.called >= 1
    assert (tmp_path / "rank0.trace.jsonl").exists()


def test_plugin_targeted_framework_sglang(tmp_path, monkeypatch):
    """`OPSCOPE_FRAMEWORK=sglang` should use the SGLang resolver."""
    from opscope import plugin

    FakeModel = _install_fake_framework(
        "sglang", "sglang.srt.models.fake_qwen", "FakeQwenForCausalLM"
    )

    monkeypatch.setenv("OPSCOPE_DIR", str(tmp_path))
    monkeypatch.setenv("OPSCOPE_MODE", "trace")
    monkeypatch.setenv("OPSCOPE_TARGET", "FakeQwenForCausalLM")
    monkeypatch.setenv("OPSCOPE_FRAMEWORK", "sglang")
    monkeypatch.setenv("OPSCOPE_FLUSH_EVERY", "1")
    step_counter.reset_for_tests()
    plugin.uninstall()
    try:
        plugin.install()
        _ = FakeModel().forward(torch.randn(4))
    finally:
        plugin.uninstall()
    assert (tmp_path / "rank0.trace.jsonl").stat().st_size > 0


def test_autoload_installs_from_env(tmp_path, monkeypatch):
    import importlib
    import sys

    FakeModel = _install_fake_framework(
        "sglang", "sglang.srt.models.fake_llama", "FakeLlamaForCausalLM"
    )

    monkeypatch.setenv("OPSCOPE_DIR", str(tmp_path))
    monkeypatch.setenv("OPSCOPE_MODE", "trace")
    monkeypatch.setenv("OPSCOPE_TARGET", "FakeLlamaForCausalLM")
    monkeypatch.setenv("OPSCOPE_FRAMEWORK", "sglang")
    monkeypatch.setenv("OPSCOPE_FLUSH_EVERY", "1")
    step_counter.reset_for_tests()

    sys.modules.pop("opscope.autoload", None)
    from opscope import plugin

    plugin.uninstall()
    try:
        autoload = importlib.import_module("opscope.autoload")
        _ = FakeModel().forward(torch.randn(4))
    finally:
        plugin.uninstall()
        sys.modules.pop("opscope.autoload", None)

    assert autoload._installed is True
    assert (tmp_path / "rank0.trace.jsonl").stat().st_size > 0


def test_attach_to_architecture_auto_falls_back_to_sglang(tmp_path):
    step_counter.reset_for_tests()
    FakeModel = _install_fake_framework(
        "sglang", "sglang.srt.models.fake_gpt", "FakeGptForCausalLM"
    )
    inspector = ModelOpInspector.attach_to_architecture(
        "FakeGptForCausalLM",
        framework="auto",
        out_dir=str(tmp_path),
        mode="trace",
        flush_every=1,
    )
    instance = FakeModel()
    _ = instance.forward(torch.randn(4))
    assert (tmp_path / "rank0.trace.jsonl").stat().st_size > 0


def test_summarize_catalog_matches_directory(tmp_path):
    step_counter.reset_for_tests()
    inspector = ModelOpInspector(out_dir=str(tmp_path), mode="dedup", flush_every=1)
    with torch.no_grad():
        inspector.run(TinyModel().eval(), torch.randn(2, 8))

    catalog = inspector.build_catalog()
    summary = summarize_catalog(catalog)
    assert summary["totals"]["unique_ops"] == len(catalog["ops"])
