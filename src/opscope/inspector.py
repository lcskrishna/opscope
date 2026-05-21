"""High-level Python API around `ShapeDumpMode`.

`ModelOpInspector` is the recommended way to instrument a model from
Python code -- a notebook, a standalone script, a unit test, or directly
inside a vLLM model file. It hides the plumbing (`Config`, `ShapeDumpMode`,
`DumperWriter`, `merge`, `gen_tests`, `summary`) behind a small surface.

Typical usage::

    from opscope import ModelOpInspector

    inspector = ModelOpInspector(out_dir="/tmp/dumps/run1", mode="dedup")
    with inspector.capture():
        outputs = model(inputs)
    catalog = inspector.build_catalog()
    inspector.generate_tests("tests/generated")
    print(inspector.summary_text())

To wire it up to a specific vLLM model (e.g. DeepSeek-R1) you can either:

* Construct an inspector inside the model file::

      from opscope import ModelOpInspector
      _INSPECTOR = ModelOpInspector.from_env()  # no-op if env disables
      class DeepseekV3ForCausalLM(nn.Module):
          def forward(self, *a, **kw):
              with _INSPECTOR.capture():
                  return self._real_forward(*a, **kw)

* Or, without touching the model file, ask the inspector to wrap it::

      ModelOpInspector.attach_to_model_class(
          "vllm.model_executor.models.deepseek_v2",
          "DeepseekV3ForCausalLM",
          method="forward",
          out_dir="/tmp/dumps/r1",
      )

The class is import-safe: nothing happens at construction time except
remembering config; capture only starts when the context manager is
entered (or the model wrapper is invoked).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterable, Optional

from opscope.config import Config, load_config_from_env
from opscope.dispatch_mode import ShapeDumpMode
from opscope.merge import merge_directory
from opscope.gen_tests import generate as _generate_tests
from opscope.summary import (
    format_text as _summary_format_text,
    summarize_catalog,
    summarize_directory,
)
from opscope.writer import DumperWriter

_logger = logging.getLogger(__name__)


_ATTACH_LOCK = threading.Lock()
_ATTACHED: set[tuple[str, str, str]] = set()


class ModelOpInspector:
    """High-level wrapper around the op dumper for use from Python code."""

    def __init__(
        self,
        out_dir: str,
        *,
        mode: str = "both",
        skip_warmup_steps: int = 0,
        max_calls: Optional[int] = None,
        op_allowlist: Optional[str] = None,
        op_denylist: Optional[str] = None,
        capture_ranks: Optional[Iterable[int]] = None,
        capture_callsite: bool = False,
        record_strides: bool = True,
        record_outputs: bool = True,
        flush_every: int = 256,
        rank: int = 0,
    ) -> None:
        import re

        os.makedirs(out_dir, exist_ok=True)
        self.cfg = Config(
            enabled=True,
            out_dir=out_dir,
            mode=mode,
            skip_warmup_steps=skip_warmup_steps,
            max_calls=max_calls,
            op_allowlist=re.compile(op_allowlist) if op_allowlist else None,
            op_denylist=re.compile(op_denylist) if op_denylist else None,
            capture_ranks=set(capture_ranks) if capture_ranks is not None else None,
            capture_callsite=capture_callsite,
            record_strides=record_strides,
            record_outputs=record_outputs,
            flush_every=flush_every,
            rank=rank,
        )
        self._writer: Optional[DumperWriter] = None
        self._mode: Optional[ShapeDumpMode] = None
        self._active_depth = 0
        self._depth_lock = threading.Lock()

    @classmethod
    def from_env(cls, **overrides: Any) -> "ModelOpInspector":
        """Build an inspector from `OPSCOPE_*` env vars (same as the plugin)."""
        cfg = load_config_from_env()
        kwargs = dict(
            out_dir=cfg.out_dir,
            mode=cfg.mode,
            skip_warmup_steps=cfg.skip_warmup_steps,
            max_calls=cfg.max_calls,
            capture_ranks=cfg.capture_ranks,
            capture_callsite=cfg.capture_callsite,
            record_strides=cfg.record_strides,
            record_outputs=cfg.record_outputs,
            flush_every=cfg.flush_every,
            rank=cfg.rank,
        )
        kwargs.update(overrides)
        inst = cls(**kwargs)
        inst.cfg.enabled = cfg.enabled
        return inst

    @property
    def out_dir(self) -> str:
        return self.cfg.out_dir

    @contextmanager
    def capture(self):
        """Context manager: push `ShapeDumpMode` for the duration of the block.

        Re-entrant within one thread: nested `with inspector.capture()` blocks
        share one underlying mode.
        """
        self._enter()
        try:
            yield self
        finally:
            self._exit()

    def _enter(self) -> None:
        with self._depth_lock:
            if self._active_depth == 0:
                if not self.cfg.enabled:
                    self._active_depth += 1
                    return
                self._writer = DumperWriter(self.cfg)
                self._mode = ShapeDumpMode(self.cfg, writer=self._writer)
                try:
                    self._mode.__enter__()
                except Exception:
                    self._mode = None
                    self._writer.close()
                    self._writer = None
                    raise
            self._active_depth += 1

    def _exit(self) -> None:
        with self._depth_lock:
            self._active_depth -= 1
            if self._active_depth > 0:
                return
            if self._mode is not None:
                try:
                    self._mode.__exit__(None, None, None)
                except Exception:
                    _logger.exception("opscope: failed to exit mode")
                self._mode = None
            if self._writer is not None:
                self._writer.close()
                self._writer = None

    def is_active(self) -> bool:
        return self._active_depth > 0

    def run(self, fn, *args, **kwargs):
        """Convenience: call `fn(*args, **kwargs)` inside `capture()`."""
        with self.capture():
            return fn(*args, **kwargs)

    def build_catalog(self, source: str = "auto") -> dict:
        """Merge per-rank dumps into a single catalog dict."""
        return merge_directory(self.out_dir, source=source)

    def write_catalog(self, path: Optional[str] = None, source: str = "auto") -> str:
        catalog = self.build_catalog(source=source)
        path = path or os.path.join(self.out_dir, "catalog.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(catalog, fh, indent=2)
        return path

    def generate_tests(self, out_dir: str, catalog: Optional[dict] = None) -> int:
        """Generate parametrized pytest skeletons. Returns file count."""
        if catalog is None:
            catalog = self.build_catalog()
        catalog_path = os.path.join(self.out_dir, "_catalog_for_gen.json")
        with open(catalog_path, "w", encoding="utf-8") as fh:
            json.dump(catalog, fh)
        try:
            return _generate_tests(catalog_path, out_dir)
        finally:
            try:
                os.remove(catalog_path)
            except OSError:
                pass

    def summary(self) -> dict:
        """Compute a dashboard-friendly summary of the current dump dir."""
        return summarize_directory(self.out_dir)

    def summary_from_catalog(self, catalog: Optional[dict] = None) -> dict:
        if catalog is None:
            catalog = self.build_catalog()
        return summarize_catalog(catalog)

    def summary_text(self, top_n: int = 20) -> str:
        return _summary_format_text(self.summary(), top_n=top_n)

    @classmethod
    def attach_to_model_class(
        cls,
        module_path: str,
        class_name: str,
        *,
        method: str = "forward",
        out_dir: Optional[str] = None,
        **inspector_kwargs: Any,
    ) -> "ModelOpInspector":
        """Monkey-patch `module_path.class_name.method` to run under capture.

        Idempotent for the same (module, class, method) tuple.
        Returns the `ModelOpInspector` driving the capture so callers can
        flush, build a catalog, or generate tests afterwards.
        """
        if out_dir is None:
            inspector = cls.from_env(**inspector_kwargs)
        else:
            inspector = cls(out_dir=out_dir, **inspector_kwargs)

        key = (module_path, class_name, method)
        with _ATTACH_LOCK:
            if key in _ATTACHED:
                _logger.info("opscope: already attached to %s", key)
                return inspector

            module = importlib.import_module(module_path)
            cls_obj = getattr(module, class_name, None)
            if cls_obj is None:
                raise AttributeError(
                    f"{module_path} has no attribute {class_name!r}"
                )
            original = getattr(cls_obj, method, None)
            if original is None or not callable(original):
                raise AttributeError(
                    f"{module_path}.{class_name} has no callable {method!r}"
                )
            if getattr(original, "_opscope_wrapped", False):
                _ATTACHED.add(key)
                return inspector

            def wrapped(self, *args, **kwargs):
                with inspector.capture():
                    return original(self, *args, **kwargs)

            wrapped._opscope_wrapped = True  # type: ignore[attr-defined]
            wrapped.__wrapped__ = original  # type: ignore[attr-defined]
            try:
                wrapped.__name__ = getattr(original, "__name__", method)
                wrapped.__qualname__ = getattr(original, "__qualname__", method)
                wrapped.__doc__ = getattr(original, "__doc__", None)
            except Exception:
                pass
            setattr(cls_obj, method, wrapped)
            _ATTACHED.add(key)
            _logger.info(
                "opscope: attached inspector (out_dir=%s) to %s.%s.%s",
                inspector.out_dir,
                module_path,
                class_name,
                method,
            )
        return inspector

    @classmethod
    def attach_to_vllm_architecture(
        cls,
        architecture: str,
        *,
        method: str = "forward",
        out_dir: Optional[str] = None,
        **inspector_kwargs: Any,
    ) -> "ModelOpInspector":
        """Resolve a vLLM architecture name (e.g. `DeepseekV3ForCausalLM`)
        through `vllm.model_executor.models.registry` and attach the inspector.
        """
        module_path, class_name = _resolve_vllm_architecture(architecture)
        return cls.attach_to_model_class(
            module_path,
            class_name,
            method=method,
            out_dir=out_dir,
            **inspector_kwargs,
        )

    @classmethod
    def attach_to_sglang_architecture(
        cls,
        architecture: str,
        *,
        method: str = "forward",
        out_dir: Optional[str] = None,
        **inspector_kwargs: Any,
    ) -> "ModelOpInspector":
        """Resolve an SGLang architecture name (e.g. `DeepseekV2ForCausalLM`)
        through `sglang.srt.models` and attach the inspector.
        """
        module_path, class_name = _resolve_sglang_architecture(architecture)
        return cls.attach_to_model_class(
            module_path,
            class_name,
            method=method,
            out_dir=out_dir,
            **inspector_kwargs,
        )

    @classmethod
    def attach_to_atom_architecture(
        cls,
        architecture: str,
        *,
        method: str = "forward",
        out_dir: Optional[str] = None,
        **inspector_kwargs: Any,
    ) -> "ModelOpInspector":
        """Resolve an ATOM architecture name (e.g. `DeepseekV3ForCausalLM`)
        through `atom.plugin.register._ATOM_SUPPORTED_MODELS` and attach the
        inspector. ATOM is the ROCm/AiTer Optimized Model runtime
        (https://github.com/ROCm/ATOM).
        """
        module_path, class_name = _resolve_atom_architecture(architecture)
        return cls.attach_to_model_class(
            module_path,
            class_name,
            method=method,
            out_dir=out_dir,
            **inspector_kwargs,
        )

    @classmethod
    def attach_to_architecture(
        cls,
        architecture: str,
        *,
        framework: str = "auto",
        method: str = "forward",
        out_dir: Optional[str] = None,
        **inspector_kwargs: Any,
    ) -> "ModelOpInspector":
        """Framework-agnostic dispatcher: tries the runtime registries in turn.

        `framework` may be one of ``"auto"``, ``"vllm"``, ``"sglang"``, or
        ``"atom"``. ``"auto"`` probes vLLM, then SGLang, then ATOM, returning
        the first successful attach.
        """
        framework = framework.lower().strip()
        errors: list[Exception] = []

        order: list[str]
        if framework == "vllm":
            order = ["vllm"]
        elif framework == "sglang":
            order = ["sglang"]
        elif framework == "atom":
            order = ["atom"]
        else:
            order = ["vllm", "sglang", "atom"]

        for fw in order:
            try:
                if fw == "vllm":
                    return cls.attach_to_vllm_architecture(
                        architecture,
                        method=method,
                        out_dir=out_dir,
                        **inspector_kwargs,
                    )
                if fw == "sglang":
                    return cls.attach_to_sglang_architecture(
                        architecture,
                        method=method,
                        out_dir=out_dir,
                        **inspector_kwargs,
                    )
                if fw == "atom":
                    return cls.attach_to_atom_architecture(
                        architecture,
                        method=method,
                        out_dir=out_dir,
                        **inspector_kwargs,
                    )
            except Exception as e:
                errors.append(e)
                continue

        raise LookupError(
            f"could not attach to architecture {architecture!r} via any of "
            f"{order} (errors: {'; '.join(str(e) for e in errors)})"
        )


def _resolve_vllm_architecture(architecture: str) -> tuple[str, str]:
    """Look up `(module_path, class_name)` for a vLLM model architecture.

    Tries `vllm.model_executor.models.registry._MODELS` first (the standard
    mapping), then falls back to scanning the models package for a class
    of that name.
    """
    try:
        registry = importlib.import_module(
            "vllm.model_executor.models.registry"
        )
    except Exception as e:
        raise RuntimeError(
            f"could not import vllm.model_executor.models.registry: {e}"
        ) from e

    candidates: list[Any] = []
    for attr in ("_MODELS", "_TEXT_GENERATION_MODELS", "ModelRegistry"):
        candidates.append(getattr(registry, attr, None))

    for cand in candidates:
        if isinstance(cand, dict) and architecture in cand:
            value = cand[architecture]
            module_path, class_name = _parse_registry_value(value, architecture)
            if module_path:
                return module_path, class_name

        get = getattr(cand, "get_model_cls", None) if cand is not None else None
        if callable(get):
            try:
                model_cls = get(architecture)
            except Exception:
                continue
            mod = getattr(model_cls, "__module__", None)
            name = getattr(model_cls, "__name__", architecture)
            if mod:
                return mod, name

    models_pkg = importlib.import_module("vllm.model_executor.models")
    found = _scan_models_package(models_pkg, "vllm.model_executor.models", architecture)
    if found is not None:
        return found

    raise LookupError(
        f"could not locate vLLM model class {architecture!r} via registry "
        f"or models package scan"
    )


def _resolve_sglang_architecture(architecture: str) -> tuple[str, str]:
    """Look up `(module_path, class_name)` for an SGLang model architecture.

    SGLang's registry shape varies across versions. We try a few known paths
    and fall back to scanning the models package for a class of that name.
    """
    registry_candidates = [
        "sglang.srt.models.registry",
        "sglang.srt.model_loader.registry",
        "sglang.srt.models",
    ]
    last_err: Optional[Exception] = None
    for mod_name in registry_candidates:
        try:
            module = importlib.import_module(mod_name)
        except Exception as e:
            last_err = e
            continue

        for attr in (
            "_MODELS",
            "_TEXT_GENERATION_MODELS",
            "ModelRegistry",
            "MODEL_REGISTRY",
        ):
            cand = getattr(module, attr, None)
            if isinstance(cand, dict) and architecture in cand:
                module_path, class_name = _parse_registry_value(
                    cand[architecture], architecture
                )
                if module_path:
                    return module_path, class_name

            get = (
                getattr(cand, "get_model_cls", None)
                if cand is not None
                else None
            )
            if callable(get):
                try:
                    model_cls = get(architecture)
                except Exception:
                    model_cls = None
                if model_cls is not None:
                    mod = getattr(model_cls, "__module__", None)
                    name = getattr(model_cls, "__name__", architecture)
                    if mod:
                        return mod, name

    try:
        models_pkg = importlib.import_module("sglang.srt.models")
    except Exception as e:
        if last_err is None:
            last_err = e
        raise RuntimeError(
            f"could not import sglang.srt.models: {last_err}"
        ) from last_err

    found = _scan_models_package(models_pkg, "sglang.srt.models", architecture)
    if found is not None:
        return found

    raise LookupError(
        f"could not locate SGLang model class {architecture!r} via registry "
        f"or models package scan"
    )


def _resolve_atom_architecture(architecture: str) -> tuple[str, str]:
    """Look up `(module_path, class_name)` for an ATOM model architecture.

    ATOM (https://github.com/ROCm/ATOM) keeps its registry in
    ``atom.plugin.register._ATOM_SUPPORTED_MODELS``: a plain
    ``dict[str, type]``. We read it directly, then fall back to scanning the
    ``atom.models`` package by attribute name (which is what we already do for
    vLLM and SGLang).
    """
    last_err: Optional[Exception] = None
    try:
        register = importlib.import_module("atom.plugin.register")
    except Exception as e:
        last_err = e
        register = None

    if register is not None:
        for attr in ("_ATOM_SUPPORTED_MODELS", "ATOM_SUPPORTED_MODELS"):
            mapping = getattr(register, attr, None)
            if isinstance(mapping, dict) and architecture in mapping:
                cls_obj = mapping[architecture]
                if isinstance(cls_obj, type):
                    mod = getattr(cls_obj, "__module__", None)
                    name = getattr(cls_obj, "__name__", architecture)
                    if mod:
                        return mod, name
                module_path, class_name = _parse_registry_value(
                    cls_obj, architecture
                )
                if module_path:
                    return module_path, class_name

    try:
        models_pkg = importlib.import_module("atom.models")
    except Exception as e:
        if last_err is None:
            last_err = e
        raise RuntimeError(
            f"could not import atom.models (is ATOM installed?): {last_err}"
        ) from last_err

    found = _scan_models_package(models_pkg, "atom.models", architecture)
    if found is not None:
        return found

    raise LookupError(
        f"could not locate ATOM model class {architecture!r} via "
        f"atom.plugin.register._ATOM_SUPPORTED_MODELS or atom.models scan"
    )


def _scan_models_package(
    models_pkg: Any, package_name: str, architecture: str
) -> Optional[tuple[str, str]]:
    """Find `architecture` inside `models_pkg` by checking, in order:

    1. attribute on the package itself
    2. attribute on each already-imported submodule of `package_name.*`
    3. attribute on each `.py` file in the package directory (filesystem scan)
    """
    import sys as _sys

    if hasattr(models_pkg, architecture):
        attr = getattr(models_pkg, architecture)
        mod = getattr(attr, "__module__", None) or package_name
        return mod, architecture

    prefix = package_name + "."
    for modname, module in list(_sys.modules.items()):
        if not modname.startswith(prefix) or module is None:
            continue
        if hasattr(module, architecture):
            return modname, architecture

    pkg_path = os.path.dirname(getattr(models_pkg, "__file__", "") or "")
    if pkg_path and os.path.isdir(pkg_path):
        for fname in sorted(os.listdir(pkg_path)):
            if not fname.endswith(".py") or fname.startswith("_"):
                continue
            modname = f"{package_name}.{fname[:-3]}"
            try:
                m = importlib.import_module(modname)
            except Exception:
                continue
            if hasattr(m, architecture):
                return modname, architecture
    return None


def _parse_registry_value(value: Any, architecture: str) -> tuple[str, str]:
    if isinstance(value, str):
        if ":" in value:
            mod, _, name = value.partition(":")
            return mod, name or architecture
        if "." in value:
            mod, _, name = value.rpartition(".")
            return mod, name or architecture
        return f"vllm.model_executor.models.{value}", architecture
    if isinstance(value, (tuple, list)) and value:
        first = value[0]
        if isinstance(first, str):
            return _parse_registry_value(first, architecture)
    if isinstance(value, type):
        return getattr(value, "__module__", ""), getattr(value, "__name__", architecture)
    return "", architecture


__all__ = ["ModelOpInspector"]
