"""vLLM general-plugin entry point.

vLLM loads `vllm.general_plugins` in process0, the engine-core process,
and every worker process — exactly what we want for TP=N capture.

The plugin module's `install()` is called once per process. It must be
idempotent because vLLM docs warn that plugins may be loaded multiple
times in the same process.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from opscope.config import Config, load_config_from_env

_logger = logging.getLogger(__name__)

_installed: bool = False
_mode: Optional[object] = None


def install() -> None:
    """Entry point invoked by vLLM's plugin loader.

    Two install modes, selected by env var:

    * **Global** (default): push a `ShapeDumpMode` onto the dispatcher so
      every op in the worker process is captured.
    * **Targeted**: if `OPSCOPE_TARGET` is set, use `ModelOpInspector` to
      wrap *only* that model class's `forward`. Accepts either a vLLM
      architecture name (e.g. `DeepseekV3ForCausalLM`) or an explicit
      `module.path:ClassName[.method]` triple.
    """
    global _installed, _mode
    if _installed:
        return
    _installed = True

    cfg = load_config_from_env()
    if not cfg.enabled:
        _logger.info("opscope: disabled via OPSCOPE_ENABLED=0")
        return

    try:
        import torch  # noqa: F401
    except Exception as e:
        _logger.warning("opscope: torch not importable (%s); skipping", e)
        return

    os.makedirs(cfg.out_dir, exist_ok=True)

    from opscope import step_counter

    frameworks_env = os.environ.get(
        "OPSCOPE_STEP_FRAMEWORKS", "vllm,sglang,atom"
    )
    frameworks = [f.strip() for f in frameworks_env.split(",") if f.strip()]
    step_counter.install_step_hooks(frameworks)

    target = os.environ.get("OPSCOPE_TARGET", "").strip()
    if target:
        _install_targeted(cfg, target)
    else:
        _install_global(cfg)


def _install_global(cfg) -> None:
    global _mode
    from opscope.dispatch_mode import ShapeDumpMode

    mode = ShapeDumpMode(cfg)
    try:
        mode.__enter__()
    except Exception as e:
        _logger.exception("opscope: failed to enter dispatch mode: %s", e)
        return
    _mode = mode

    _logger.info(
        "opscope: GLOBAL capture rank=%d mode=%s out_dir=%s "
        "skip_warmup=%d max_calls=%s callsite=%s",
        cfg.rank,
        cfg.mode,
        cfg.out_dir,
        cfg.skip_warmup_steps,
        cfg.max_calls,
        cfg.capture_callsite,
    )


def _install_targeted(cfg, target: str) -> None:
    """Attach `ModelOpInspector` to a specific model class's method.

    Accepts either:
      * a registered architecture name (e.g. ``DeepseekV3ForCausalLM``);
        resolved against the framework selected by ``OPSCOPE_FRAMEWORK``
        (``auto`` | ``vllm`` | ``sglang``).
      * ``module.path:ClassName`` (defaults method to ``forward``)
      * ``module.path:ClassName.method``
    """
    global _mode
    from opscope.inspector import ModelOpInspector

    inspector_kwargs = dict(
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

    framework = os.environ.get("OPSCOPE_FRAMEWORK", "auto").strip().lower() or "auto"

    try:
        if ":" in target:
            module_path, _, tail = target.partition(":")
            if "." in tail:
                class_name, _, method = tail.rpartition(".")
            else:
                class_name, method = tail, "forward"
            inspector = ModelOpInspector.attach_to_model_class(
                module_path,
                class_name,
                method=method,
                **inspector_kwargs,
            )
            _logger.info(
                "opscope: TARGETED capture rank=%d -> %s:%s.%s "
                "(out_dir=%s mode=%s)",
                cfg.rank,
                module_path,
                class_name,
                method,
                cfg.out_dir,
                cfg.mode,
            )
        else:
            inspector = ModelOpInspector.attach_to_architecture(
                target,
                framework=framework,
                **inspector_kwargs,
            )
            _logger.info(
                "opscope: TARGETED capture rank=%d -> arch=%s "
                "framework=%s (out_dir=%s mode=%s)",
                cfg.rank,
                target,
                framework,
                cfg.out_dir,
                cfg.mode,
            )
        _mode = inspector
    except Exception as e:
        _logger.exception(
            "opscope: targeted attach failed for target=%r framework=%s "
            "(%s); falling back to GLOBAL capture",
            target,
            framework,
            e,
        )
        _install_global(cfg)


def uninstall() -> None:
    """Test helper to tear the mode down between runs."""
    global _installed, _mode
    if _mode is not None:
        try:
            _mode.__exit__(None, None, None)  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            _mode.close()  # type: ignore[attr-defined]
        except Exception:
            pass
        _mode = None
    _installed = False
