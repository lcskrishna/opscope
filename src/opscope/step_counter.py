"""Per-process forward-step counter.

vLLM has dummy/profile/CUDA-graph warmup forwards before serving real
traffic. Exposing a monotonically incremented step lets us:

* skip the first N forwards via `OPSCOPE_SKIP_WARMUP_STEPS`, and
* stamp each record with which forward emitted it, useful for replay.

The counter is process-local; in a TP=N deployment each worker maintains
its own step. We bump it by monkey-patching vLLM's GPU model runner
`execute_model`. If vLLM is not importable (e.g. unit tests), the counter
stays at 0 and callers degrade gracefully.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Iterable, Optional

_logger = logging.getLogger(__name__)

_lock = threading.Lock()
_step = 0
_patched = False


def get_step() -> int:
    return _step


def bump_step() -> int:
    """Increment the step counter and return the new value."""
    global _step
    with _lock:
        _step += 1
        return _step


def install_vllm_step_hook() -> bool:
    """Monkey-patch vLLM's model runner so each forward bumps the counter.

    Tries a few known entry points and stops at the first success.
    Returns True if any patch was applied.
    """
    global _patched
    if _patched:
        return True

    candidates: list[tuple[str, str, str]] = [
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner", "execute_model"),
        ("vllm.worker.model_runner", "ModelRunner", "execute_model"),
        ("vllm.worker.worker", "Worker", "execute_model"),
    ]

    patched_any = False
    for module_path, class_name, method in candidates:
        if _patch_class(module_path, class_name, method):
            patched_any = True

    _patched = patched_any
    if not patched_any:
        _logger.info(
            "opscope: no vLLM model runner found to patch; "
            "step counter will stay at 0 (rely on call ordering)."
        )
    return patched_any


def install_sglang_step_hook() -> bool:
    """Monkey-patch SGLang's model runner / scheduler so each forward bumps
    the counter. Tries multiple known entry points across SGLang versions.
    """
    global _patched

    candidates: list[tuple[str, str, str]] = [
        ("sglang.srt.model_executor.model_runner", "ModelRunner", "forward"),
        ("sglang.srt.model_executor.cuda_graph_runner", "CudaGraphRunner", "replay"),
        ("sglang.srt.managers.tp_worker", "TpModelWorker", "forward_batch_generation"),
        ("sglang.srt.managers.scheduler", "Scheduler", "run_batch"),
    ]

    patched_any = False
    for module_path, class_name, method in candidates:
        if _patch_class(module_path, class_name, method):
            patched_any = True

    if patched_any:
        _patched = True
    else:
        _logger.info(
            "opscope: no SGLang runner found to patch; "
            "step counter will stay at 0 (rely on call ordering)."
        )
    return patched_any


def install_atom_step_hook() -> bool:
    """Monkey-patch ATOM's model runner / engine so each forward bumps the
    counter. ATOM is the ROCm AiTer Optimized Model runtime
    (https://github.com/ROCm/ATOM); its layout is nano-vllm-derived.
    """
    global _patched

    candidates: list[tuple[str, str, str]] = [
        ("atom.model_engine.model_runner", "ModelRunner", "forward"),
        ("atom.model_engine.model_runner", "ModelRunner", "run_model"),
        ("atom.model_engine.llm_engine", "LLMEngine", "step"),
    ]

    patched_any = False
    for module_path, class_name, method in candidates:
        if _patch_class(module_path, class_name, method):
            patched_any = True

    if patched_any:
        _patched = True
    else:
        _logger.info(
            "opscope: no ATOM runner found to patch; "
            "step counter will stay at 0 (rely on call ordering)."
        )
    return patched_any


def install_step_hooks(frameworks: Optional[Iterable[str]] = None) -> bool:
    """Install step hooks for any of the listed frameworks that are present.

    ``frameworks`` defaults to ``("vllm", "sglang", "atom")``. Returns True
    if any hook was installed. Unknown framework names are silently ignored.
    """
    if frameworks is None:
        frameworks = ("vllm", "sglang", "atom")
    any_installed = False
    for fw in frameworks:
        fw_lower = fw.strip().lower()
        if fw_lower == "vllm":
            any_installed = install_vllm_step_hook() or any_installed
        elif fw_lower == "sglang":
            any_installed = install_sglang_step_hook() or any_installed
        elif fw_lower == "atom":
            any_installed = install_atom_step_hook() or any_installed
    return any_installed


def _patch_class(module_path: str, class_name: str, method_name: str) -> bool:
    try:
        module = __import__(module_path, fromlist=[class_name])
    except Exception:
        return False
    cls = getattr(module, class_name, None)
    if cls is None:
        return False
    original = getattr(cls, method_name, None)
    if original is None or not callable(original):
        return False
    if getattr(original, "_opscope_patched", False):
        return True

    wrapped = _wrap_with_step_bump(original)
    try:
        setattr(cls, method_name, wrapped)
    except Exception:
        return False
    _logger.info(
        "opscope: patched %s.%s.%s for step counting",
        module_path,
        class_name,
        method_name,
    )
    return True


def _wrap_with_step_bump(fn: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        bump_step()
        return fn(*args, **kwargs)

    wrapper._opscope_patched = True  # type: ignore[attr-defined]
    try:
        wrapper.__wrapped__ = fn  # type: ignore[attr-defined]
        wrapper.__name__ = getattr(fn, "__name__", "execute_model")
    except Exception:
        pass
    return wrapper


def reset_for_tests(value: int = 0) -> None:
    """Test-only helper to reset the global counter."""
    global _step, _patched
    with _lock:
        _step = value
        _patched = False
