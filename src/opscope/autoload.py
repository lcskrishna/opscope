"""Auto-install opscope from environment variables.

Designed for frameworks **without** an entry-point plugin system (SGLang,
DeepSpeed-Inference, HuggingFace TGI, raw scripts, etc.). vLLM users
should keep using the `VLLM_PLUGINS=opscope` entry-point path.

Three ways to invoke:

1. As a `PYTHONSTARTUP` file::

       PYTHONSTARTUP=$(python -c "import opscope.autoload as a; print(a.__file__)") \\
           python -m sglang.launch_server ...

2. As a side-effecting import at process start (e.g. `sitecustomize.py`)::

       import opscope.autoload  # noqa: F401

3. As a runnable module that just installs and prints status::

       python -m opscope.autoload

Configuration is read entirely from `OPSCOPE_*` env vars (see README).
Set `OPSCOPE_ENABLED=0` to make this module a no-op.
"""

from __future__ import annotations

import logging
import os
import sys

_logger = logging.getLogger(__name__)

_installed = False


def install() -> bool:
    """Install opscope based on env vars. Idempotent. Returns True if
    capture was actually set up (False if disabled, torch missing, etc.).
    """
    global _installed
    if _installed:
        return True

    from opscope.config import load_config_from_env

    cfg = load_config_from_env()
    if not cfg.enabled:
        _logger.info("opscope.autoload: disabled via OPSCOPE_ENABLED=0")
        return False

    try:
        import torch  # noqa: F401
    except Exception as e:
        _logger.warning(
            "opscope.autoload: torch not importable (%s); skipping", e
        )
        return False

    os.makedirs(cfg.out_dir, exist_ok=True)

    from opscope import step_counter
    from opscope.plugin import _install_global, _install_targeted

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

    _installed = True
    return True


def main(argv: list[str] | None = None) -> int:
    ok = install()
    if ok:
        sys.stderr.write("opscope.autoload: installed\n")
        return 0
    sys.stderr.write("opscope.autoload: not installed (see log)\n")
    return 1


install()


if __name__ == "__main__":
    raise SystemExit(main())
