"""opscope: a vLLM plugin that captures every dispatcher op call.

For each call we record the operator's qualified name, every argument's
shape/dtype/device (for tensors) or literal value (for scalars/lists), and
each output's shape/dtype/device. Output is written as JSONL per TP rank.
"""

from opscope.config import Config, load_config_from_env
from opscope.dispatch_mode import ShapeDumpMode
from opscope.inspector import ModelOpInspector
from opscope.summary import (
    categorize_op,
    format_text as format_summary_text,
    summarize_catalog,
    summarize_directory,
)
from opscope.triton_hook import (
    install_triton_hook,
    uninstall_triton_hook,
)

__all__ = [
    "Config",
    "load_config_from_env",
    "ShapeDumpMode",
    "ModelOpInspector",
    "summarize_directory",
    "summarize_catalog",
    "categorize_op",
    "format_summary_text",
    "install_triton_hook",
    "uninstall_triton_hook",
]
__version__ = "0.1.0"
