# OpScope

> A microscope for the PyTorch dispatcher.

OpScope captures every PyTorch operator a model runs — its qualified
name, every argument's shape / dtype / device, and every output's
shape / dtype / device — plus every raw `triton.jit` kernel launch. It
turns the result into a deduplicated catalog and a generated pytest
skeleton, one parametrized test file per op.

The package is `opscope`, the CLIs are `opscope-merge`,
`opscope-gen-tests`, `opscope-summary`, and the env-var prefix is
`OPSCOPE_*`. The vLLM entry point is also registered as `opscope`.

Works with four runtimes out of the box:

| Runtime          | Integration                                        | Capture scope                       |
| ---------------- | -------------------------------------------------- | ----------------------------------- |
| **vLLM**         | `vllm.general_plugins` entry point (auto-discovered) | all worker procs, every TP rank     |
| **SGLang**       | `PYTHONSTARTUP` autoload module                    | server process and any TP workers   |
| **ATOM** ([ROCm/ATOM](https://github.com/ROCm/ATOM)) | `PYTHONSTARTUP` autoload module                    | server process and any TP workers   |
| **Plain PyTorch / HF / scripts** | `ModelOpInspector` programmatic API   | whatever scope you wrap             |

The motivating workflow: *"I have a serve command for some model; I want
a unit test for every operator the model actually runs, with the exact
shapes/dtypes/devices it was called on."*

For internals (how capture works, the JSONL/catalog schemas, the full
env-var reference, framework integration details, and known
limitations) see [`docs/architecture.md`](docs/architecture.md).

## Install

Install the package into the same Python environment that runs your
serving stack:

```bash
pip install -e .
# or for development:
pip install -e .[test]
```

For vLLM nothing else is required — the `vllm.general_plugins` entry
point is auto-discovered (you can opt in explicitly with
`VLLM_PLUGINS=opscope`).

For SGLang and ATOM the autoload module is wired in via
`PYTHONSTARTUP` — see the quickstart sections below.

## How to use

### 1. Capture against a vLLM serve command

```bash
bash scripts/run_dsr1_tp8_aiter_dump.sh
```

This wrapper exports the `OPSCOPE_*` env vars and then invokes a
DeepSeek-R1 TP8 + AITER `vllm serve` command unchanged. Edit the
`MODEL_PATH` / TP / backend env vars at the top of the script to point
at any other vLLM-supported model.

### 2. Capture against an SGLang serve command

SGLang has no Python entry-point plugin system, so capture is wired in
through `PYTHONSTARTUP`:

```bash
bash scripts/run_sglang_dsr1_dump.sh /data/deepseek-ai/DeepSeek-R1/
```

To wire it into your own SGLang launcher, the bare equivalent is:

```bash
export OPSCOPE_DIR=/tmp/opscope_dumps/sgl_dsr1
export OPSCOPE_MODE=dedup
export OPSCOPE_FRAMEWORK=sglang
export OPSCOPE_TARGET=DeepseekV3ForCausalLM   # optional; restricts to one model
PYTHONSTARTUP=$(python -c "import opscope.autoload as a;print(a.__file__)") \
    python -m sglang.launch_server --model-path <path> --tp 8 --trust-remote-code
```

### 3. Capture against an ATOM serve command

[ATOM](https://github.com/ROCm/ATOM) (AiTer Optimized Model) is wired in
the same way as SGLang:

```bash
bash scripts/run_atom_dsr1_dump.sh deepseek-ai/DeepSeek-R1
```

The bare equivalent without the wrapper:

```bash
export OPSCOPE_DIR=/tmp/opscope_dumps/atom_dsr1
export OPSCOPE_MODE=dedup
export OPSCOPE_FRAMEWORK=atom
export OPSCOPE_TARGET=DeepseekV3ForCausalLM   # optional; restricts to one model
PYTHONSTARTUP=$(python -c "import opscope.autoload as a;print(a.__file__)") \
    python -m atom.entrypoints.openai_server \
        --model deepseek-ai/DeepSeek-R1 --kv_cache_dtype fp8 -tp 8 \
        --enforce-eager
```

> See [ATOM deployment shapes](docs/architecture.md#atom-deployment-shapes--what-to-use-when)
> for which OpScope path to use when ATOM is itself running as a vLLM or
> SGLang plugin backend.

### 4. Post-process the dumps

Once the server has handled at least one request, stop it (`Ctrl+C` is
fine — the writer flushes via `atexit`) and post-process:

```bash
opscope-merge      --in "$OPSCOPE_DIR" --out "$OPSCOPE_DIR/catalog.json"
opscope-gen-tests  --catalog "$OPSCOPE_DIR/catalog.json" \
                   --out     "$OPSCOPE_DIR/generated_tests"
opscope-summary    --in "$OPSCOPE_DIR" --top 20
```

You can also invoke each CLI as a module:

```bash
python -m opscope.merge      --in <dir> --out catalog.json
python -m opscope.gen_tests  --catalog catalog.json --out tests/generated
python -m opscope.summary    --in <dir> --top 20         # text report
python -m opscope.summary    --catalog catalog.json --json   # for dashboards
```

### 5. Capture from Python (`ModelOpInspector`)

For notebooks, unit tests, integration tests, or any model file you
control, use `ModelOpInspector` directly instead of the plugin or
autoload module.

**Inline `with` block:**

```python
from opscope import ModelOpInspector

inspector = ModelOpInspector(out_dir="/tmp/dumps/run1", mode="dedup")

with inspector.capture():
    outputs = model(inputs)

catalog = inspector.build_catalog()
inspector.generate_tests("tests/generated")
print(inspector.summary_text())          # human-readable report
summary = inspector.summary()            # dict for dashboards / JSON
```

**Attach to a registered architecture** (vLLM / SGLang / ATOM
registries — no need to touch the model file):

```python
from opscope import ModelOpInspector

ModelOpInspector.attach_to_vllm_architecture(
    "DeepseekV3ForCausalLM", out_dir="/tmp/dumps/r1", mode="dedup",
)
ModelOpInspector.attach_to_sglang_architecture(
    "DeepseekV2ForCausalLM", out_dir="/tmp/dumps/sgl_dsv2", mode="dedup",
)
ModelOpInspector.attach_to_atom_architecture(
    "DeepseekV3ForCausalLM", out_dir="/tmp/dumps/atom_dsr1", mode="dedup",
)

# Framework-agnostic (probes vLLM, then SGLang, then ATOM)
ModelOpInspector.attach_to_architecture(
    "DeepseekV3ForCausalLM", framework="auto",
    out_dir="/tmp/dumps/x", mode="dedup",
)
```

All future calls to `<ModelClass>.forward(...)` now run under capture.

**Attach to a specific class** when the architecture isn't in a
registry (custom model, fork, etc.):

```python
ModelOpInspector.attach_to_model_class(
    "vllm.model_executor.models.deepseek_v2",
    "DeepseekV3ForCausalLM",
    method="forward",
    out_dir="/tmp/dumps/r1",
)
```

**Embed in a model file** you control, picking up the same `OPSCOPE_*`
env vars as the plugin/autoload paths:

```python
from opscope import ModelOpInspector

_INSPECTOR = ModelOpInspector.from_env()

class DeepseekV3ForCausalLM(nn.Module):
    def forward(self, *args, **kwargs):
        with _INSPECTOR.capture():
            return self._real_forward(*args, **kwargs)
```

### 6. Dashboard

`opscope-summary` produces a JSON document with per-category counts,
per-op call/signature counts, dtype distribution, device distribution,
and top callsites — designed to feed a dashboard:

```bash
opscope-summary --in /tmp/opscope_dumps/<run_id> --json > summary.json
```

A live dashboard for the included `scripts/sample-output/` is committed
as a Cursor Canvas at `canvases/opscope-dashboard.canvas.tsx` — open it
beside the chat from the Cursor IDE. To re-render it for a new run,
regenerate the summary above and update the embedded constants in the
canvas file.

## Common knobs

A few of the most commonly tweaked env vars (full reference in
[`docs/architecture.md`](docs/architecture.md#environment-variables)):

| Variable                    | Default                  | Meaning                                                           |
| --------------------------- | ------------------------ | ----------------------------------------------------------------- |
| `OPSCOPE_DIR`               | `/tmp/opscope_dumps/<run_id>` | Output directory; one file per rank inside.                       |
| `OPSCOPE_MODE`              | `both`                   | `trace` \| `dedup` \| `both`.                                     |
| `OPSCOPE_SKIP_WARMUP_STEPS` | `0`                      | Skip the first N forwards (dummy run / profile / CUDA-graph warmup). |
| `OPSCOPE_MAX_CALLS`         | unlimited                | Hard cap on records per process — useful in `trace` mode.         |
| `OPSCOPE_OP_ALLOWLIST` / `_DENYLIST` | none            | Regex filter on op qualified names.                               |
| `OPSCOPE_CAPTURE_TRITON`    | `1`                      | Capture raw `triton.jit` kernel launches; set to `0` to skip.     |
| `OPSCOPE_TARGET`            | unset (global)           | Capture only a specific model class. Architecture name or `module:Class[.method]`. |
| `OPSCOPE_FRAMEWORK`         | `auto`                   | Registry for `OPSCOPE_TARGET`: `auto` \| `vllm` \| `sglang` \| `atom`. |

## Documentation

* [`docs/architecture.md`](docs/architecture.md) — how capture works,
  JSONL / catalog / generated-test schemas, Triton hook details, full
  env-var reference, framework compatibility matrix, ATOM deployment
  shapes, known limitations, project layout, and how to run the unit
  tests.
