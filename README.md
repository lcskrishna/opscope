# OpScope

> A microscope for the PyTorch dispatcher.

Capture every PyTorch operator a model runs — its qualified name, every
argument's shape / dtype / device, and every output's shape / dtype /
device — and turn the result into a deduplicated catalog and a generated
pytest skeleton, one parametrized test file per op.

The package is `opscope`, the CLIs are `opscope-merge`,
`opscope-gen-tests`, `opscope-summary`, and the env-var prefix is
`OPSCOPE_*`. The vLLM entry point is also registered as `opscope`.

Works with three runtimes out of the box:

| Runtime          | Integration                                        | Capture scope                       |
| ---------------- | -------------------------------------------------- | ----------------------------------- |
| **vLLM**         | `vllm.general_plugins` entry point (auto-discovered) | all worker procs, every TP rank     |
| **SGLang**       | `PYTHONSTARTUP` autoload module                    | server process and any TP workers   |
| **Plain PyTorch / HF / scripts** | `ModelOpInspector` programmatic API   | whatever scope you wrap             |

The motivating workflow: *"I have a serve command for some model; I want
a unit test for every operator the model actually runs, with the exact
shapes/dtypes/devices it was called on."*

## How it works

A [`TorchDispatchMode`](https://pytorch.org/docs/stable/notes/extending.html#torch-function-and-torchdispatchmode)
is pushed in each worker process. Sitting below autograd, it intercepts
every dispatcher call — both `aten` primitives and custom ops registered
through `torch.library` (this includes `torch.ops._C`,
`torch.ops._rocm_C`, `torch.ops.vllm`, and `torch.ops.aiter`). For each
call we record metadata only — **never tensor values**.

```
serve command (TP=N)
   └─ worker procs ─┬─ ShapeDumpMode pushed (via plugin / autoload / inspector)
                    ├─ per-rank JSONL writer
                    │     rankR.trace.jsonl    (every call, in mode=trace|both)
                    │     rankR.unique.jsonl   (one record per signature, in mode=dedup|both)
                    └─ atexit flush
opscope-merge  ─►  catalog.json
opscope-gen-tests ─►  tests/generated/test_<op>.py
opscope-summary  ─►  human-readable / JSON stats for dashboards
```

The integrations above only differ in *how the dispatch mode is pushed
into the process* — the capture, writer, catalog, generator, and dashboard
are all framework-agnostic.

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

For SGLang the autoload module is wired in via `PYTHONSTARTUP` — see the
"Run against an SGLang serve command" section below.

## Run against a vLLM serve command

```bash
bash scripts/run_dsr1_tp8_aiter_dump.sh
```

This is a thin wrapper that exports the `OPSCOPE_*` env vars (see table
below) and then invokes a DeepSeek-R1 TP8 + AITER `vllm serve` command
unchanged. Edit the `MODEL_PATH` / TP / backend env vars at the top of
the script to point at any other vLLM-supported model.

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

## Run against an SGLang serve command

SGLang does **not** expose a Python entry-point plugin system, so the
`vllm.general_plugins` hook is not available. Instead the dumper ships
an **autoload** module that installs itself when imported, and is wired
into the server via `PYTHONSTARTUP`:

```bash
bash scripts/run_sglang_dsr1_dump.sh /data/deepseek-ai/DeepSeek-R1/
```

The wrapper sets the same `OPSCOPE_*` env vars as the vLLM script plus:

* `OPSCOPE_FRAMEWORK=sglang` — resolves `OPSCOPE_TARGET` against
  `sglang.srt.models.*` instead of vLLM's registry.
* `PYTHONSTARTUP=$(python -c "import opscope.autoload as a; print(a.__file__)")`
  — runs the autoload module inside the SGLang server process *before*
  any models are imported, so the dispatch mode is already active when
  the first forward fires.

To wire it into your own SGLang launcher, the bare equivalent is:

```bash
export OPSCOPE_DIR=/tmp/opscope_dumps/sgl_dsr1
export OPSCOPE_MODE=dedup
export OPSCOPE_FRAMEWORK=sglang
export OPSCOPE_TARGET=DeepseekV3ForCausalLM   # optional; restricts to one model
PYTHONSTARTUP=$(python -c "import opscope.autoload as a;print(a.__file__)") \
    python -m sglang.launch_server --model-path <path> --tp 8 --trust-remote-code
```

The merge / gen-tests / summary CLIs are framework-agnostic and consume
SGLang dumps unchanged.

## Programmatic API: `ModelOpInspector`

When you want to capture from Python code directly — a notebook, a unit
test, an integration test, or a model file you control — use
`ModelOpInspector` instead of either the plugin or the autoload module.

### Inline `with` block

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

### Attach to a registered architecture

To instrument a registered architecture (e.g. DeepSeek-R1's
`DeepseekV3ForCausalLM`) without modifying the model file:

```python
from opscope import ModelOpInspector

# vLLM
ModelOpInspector.attach_to_vllm_architecture(
    "DeepseekV3ForCausalLM", out_dir="/tmp/dumps/r1", mode="dedup",
)

# SGLang
ModelOpInspector.attach_to_sglang_architecture(
    "DeepseekV2ForCausalLM", out_dir="/tmp/dumps/sgl_dsv2", mode="dedup",
)

# Framework-agnostic (probes vLLM, then SGLang)
ModelOpInspector.attach_to_architecture(
    "DeepseekV3ForCausalLM", framework="auto",
    out_dir="/tmp/dumps/x", mode="dedup",
)
```

All future calls to `<ModelClass>.forward(...)` now run under capture.

### Attach to a specific class

If the architecture is not in a registry (custom model, fork, etc.),
point directly at the class:

```python
ModelOpInspector.attach_to_model_class(
    "vllm.model_executor.models.deepseek_v2",
    "DeepseekV3ForCausalLM",
    method="forward",
    out_dir="/tmp/dumps/r1",
)
```

### Embed in a model file

If you control the model file, drop the inspector in directly so it
respects the same `OPSCOPE_*` env vars as the plugin/autoload paths:

```python
from opscope import ModelOpInspector

_INSPECTOR = ModelOpInspector.from_env()

class DeepseekV3ForCausalLM(nn.Module):
    def forward(self, *args, **kwargs):
        with _INSPECTOR.capture():
            return self._real_forward(*args, **kwargs)
```

## Dashboard

`opscope-summary` produces a JSON document with per-category counts,
per-op call/signature counts, dtype distribution, device distribution,
and top callsites — designed to feed a dashboard:

```bash
opscope-summary --in /tmp/opscope_dumps/<run_id> --json > summary.json
```

A live dashboard for the included `scripts/sample-output/` is committed
as a Cursor Canvas at
`canvases/opscope-dashboard.canvas.tsx` — open it beside the
chat from the Cursor IDE. To re-render it for a new run, regenerate the
summary above and update the embedded constants in the canvas file.

## Environment variables

All knobs are read by the vLLM plugin, the SGLang autoload module, and
`ModelOpInspector.from_env()` — they behave identically across paths.

### Capture configuration

| Variable                    | Default                  | Meaning                                                           |
| --------------------------- | ------------------------ | ----------------------------------------------------------------- |
| `OPSCOPE_ENABLED`           | `1`                      | Master switch; set to `0` to no-op all entry points.              |
| `OPSCOPE_DIR`               | `/tmp/opscope_dumps/<run_id>` | Output directory; one file per rank inside.                       |
| `OPSCOPE_RUN_ID`            | timestamp                | Used to derive the default `OPSCOPE_DIR`.                         |
| `OPSCOPE_MODE`              | `both`                   | `trace` \| `dedup` \| `both`.                                     |
| `OPSCOPE_SKIP_WARMUP_STEPS` | `0`                      | Skip the first N forwards (dummy run / profile / CUDA-graph warmup). |
| `OPSCOPE_MAX_CALLS`         | unlimited                | Hard cap on records per process — useful in `trace` mode.         |
| `OPSCOPE_OP_ALLOWLIST`      | none                     | Regex; if set, only ops whose qualname matches are logged.        |
| `OPSCOPE_OP_DENYLIST`       | none                     | Regex; ops whose qualname matches are skipped.                    |
| `OPSCOPE_RANKS`             | all                      | Comma-separated rank list to capture (default: every rank).       |
| `OPSCOPE_CALLSITE`          | `0`                      | Include the first user-frame `path:lineno` in each record.        |
| `OPSCOPE_FLUSH_EVERY`       | `256`                    | Buffer size before flushing the writer.                           |
| `OPSCOPE_RECORD_STRIDES`    | `1`                      | Record tensor strides alongside shape/dtype/device.               |
| `OPSCOPE_RECORD_OUTPUTS`    | `1`                      | Record output tensor metadata.                                    |

### Targeted capture & framework selection

| Variable                    | Default        | Meaning                                                                                   |
| --------------------------- | -------------- | ----------------------------------------------------------------------------------------- |
| `OPSCOPE_TARGET`            | unset (global) | If set, only capture this model's forward. Either an **architecture name** (resolved against `OPSCOPE_FRAMEWORK`) or `module.path:ClassName[.method]`. |
| `OPSCOPE_FRAMEWORK`         | `auto`         | Registry to resolve `OPSCOPE_TARGET` against: `auto` \| `vllm` \| `sglang`.               |
| `OPSCOPE_STEP_FRAMEWORKS`   | `vllm,sglang`  | Which runtimes' forward entry points to patch for the step counter (controls `OPSCOPE_SKIP_WARMUP_STEPS`). |

## Output format

One JSON object per line per file. A typical record:

```json
{
  "ts": 1716191234.123,
  "rank": 3,
  "step": 142,
  "op": "_rocm_C::paged_attention_v1.default",
  "args": [
    {"k":"tensor","shape":[1,128,16],"dtype":"bf16","device":"cuda:3","stride":[2048,16,1]},
    {"k":"scalar","value":0.125}
  ],
  "kwargs": {"scale": {"k":"scalar","value":0.125}},
  "outputs": [{"k":"tensor","shape":[1,128,16],"dtype":"bf16","device":"cuda:3"}]
}
```

The dedup signature collapses tensors to `(shape, dtype, device)`.
Strides are excluded from the dedup key, so contiguous and non-contiguous
calls to the same op with the same logical shape share one signature.

### Catalog format (output of `opscope-merge`)

```json
{
  "schema": "opscope.catalog/1",
  "unique_ops": 87,
  "unique_signatures": 412,
  "ops": {
    "aten::mm.default": [
      {
        "args": [ ... ],
        "kwargs": { ... },
        "outputs": [ ... ],
        "first_seen": {"rank": 0, "step": 3, "callsite": null},
        "count": 1024
      }
    ]
  }
}
```

### Generated tests (output of `opscope-gen-tests`)

For each op a `test_<safe_name>.py` is emitted that is parametrized over
its recorded signatures. The body has a `TODO`: only a shape check runs
by default. A shared helper module materializes args by constructing
random tensors of the recorded shape / dtype / device — fill in numeric
or golden comparisons as the spec for each op dictates.

## Framework compatibility

The dispatch-mode capture itself works against *any* PyTorch-based
runtime. Only the integration entry points are framework-specific:

| Framework         | Entry point                                         | Targeted capture (`OPSCOPE_TARGET`) | Step counter |
| ----------------- | --------------------------------------------------- | :---------------------------------: | :----------: |
| vLLM v0 / v1      | `vllm.general_plugins` entry point (auto-discovered) | yes (vLLM registry)                 | yes (`GPUModelRunner` / `ModelRunner`) |
| SGLang            | `opscope.autoload` via `PYTHONSTARTUP`      | yes (sglang.srt.models)             | best-effort (`ModelRunner` / `CudaGraphRunner` / `Scheduler`) |
| HF Transformers / TGI / DeepSpeed-Inference / scripts | `ModelOpInspector` programmatic API                 | manual (`attach_to_model_class`)    | n/a (drive `with capture():` blocks yourself) |

Hardware backends supported by capture: any device PyTorch can target
(CUDA, ROCm/HIP, CPU, XPU). The included scripts use ROCm/AITER op
namespaces (`torch.ops._rocm_C`, `torch.ops.aiter`) but no part of the
package is ROCm-specific.

## Known limitations

- **`--enforce-eager` is required for full op coverage.** Without it,
  vLLM lowers each splittable region through `torch.compile` + Inductor
  and replays them as CUDA graphs. CUDA-graph replays do not go through
  the dispatcher, so only un-compiled boundary ops (attention, allreduce,
  custom ops between graph partitions) will appear in the dumps. The
  plugin still runs in compiled mode — you just won't see the inner ops.
  SGLang's `--disable-cuda-graph` plays the same role and is set in the
  shipped wrapper.
- **HigherOrderOperators** (e.g. `auto_functionalized`, `cond`,
  `while_loop`) are forwarded but not themselves recorded. Regular ops
  invoked inside a HOP's traced subgraph are still captured normally.
  Inductor's pattern matcher uses HOPs during compilation, so this path
  must not raise.
- **Triton kernels launched directly** (not wrapped via
  `torch.library.custom_op`) bypass the dispatcher and will **not** be
  captured. If the `--moe-backend "triton"` path uses a `torch.library`
  custom op (it does in current vLLM), those calls *are* captured; raw
  `triton.jit` launches are not.
- **Trace mode is heavy.** A single prefill of a long prompt produces
  millions of records. Use `OPSCOPE_MODE=dedup` and/or `OPSCOPE_MAX_CALLS`
  for long runs.
- **`--async-scheduling` (vLLM)** causes dispatcher calls on multiple
  Python threads inside a worker. The writer is locked; per-process
  integrity is maintained but ordering across threads in `trace` mode is
  not strict.
- **Values are never recorded**, only metadata. The generated tests
  start with random inputs of the recorded shape — numeric / golden
  comparisons require user editing.
- **SGLang step-counter patches are best-effort.** SGLang's internal
  class layout shifts between versions; if no candidate matches, the
  step field stays at 0 and `OPSCOPE_SKIP_WARMUP_STEPS` becomes a no-op
  for SGLang (capture itself still works fine).

## Project layout

```
opscope/
├── pyproject.toml
├── README.md
├── scripts/
│   ├── run_dsr1_tp8_aiter_dump.sh   # vLLM wrapper (DeepSeek-R1 + AITER)
│   ├── run_sglang_dsr1_dump.sh      # SGLang wrapper (PYTHONSTARTUP, DeepSeek-R1)
│   └── sample-output/               # example dumps + catalog + summary
├── src/opscope/
│   ├── __init__.py
│   ├── autoload.py                  # PYTHONSTARTUP entry for SGLang / scripts
│   ├── config.py                    # env-var configuration
│   ├── dispatch_mode.py             # ShapeDumpMode (TorchDispatchMode)
│   ├── gen_tests.py                 # opscope-gen-tests CLI
│   ├── inspector.py                 # ModelOpInspector + attach helpers
│   ├── merge.py                     # opscope-merge CLI
│   ├── plugin.py                    # vLLM entry point
│   ├── signature.py                 # tensor/arg description + dedup key
│   ├── step_counter.py              # forward-step hooks (vLLM + SGLang)
│   ├── summary.py                   # opscope-summary CLI + helpers
│   └── writer.py                    # thread-safe per-rank JSONL writer
└── tests/
    ├── test_dispatch_mode.py
    └── test_inspector_summary.py
```

## Running the unit tests

```bash
cd general-soln/opscope
pip install -e .[test]
pytest -q
```

The test suite is hermetic — it stands up a fake vLLM / SGLang module
tree in-memory to exercise the targeted-attach and autoload paths
without requiring either runtime to be installed.
