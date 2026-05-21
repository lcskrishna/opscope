# OpScope architecture

Reference for the moving parts of OpScope: how capture works, what gets
written to disk, the full environment-variable surface, framework
integration details, known limitations, and project layout. For
day-to-day usage, see the top-level [`README.md`](../README.md).

## How it works

Two complementary hooks are installed in each worker process:

1. A [`TorchDispatchMode`](https://pytorch.org/docs/stable/notes/extending.html#torch-function-and-torchdispatchmode)
   sits below autograd and intercepts every dispatcher call — both
   `aten` primitives and custom ops registered through `torch.library`
   (`torch.ops._C`, `torch.ops._rocm_C`, `torch.ops.vllm`,
   `torch.ops.aiter`).
2. A class-level monkey-patch of `triton.runtime.jit.JITFunction.run`
   captures every raw `triton.jit` kernel launch (these bypass the
   dispatcher entirely). Disable with `OPSCOPE_CAPTURE_TRITON=0`.

For each call we record metadata only — **never tensor values**.

```
serve command (TP=N)
   └─ worker procs ─┬─ ShapeDumpMode pushed (via plugin / autoload / inspector)
                    ├─ JITFunction.run patched (one patch covers all Triton kernels)
                    ├─ per-rank JSONL writer
                    │     rankR.trace.jsonl    (every call, in mode=trace|both)
                    │     rankR.unique.jsonl   (one record per signature, in mode=dedup|both)
                    └─ atexit flush
opscope-merge  ─►  catalog.json   (dispatcher ops + triton::<kernel> entries)
opscope-gen-tests ─►  tests/generated/test_<op>.py   (op or triton template)
opscope-summary  ─►  human-readable / JSON stats for dashboards
```

The integrations only differ in *how the dispatch mode is pushed into
the process* — the capture, writer, catalog, generator, and dashboard
are all framework-agnostic.

## Environment variables

All knobs are read by the vLLM plugin, the SGLang / ATOM autoload
module, and `ModelOpInspector.from_env()` — they behave identically
across paths.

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
| `OPSCOPE_CAPTURE_TRITON`    | `1`                      | Also capture raw Triton kernel launches as `triton::<name>` records. Set to `0` to skip. |

### Targeted capture & framework selection

| Variable                    | Default        | Meaning                                                                                   |
| --------------------------- | -------------- | ----------------------------------------------------------------------------------------- |
| `OPSCOPE_TARGET`            | unset (global) | If set, only capture this model's forward. Either an **architecture name** (resolved against `OPSCOPE_FRAMEWORK`) or `module.path:ClassName[.method]`. |
| `OPSCOPE_FRAMEWORK`         | `auto`         | Registry to resolve `OPSCOPE_TARGET` against: `auto` \| `vllm` \| `sglang` \| `atom`.     |
| `OPSCOPE_STEP_FRAMEWORKS`   | `vllm,sglang,atom` | Which runtimes' forward entry points to patch for the step counter (controls `OPSCOPE_SKIP_WARMUP_STEPS`). |

## Output format

One JSON object per line per file. Field order is chosen for
human-readability when tailing/grepping JSONL — identity (`op`) first,
then the call data (`args` / `kwargs` / `outputs`), then context
(`rank` / `step`), and finally the timestamp. JSON parsers don't care
about key order, so this is purely a UX choice for log readers. A
typical dispatcher-op record:

```json
{
  "op": "_rocm_C::paged_attention_v1.default",
  "args": [
    {"k":"tensor","shape":[1,128,16],"dtype":"bf16","device":"cuda:3","stride":[2048,16,1]},
    {"k":"scalar","value":0.125}
  ],
  "kwargs": {"scale": {"k":"scalar","value":0.125}},
  "outputs": [{"k":"tensor","shape":[1,128,16],"dtype":"bf16","device":"cuda:3"}],
  "rank": 3,
  "step": 142,
  "ts": 1716191234.123
}
```

The dedup signature collapses tensors to `(shape, dtype, device)`.
Strides are excluded from the dedup key, so contiguous and
non-contiguous calls to the same op with the same logical shape share
one signature.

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

Triton kernels get a separate template: it imports the kernel from
`meta.module` and re-launches it with `kernel[grid](*args, **kwargs)`
using tensors rebuilt from the recorded shapes/dtypes/device. Like the
dispatcher template the body is a TODO — by default it just verifies
the kernel runs without raising.

### Triton kernel capture

By default (`OPSCOPE_CAPTURE_TRITON=1`) opscope also records every raw
`triton.jit` kernel launch in the process. These bypass the PyTorch
dispatcher entirely, so a class-level monkey-patch of
`triton.runtime.jit.JITFunction.run` is installed alongside
`ShapeDumpMode` whenever capture is active — one patch covers every
kernel (existing instances and any defined later).

What lands in the JSONL (same field-order convention as dispatcher
records: identity → call data → context → timestamp):

```json
{
  "op": "triton::_attn_fwd",
  "kind": "triton",
  "args": [
    {"k":"tensor","shape":[1,32,2048,128],"dtype":"bf16","device":"cuda:0"},
    {"k":"tensor","shape":[1,32,2048,128],"dtype":"bf16","device":"cuda:0"}
  ],
  "kwargs": {"BLOCK_M": {"k":"scalar","value":128}},
  "grid": [16, 32, 1],
  "meta": {
    "num_warps": 4,
    "num_stages": 3,
    "module": "vllm.attention.ops.triton_attention",
    "src": "/usr/local/lib/python3.10/dist-packages/vllm/attention/ops/triton_attention.py:412"
  },
  "rank": 0,
  "step": 142,
  "ts": 1716191234.456
}
```

Dedup key: `(op_name, kind, args_sig, kwargs_sig, grid)` — so different
grids of the same kernel land in different catalog entries, but
contiguous and non-contiguous launches with the same logical shape
collapse together (strides are excluded from the dedup key, same as
dispatcher ops). `tl.constexpr` values are unwrapped before signing so
they participate as plain scalars.

Disable with `OPSCOPE_CAPTURE_TRITON=0`. The hook is also a no-op when
`triton` is not importable (silent skip at INFO log level).

## Framework compatibility

The dispatch-mode capture itself works against *any* PyTorch-based
runtime. Only the integration entry points are framework-specific:

| Framework         | Entry point                                         | Targeted capture (`OPSCOPE_TARGET`) | Step counter |
| ----------------- | --------------------------------------------------- | :---------------------------------: | :----------: |
| vLLM v0 / v1      | `vllm.general_plugins` entry point (auto-discovered) | yes (vLLM registry)                 | yes (`GPUModelRunner` / `ModelRunner`) |
| SGLang            | `opscope.autoload` via `PYTHONSTARTUP`      | yes (sglang.srt.models)             | best-effort (`ModelRunner` / `CudaGraphRunner` / `Scheduler`) |
| ATOM ([ROCm/ATOM](https://github.com/ROCm/ATOM))   | `opscope.autoload` via `PYTHONSTARTUP`              | yes (`atom.plugin.register._ATOM_SUPPORTED_MODELS`) | best-effort (`atom.model_engine.ModelRunner` / `LLMEngine.step`) |
| HF Transformers / TGI / DeepSpeed-Inference / scripts | `ModelOpInspector` programmatic API                 | manual (`attach_to_model_class`)    | n/a (drive `with capture():` blocks yourself) |

Hardware backends supported by capture: any device PyTorch can target
(CUDA, ROCm/HIP, CPU, XPU). The included scripts use ROCm/AITER op
namespaces (`torch.ops._rocm_C`, `torch.ops.aiter`) but no part of the
package is ROCm-specific.

### ATOM deployment shapes — what to use when

ATOM can run in three modes, and OpScope handles each one:

| ATOM deployment | What runs the model | OpScope path |
| --- | --- | --- |
| **Standalone** (`python -m atom.entrypoints.openai_server …`) | `atom.model_engine.LLMEngine` + `ModelRunner` | ATOM autoload + wrapper (`scripts/run_atom_dsr1_dump.sh`). |
| **ATOM as vLLM plugin backend** (vLLM general-plugins + `atom.plugin.vllm`) | vLLM workers with ATOM model classes | Existing vLLM entry-point plugin works as-is. Set `OPSCOPE_FRAMEWORK=atom` if you also want `OPSCOPE_TARGET` resolved through ATOM's registry. |
| **ATOM as SGLang plugin backend** (`atom.plugin.sglang.*`) | SGLang server with `ATOMAttnBackendForSgl` | Existing SGLang `PYTHONSTARTUP` autoload works as-is. Same `OPSCOPE_FRAMEWORK=atom` note. |

ATOM's currently registered architectures (as of ATOM `main`):
`Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`, `Glm4MoeForCausalLM`,
`DeepseekV3ForCausalLM`, `MiniMaxM2ForCausalLM`, plus (when SGLang is
the host) `Qwen3NextForCausalLM`, `Qwen3_5ForConditionalGeneration`,
`Qwen3_5MoeForConditionalGeneration`. Any class in `atom.models.*`
that's not in the registry can still be targeted by name —
`_resolve_atom_architecture` falls back to scanning the `atom.models`
package.

ATOM ships its own PyTorch-profiler integration (`--torch-profiler-dir`,
`/start_profile`, `tools/parse_trace.py`) for kernel timing. That's
**complementary** to OpScope: profiler gives you per-kernel wall time;
OpScope gives you per-op argument-shape signatures suitable for
generating unit tests.

## Known limitations

- **`--enforce-eager` is required for full op coverage.** Without it,
  vLLM lowers each splittable region through `torch.compile` + Inductor
  and replays them as CUDA graphs. CUDA-graph replays do not go through
  the dispatcher, so only un-compiled boundary ops (attention, allreduce,
  custom ops between graph partitions) will appear in the dumps. The
  plugin still runs in compiled mode — you just won't see the inner ops.
  SGLang's `--disable-cuda-graph` and ATOM's `--enforce-eager` (which
  drops the optimization level to disable piecewise compile + CUDA
  graphs) play the same role and are set in the shipped wrappers.
- **HigherOrderOperators** (e.g. `auto_functionalized`, `cond`,
  `while_loop`) are forwarded but not themselves recorded. Regular ops
  invoked inside a HOP's traced subgraph are still captured normally.
  Inductor's pattern matcher uses HOPs during compilation, so this path
  must not raise.
- **Raw `triton.jit` launches** are captured separately from dispatcher
  ops by monkey-patching `triton.runtime.jit.JITFunction.run`. They show
  up with `op="triton::<kernel_name>"` and `kind="triton"`; see
  *Triton kernel capture* above for the record schema and how to disable
  it (`OPSCOPE_CAPTURE_TRITON=0`).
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
- **SGLang and ATOM step-counter patches are best-effort.** Their
  internal class layouts shift between versions; if no candidate
  matches, the `step` field stays at 0 and `OPSCOPE_SKIP_WARMUP_STEPS`
  becomes a no-op for that runtime (capture itself still works fine).

## Project layout

```
opscope/
├── pyproject.toml
├── README.md
├── docs/
│   └── architecture.md              # this file
├── scripts/
│   ├── run_dsr1_tp8_aiter_dump.sh   # vLLM wrapper (DeepSeek-R1 + AITER)
│   ├── run_sglang_dsr1_dump.sh      # SGLang wrapper (PYTHONSTARTUP, DeepSeek-R1)
│   ├── run_atom_dsr1_dump.sh        # ATOM wrapper (PYTHONSTARTUP, DeepSeek-R1)
│   └── sample-output/               # example dumps + catalog + summary
├── src/opscope/
│   ├── __init__.py
│   ├── autoload.py                  # PYTHONSTARTUP entry for SGLang / ATOM / scripts
│   ├── config.py                    # env-var configuration
│   ├── dispatch_mode.py             # ShapeDumpMode (TorchDispatchMode)
│   ├── gen_tests.py                 # opscope-gen-tests CLI
│   ├── inspector.py                 # ModelOpInspector + attach helpers
│   ├── merge.py                     # opscope-merge CLI
│   ├── plugin.py                    # vLLM entry point
│   ├── signature.py                 # tensor/arg description + dedup key
│   ├── step_counter.py              # forward-step hooks (vLLM + SGLang + ATOM)
│   ├── summary.py                   # opscope-summary CLI + helpers
│   ├── triton_hook.py               # triton.jit launch capture
│   └── writer.py                    # thread-safe per-rank JSONL writer
└── tests/
    ├── test_dispatch_mode.py
    ├── test_inspector_summary.py
    └── test_triton_hook.py
```

## Running the unit tests

```bash
cd general-soln/opscope
pip install -e .[test]
pytest -q
```

The test suite is hermetic — it stands up a fake vLLM / SGLang / ATOM
module tree in-memory to exercise the targeted-attach and autoload
paths without requiring any of those runtimes to be installed. The
Triton tests are skipped automatically when no CUDA/ROCm device is
available; the install/uninstall and env-var tests run everywhere.
