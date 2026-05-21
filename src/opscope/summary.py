"""Compute and print key insights from a dump directory or merged catalog.

Two entry points:

* `summarize_directory(in_dir)` / `summarize_catalog(catalog)` return a
  structured dict (used by the inspector class and the optional dashboard).
* `main()` is the `opscope-summary` console script.

The summary is intentionally cheap to compute and dependency-free so it can
be run on a live server before stopping the process.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from typing import Any, Iterable


CATEGORY_ATEN = "aten"
CATEGORY_PRIMS = "prims"
CATEGORY_C = "_C"
CATEGORY_VLLM = "vllm"
CATEGORY_AITER = "aiter"
CATEGORY_TRITON = "triton"
CATEGORY_OTHER = "other"


def categorize_op(op: str) -> str:
    if op.startswith("aten::"):
        return CATEGORY_ATEN
    if op.startswith("prims::"):
        return CATEGORY_PRIMS
    if op.startswith("_C::"):
        return CATEGORY_C
    if op.startswith("vllm::"):
        return CATEGORY_VLLM
    if op.startswith("aiter::"):
        return CATEGORY_AITER
    if op.startswith("triton::"):
        return CATEGORY_TRITON
    return CATEGORY_OTHER


def _walk_tensors(value: Any, on_tensor) -> None:
    if not isinstance(value, dict):
        return
    kind = value.get("k")
    if kind == "tensor":
        on_tensor(value)
    elif kind == "list":
        for item in value.get("items", []):
            _walk_tensors(item, on_tensor)
    elif kind == "dict":
        for item in (value.get("items") or {}).values():
            _walk_tensors(item, on_tensor)


def _iter_jsonl(paths: Iterable[str]) -> Iterable[dict]:
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def summarize_directory(in_dir: str) -> dict:
    """Walk a dump directory and return a dashboard-friendly summary dict."""
    trace_paths = sorted(glob.glob(os.path.join(in_dir, "rank*.trace.jsonl")))
    unique_paths = sorted(glob.glob(os.path.join(in_dir, "rank*.unique.jsonl")))

    op_calls: collections.Counter = collections.Counter()
    ranks_seen: collections.Counter = collections.Counter()
    steps_seen: set[int] = set()

    for rec in _iter_jsonl(trace_paths):
        op_calls[rec.get("op", "")] += 1
        if "rank" in rec:
            ranks_seen[rec["rank"]] += 1
        if "step" in rec and rec["step"] is not None:
            steps_seen.add(rec["step"])

    op_sigs: collections.Counter = collections.Counter()
    dtype_counts: collections.Counter = collections.Counter()
    device_counts: collections.Counter = collections.Counter()
    callsite_counts: collections.Counter = collections.Counter()

    def _on_tensor(t: dict) -> None:
        dtype_counts[t.get("dtype", "?")] += 1
        device_counts[t.get("device", "?")] += 1

    for rec in _iter_jsonl(unique_paths):
        op_sigs[rec.get("op", "")] += 1
        for a in rec.get("args", []):
            _walk_tensors(a, _on_tensor)
        for v in (rec.get("kwargs") or {}).values():
            _walk_tensors(v, _on_tensor)
        for o in rec.get("outputs", []) or []:
            _walk_tensors(o, _on_tensor)
        cs = rec.get("callsite")
        if cs:
            callsite_counts[cs] += 1

    total_calls = sum(op_calls.values())
    total_unique = sum(op_sigs.values())
    dedup_ratio = (total_calls / total_unique) if total_unique else 0.0

    categories: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"ops": 0, "calls": 0, "sigs": 0}
    )
    op_to_category: dict[str, str] = {}
    for op in set(op_calls) | set(op_sigs):
        c = categorize_op(op)
        op_to_category[op] = c
        categories[c]["ops"] += 1
        categories[c]["calls"] += op_calls.get(op, 0)
        categories[c]["sigs"] += op_sigs.get(op, 0)

    per_op = []
    for op in sorted(set(op_calls) | set(op_sigs)):
        calls = op_calls.get(op, 0)
        sigs = op_sigs.get(op, 0)
        per_op.append(
            {
                "op": op,
                "category": op_to_category[op],
                "calls": calls,
                "unique_sigs": sigs,
                "dedup_ratio": (calls / sigs) if sigs else 0.0,
            }
        )
    per_op.sort(key=lambda r: (r["calls"], r["unique_sigs"]), reverse=True)

    return {
        "schema": "opscope.summary/1",
        "source_dir": os.path.abspath(in_dir),
        "files": {
            "trace": len(trace_paths),
            "unique": len(unique_paths),
        },
        "totals": {
            "trace_records": total_calls,
            "unique_signatures": total_unique,
            "unique_ops": len(op_calls | op_sigs),
            "dedup_ratio": round(dedup_ratio, 2),
            "ranks": sorted(ranks_seen),
            "steps_min": min(steps_seen) if steps_seen else None,
            "steps_max": max(steps_seen) if steps_seen else None,
            "steps_count": len(steps_seen),
        },
        "categories": dict(categories),
        "dtypes": dict(dtype_counts.most_common()),
        "devices": dict(device_counts.most_common()),
        "top_callsites": dict(callsite_counts.most_common(20)),
        "per_op": per_op,
    }


def summarize_catalog(catalog: dict) -> dict:
    """Same shape as `summarize_directory`, but reads a merged catalog dict.

    `catalog` is the structure produced by `opscope.merge`.
    """
    op_sigs: collections.Counter = collections.Counter()
    op_calls: collections.Counter = collections.Counter()
    dtype_counts: collections.Counter = collections.Counter()
    device_counts: collections.Counter = collections.Counter()
    callsite_counts: collections.Counter = collections.Counter()

    def _on_tensor(t: dict) -> None:
        dtype_counts[t.get("dtype", "?")] += 1
        device_counts[t.get("device", "?")] += 1

    for op, entries in (catalog.get("ops") or {}).items():
        for entry in entries:
            op_sigs[op] += 1
            op_calls[op] += int(entry.get("count", 1))
            for a in entry.get("args", []):
                _walk_tensors(a, _on_tensor)
            for v in (entry.get("kwargs") or {}).values():
                _walk_tensors(v, _on_tensor)
            for o in entry.get("outputs", []) or []:
                _walk_tensors(o, _on_tensor)
            cs = (entry.get("first_seen") or {}).get("callsite")
            if cs:
                callsite_counts[cs] += 1

    total_calls = sum(op_calls.values())
    total_unique = sum(op_sigs.values())
    dedup_ratio = (total_calls / total_unique) if total_unique else 0.0

    categories: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"ops": 0, "calls": 0, "sigs": 0}
    )
    op_to_category: dict[str, str] = {}
    for op in set(op_sigs):
        c = categorize_op(op)
        op_to_category[op] = c
        categories[c]["ops"] += 1
        categories[c]["calls"] += op_calls[op]
        categories[c]["sigs"] += op_sigs[op]

    per_op = []
    for op in sorted(op_sigs):
        calls = op_calls[op]
        sigs = op_sigs[op]
        per_op.append(
            {
                "op": op,
                "category": op_to_category[op],
                "calls": calls,
                "unique_sigs": sigs,
                "dedup_ratio": (calls / sigs) if sigs else 0.0,
            }
        )
    per_op.sort(key=lambda r: (r["calls"], r["unique_sigs"]), reverse=True)

    return {
        "schema": "opscope.summary/1",
        "source_dir": catalog.get("source_dir"),
        "files": {"trace": 0, "unique": 0},
        "totals": {
            "trace_records": total_calls,
            "unique_signatures": total_unique,
            "unique_ops": len(op_sigs),
            "dedup_ratio": round(dedup_ratio, 2),
            "ranks": [],
            "steps_min": None,
            "steps_max": None,
            "steps_count": 0,
        },
        "categories": dict(categories),
        "dtypes": dict(dtype_counts.most_common()),
        "devices": dict(device_counts.most_common()),
        "top_callsites": dict(callsite_counts.most_common(20)),
        "per_op": per_op,
    }


def format_text(summary: dict, top_n: int = 20) -> str:
    """Render `summary` as a human-readable terminal report."""
    out: list[str] = []
    t = summary["totals"]
    out.append(f"=== opscope summary ({summary['source_dir']}) ===")
    out.append(
        f"records={t['trace_records']:,}  unique_sigs={t['unique_signatures']:,}  "
        f"unique_ops={t['unique_ops']}  dedup={t['dedup_ratio']}x"
    )
    if t["ranks"]:
        out.append(f"ranks={t['ranks']}  steps={t['steps_min']}..{t['steps_max']}")
    out.append("")
    out.append("categories:")
    for c, info in sorted(
        summary["categories"].items(), key=lambda kv: kv[1]["sigs"], reverse=True
    ):
        out.append(
            f"  {c:6s}  ops={info['ops']:4d}  unique_sigs={info['sigs']:6d}  "
            f"calls={info['calls']:8d}"
        )
    out.append("")
    out.append(f"top {top_n} ops by call count:")
    for row in summary["per_op"][:top_n]:
        out.append(
            f"  {row['calls']:8d} calls  {row['unique_sigs']:5d} sigs  {row['op']}"
        )
    out.append("")
    if summary["dtypes"]:
        out.append("dtype distribution (tensor count in unique sigs):")
        for d, n in summary["dtypes"].items():
            out.append(f"  {d:>16s}  {n}")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in",
        dest="in_dir",
        help="Dump directory of rank*.jsonl files (default mode)",
    )
    parser.add_argument(
        "--catalog",
        dest="catalog_path",
        help="Merged catalog.json (alternative to --in)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of a human report",
    )
    parser.add_argument("--top", type=int, default=20, help="Top-N op rows to print")
    args = parser.parse_args(argv)

    if not args.in_dir and not args.catalog_path:
        parser.error("provide either --in <dir> or --catalog <path>")

    if args.in_dir:
        summary = summarize_directory(args.in_dir)
    else:
        with open(args.catalog_path, encoding="utf-8") as fh:
            summary = summarize_catalog(json.load(fh))

    if args.json:
        json.dump(summary, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(format_text(summary, top_n=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
