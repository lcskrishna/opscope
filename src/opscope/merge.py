"""CLI: merge per-rank JSONL dumps into a single deduplicated catalog.

Usage::

    python -m opscope.merge --in /tmp/opscope_dumps/<run_id> --out catalog.json

The output catalog groups records by op name and lists unique input
signatures. Each entry retains a sample record so callers (e.g. the test
generator) can read shape/dtype/device fields directly without re-parsing
the signature.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Iterable


def _iter_jsonl_files(in_dir: str, source: str) -> Iterable[str]:
    if source == "unique":
        patterns = ["rank*.unique.jsonl"]
    elif source == "trace":
        patterns = ["rank*.trace.jsonl"]
    else:
        patterns = ["rank*.unique.jsonl", "rank*.trace.jsonl"]

    seen: set[str] = set()
    for pat in patterns:
        for path in sorted(glob.glob(os.path.join(in_dir, pat))):
            if path in seen:
                continue
            seen.add(path)
            yield path


def _record_signature(record: dict) -> tuple:
    def norm(item: Any) -> Any:
        if not isinstance(item, dict):
            return ("v", item)
        kind = item.get("k")
        if kind == "tensor":
            return ("T", tuple(item.get("shape", [])), item.get("dtype"), item.get("device"))
        if kind == "scalar":
            return ("s", item.get("value"))
        if kind == "list":
            return ("L", tuple(norm(x) for x in item.get("items", [])))
        if kind == "dict":
            items = item.get("items", {}) or {}
            return ("D", tuple(sorted((k, norm(v)) for k, v in items.items())))
        if kind == "dtype":
            return ("dt", item.get("value"))
        if kind == "device":
            return ("dv", item.get("value"))
        return (kind, item.get("value"))

    args_sig = tuple(norm(a) for a in record.get("args", []))
    kwargs = record.get("kwargs", {}) or {}
    kwargs_sig = tuple(sorted((k, norm(v)) for k, v in kwargs.items()))
    # `kind` keeps triton launches from accidentally collapsing with same-named
    # dispatcher ops; `grid` (if present) ensures different launch shapes of
    # the same kernel land in different catalog entries.
    record_kind = record.get("kind", "op")
    grid = record.get("grid")
    grid_key: Any = tuple(grid) if isinstance(grid, list) else grid
    return (record.get("op", ""), record_kind, args_sig, kwargs_sig, grid_key)


def merge_directory(in_dir: str, source: str = "auto") -> dict:
    """Walk per-rank JSONL files in `in_dir` and return a catalog dict."""
    catalog: dict[str, dict[tuple, dict]] = {}
    total_records = 0
    skipped = 0

    for path in _iter_jsonl_files(in_dir, source):
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                total_records += 1

                op = record.get("op", "")
                if not op:
                    continue
                sig = _record_signature(record)
                op_bucket = catalog.setdefault(op, {})
                if sig not in op_bucket:
                    entry = {
                        "args": record.get("args", []),
                        "kwargs": record.get("kwargs", {}),
                        "outputs": record.get("outputs", []),
                        "first_seen": {
                            "rank": record.get("rank"),
                            "step": record.get("step"),
                            "callsite": record.get("callsite"),
                        },
                        "count": 1,
                    }
                    if record.get("kind") == "triton":
                        entry["kind"] = "triton"
                        if record.get("grid") is not None:
                            entry["grid"] = record.get("grid")
                        if record.get("meta") is not None:
                            entry["meta"] = record.get("meta")
                    op_bucket[sig] = entry
                else:
                    op_bucket[sig]["count"] += 1

    ops_out: dict[str, list[dict]] = {}
    triton_ops_count = 0
    triton_sigs_count = 0
    for op, bucket in catalog.items():
        ops_out[op] = list(bucket.values())
        if op.startswith("triton::"):
            triton_ops_count += 1
            triton_sigs_count += len(bucket)

    return {
        "schema": "opscope.catalog/1",
        "source_dir": os.path.abspath(in_dir),
        "source": source,
        "total_records": total_records,
        "skipped_lines": skipped,
        "unique_ops": len(ops_out),
        "unique_signatures": sum(len(v) for v in ops_out.values()),
        "triton_kernels": triton_ops_count,
        "triton_signatures": triton_sigs_count,
        "ops": ops_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="in_dir", required=True, help="Directory of rank*.jsonl files")
    parser.add_argument("--out", dest="out_path", required=True, help="Catalog JSON path to write")
    parser.add_argument(
        "--source",
        choices=("auto", "unique", "trace"),
        default="auto",
        help="Which per-rank files to merge (default: auto = prefer unique, fall back to trace)",
    )
    args = parser.parse_args(argv)

    catalog = merge_directory(args.in_dir, args.source)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)) or ".", exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2)

    print(
        f"opscope.merge: {catalog['unique_ops']} ops / "
        f"{catalog['unique_signatures']} unique signatures "
        f"from {catalog['total_records']} records -> {args.out_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
