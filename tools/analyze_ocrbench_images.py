#!/usr/bin/env python3
"""Inspect OCRBench image sizes without running model inference.

Run from the VLMEvalKit checkout:
    python tools/analyze_ocrbench_images.py
    python tools/analyze_ocrbench_images.py --max-pixels 2000000 --max-edge 2048

Or examine a local TSV explicitly (no VLMEvalKit import/download required):
    python tools/analyze_ocrbench_images.py --tsv /path/to/OCRBench.tsv

Outputs (default reports/):
    ocrbench_thor_manifest.csv          one row per original question/index
    ocrbench_thor_by_category.csv       KEEP / EXCLUDE / ERROR counts per category
    ocrbench_thor_summary.json          thresholds, distributions, largest images

The manifest ONLY records a candidate filter. This script does not edit the
benchmark dataset, change VLMEvalKit, or guarantee that KEEP samples cannot OOM.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import csv
import hashlib
import io
import json
import math
import os
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import pandas as pd
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency: {exc}. Run this using the VLMEvalKit virtualenv "
        "(pandas and Pillow required)."
    ) from exc

CSV_COLUMNS = [
    "index", "category", "image_count", "width", "height", "max_edge",
    "total_pixels", "image_bytes", "estimated_rgb_mb", "image_format",
    "decision", "reason",
]


def parse_cell(value: Any) -> Any:
    """Normalize optional cells and stringified lists, never execute code."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() in ("nan", "none", "null"):
            return None
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, (tuple, list)):
                    return list(parsed)
            except (ValueError, SyntaxError):
                pass
        return value
    return value


def is_reference(value: Any, by_index: dict[str, Any]) -> bool:
    return isinstance(value, str) and len(value) <= 64 and value in by_index


def resolve_image_reference(value: Any, by_index: dict[str, Any]) -> Any:
    """OCRBench TSV may use another question index in its image cell."""
    value = parse_cell(value)
    if isinstance(value, list):
        return [resolve_image_reference(item, by_index) for item in value]
    seen: set[str] = set()
    while is_reference(value, by_index):
        if value in seen:
            raise ValueError(f"cyclic image reference: {value}")
        seen.add(value)
        value = parse_cell(by_index[value])
    return value


def candidate_image_path(raw: str, roots: list[Path]) -> Path | None:
    """Resolve only existing local files; never fetch remote URLs."""
    path = Path(raw).expanduser()
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def image_header(value: Any, roots: list[Path]) -> dict[str, Any]:
    """Decode compressed bytes if needed, then read PIL header (not pixels)."""
    value = parse_cell(value)
    if not isinstance(value, (str, bytes)):
        raise ValueError(f"unexpected image value type: {type(value).__name__}")

    if isinstance(value, bytes):
        raw = value
        with Image.open(io.BytesIO(raw)) as im:
            width, height, fmt = *im.size, (im.format or "unknown")
        return dict(width=width, height=height, image_bytes=len(raw), image_format=fmt)

    if value.startswith(("http://", "https://")):
        raise ValueError("remote image URL is not fetched; provide local image files")

    local_path = candidate_image_path(value, roots)
    if local_path is not None:
        with Image.open(local_path) as im:
            width, height, fmt = *im.size, (im.format or "unknown")
        return dict(width=width, height=height, image_bytes=local_path.stat().st_size, image_format=fmt)

    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]

    # Avoid copying full decoded pixel arrays: only compressed image bytes are held.
    try:
        raw = base64.b64decode("".join(value.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image is neither a readable file nor valid Base64") from exc

    with Image.open(io.BytesIO(raw)) as im:
        width, height, fmt = *im.size, (im.format or "unknown")
    return dict(width=width, height=height, image_bytes=len(raw), image_format=fmt)


def load_source(args: argparse.Namespace) -> tuple[pd.DataFrame, list[Path], str]:
    if args.tsv is not None:
        tsv_path = args.tsv.expanduser().resolve()
        if not tsv_path.is_file():
            raise FileNotFoundError(f"TSV not found: {tsv_path}")
        data = pd.read_csv(
            tsv_path, sep="\t", dtype=str, keep_default_na=False,
            encoding="utf-8", low_memory=False,
        )
        roots = [tsv_path.parent, tsv_path.parent / "images", Path.cwd()]
        if args.image_root:
            roots.insert(0, args.image_root.expanduser().resolve())
        return data, roots, str(tsv_path)

    # Import from checkout rather than relying on the global working directory.
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from vlmeval.dataset.image_vqa import OCRBench

    # skip_noimg=False means missing/invalid entries are reported as ERROR, not hidden.
    dataset = OCRBench(dataset=args.dataset, skip_noimg=False)
    roots = [Path(dataset.img_root), Path.cwd()]
    if args.image_root:
        roots.insert(0, args.image_root.expanduser().resolve())
    return dataset.data, roots, f"VLMEvalKit:{args.dataset}"


def series_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"min": None, "p50": None, "p90": None, "p95": None,
                "p99": None, "max": None}
    s = pd.Series(values, dtype="float64")
    return {
        "min": int(s.min()), "p50": round(float(s.quantile(0.5)), 2),
        "p90": round(float(s.quantile(0.9)), 2),
        "p95": round(float(s.quantile(0.95)), 2),
        "p99": round(float(s.quantile(0.99)), 2),
        "max": int(s.max()),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], cols: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect OCRBench image dimensions and create a SAFE/EXCLUDE manifest without GPU inference."
    )
    parser.add_argument("--dataset", default="OCRBench", choices=["OCRBench", "OCRBench_MINI"],
                        help="VLMEvalKit dataset name (default: OCRBench)")
    parser.add_argument("--tsv", type=Path, help="Read a local TSV directly instead of constructing VLMEvalKit OCRBench")
    parser.add_argument("--image-root", type=Path, help="Base directory for relative image_path entries")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--prefix", default="ocrbench_thor", help="Output file prefix")
    parser.add_argument("--max-pixels", type=int, default=2_000_000,
                        help="Candidate maximum total image pixels per sample; 0 disables (default: 2000000)")
    parser.add_argument("--max-edge", type=int, default=2048,
                        help="Candidate maximum width/height for any image; 0 disables (default: 2048)")
    parser.add_argument("--top", type=int, default=10,
                        help="Number of largest images to show in console/summary (default: 10)")
    args = parser.parse_args()
    if args.max_pixels < 0 or args.max_edge < 0 or args.top < 0:
        parser.error("--max-pixels, --max-edge, --top must be >= 0")

    print(f"[INFO] Loading OCRBench metadata, mode={'TSV' if args.tsv else 'VLMEvalKit'}", flush=True)
    data, roots, source = load_source(args)
    if "index" not in data:
        raise ValueError("Input dataset has no 'index' column")
    if "image" not in data and "image_path" not in data:
        raise ValueError("Input dataset has neither 'image' nor 'image_path'")

    indices = data["index"].astype(str).tolist()
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate OCRBench index values: cannot create an unambiguous manifest")
    by_index = dict(zip(indices, data["image"].tolist())) if "image" in data else {}

    rows: list[dict[str, Any]] = []
    for n, (_, record) in enumerate(data.iterrows(), start=1):
        index = str(record["index"])
        category = str(record.get("category", "Uncategorized"))
        out: dict[str, Any] = {key: "" for key in CSV_COLUMNS}
        out.update(index=index, category=category, image_count=0, decision="ERROR")
        try:
            img_value = parse_cell(record.get("image")) if "image" in data else None
            if img_value is not None:
                imgs = resolve_image_reference(img_value, by_index)
            else:
                imgs = parse_cell(record.get("image_path"))
            if imgs is None:
                raise ValueError("missing image/image_path")
            if not isinstance(imgs, list):
                imgs = [imgs]
            if not imgs:
                raise ValueError("empty image list")
            info = [image_header(img, roots) for img in imgs]
            total_pixels = sum(item["width"] * item["height"] for item in info)
            max_edge = max(max(item["width"], item["height"]) for item in info)
            total_bytes = sum(item["image_bytes"] for item in info)
            reasons = []
            if args.max_pixels and total_pixels > args.max_pixels:
                reasons.append("MAX_PIXELS")
            if args.max_edge and max_edge > args.max_edge:
                reasons.append("MAX_EDGE")
            out.update(
                image_count=len(info),
                width=max(item["width"] for item in info),
                height=max(item["height"] for item in info),
                max_edge=max_edge,
                total_pixels=total_pixels,
                image_bytes=total_bytes,
                estimated_rgb_mb=round(total_pixels * 3 / (1024 ** 2), 3),
                image_format="|".join(sorted({item["image_format"] for item in info})),
                decision="EXCLUDE" if reasons else "KEEP",
                reason="|".join(reasons),
            )
        except Exception as exc:
            out.update(decision="ERROR", reason=f"{type(exc).__name__}: {exc}"[:240])
        rows.append(out)
        if n % 100 == 0 or n == len(data):
            print(f"[SCAN] {n}/{len(data)}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / f"{args.prefix}_manifest.csv"
    by_category_path = args.output_dir / f"{args.prefix}_by_category.csv"
    summary_path = args.output_dir / f"{args.prefix}_summary.json"
    write_csv(manifest_path, rows, CSV_COLUMNS)

    by_category = defaultdict(Counter)
    for row in rows:
        by_category[row["category"]][row["decision"]] += 1
    cat_rows = []
    for cat, counts in sorted(by_category.items()):
        size = sum(counts.values())
        cat_rows.append(dict(
            category=cat, total=size,
            keep=counts["KEEP"], exclude=counts["EXCLUDE"], error=counts["ERROR"],
            keep_pct=round(100 * counts["KEEP"] / size, 2),
        ))
    write_csv(by_category_path, cat_rows,
              ["category", "total", "keep", "exclude", "error", "keep_pct"])

    valid = [row for row in rows if row["decision"] != "ERROR"]
    top = sorted(valid, key=lambda r: int(r["total_pixels"]), reverse=True)[:args.top]
    counts = Counter(row["decision"] for row in rows)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "thresholds_candidate_not_oom_proven": {
            "max_pixels": args.max_pixels or None,
            "max_edge": args.max_edge or None,
        },
        "total": len(rows),
        "keep": counts["KEEP"], "exclude": counts["EXCLUDE"], "error": counts["ERROR"],
        "coverage_pct": round(100 * counts["KEEP"] / len(rows), 2) if rows else 0,
        "total_pixels": series_summary([int(r["total_pixels"]) for r in valid]),
        "max_edge": series_summary([int(r["max_edge"]) for r in valid]),
        "image_bytes": series_summary([int(r["image_bytes"]) for r in valid]),
        "exclusion_reason_counts": dict(Counter(
            reason for row in rows if row["decision"] == "EXCLUDE"
            for reason in row["reason"].split("|") if reason
        )),
        "largest_images": [{
            "index": row["index"], "category": row["category"],
            "width": row["width"], "height": row["height"],
            "total_pixels": row["total_pixels"], "decision": row["decision"],
        } for row in top],
        "note": ("Original pixel count is a screening proxy, not a measured CUDA memory cost. "
                 "No dataset rows were removed by this script."),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    print("\n=== OCRBench image audit ===")
    print(f"Source: {source}")
    print(f"Total: {len(rows)} | KEEP: {counts['KEEP']} | EXCLUDE: {counts['EXCLUDE']} | ERROR: {counts['ERROR']}")
    print(f"Coverage: {summary['coverage_pct']}%")
    print(f"Pixel distribution: {summary['total_pixels']}")
    print("Largest images (index, width x height, pixels, decision):")
    for row in top:
        print(f"  {row['index']}: {row['width']} x {row['height']}, "
              f"{int(row['total_pixels']):,}, {row['decision']}")
    print(f"Manifest: {manifest_path} (SHA256: {sha256})")
    print(f"Categories: {by_category_path}")
    print(f"Summary: {summary_path}")
    print("[NOTE] This is analysis only; it does NOT filter run.py or establish an OOM-safe limit.")
    if counts["ERROR"]:
        print(f"[WARN] {counts['ERROR']} image(s) could not be inspected. "
              "Treat them as excluded until resolved.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
