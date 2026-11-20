#!/usr/bin/env python3
"""Create three original-image OCRBench *subsets* for Jetson Orin boards.

This is a conservative SCREENING tool, not an OOM predictor or guarantee.
It does NOT resize pixels, alter questions/answers, run CUDA, or patch VLMEvalKit.

Prerequisites:
    1. Run tools/analyze_ocrbench_images.py on the original OCRBench dataset.
    2. Keep reports/ocrbench_thor_manifest.csv (one row per sample).
    3. Run from a VLMEvalKit checkout with OCRBench available (or --source-tsv).

Example:
    python tools/generate_filtered_ocrbench.py \
      --manifest reports/ocrbench_thor_manifest.csv \
      --reference-summary reports/ocrbench_thor_summary.json \
      --out-dir datasets/ocrbench_orin

The generated TSVs contain the original, full-resolution image data for
SELECTED samples only. An image reference to an excluded row is expanded to
its original Base64 payload so the subset remains self-contained.

To run the named datasets in VLMEvalKit, install the accompanying adapter:
    vlmeval/dataset/ocrbench_orin_filtered.py
and register OCRBenchOrinFiltered in vlmeval/dataset/__init__.py.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit("pandas is required; activate the VLMEvalKit virtualenv") from exc


@dataclass(frozen=True)
class Profile:
    name: str
    max_pixels: int
    max_edge: int
    nominal_memory_gb: int


# Deliberately conservative STARTING points, not measured OOM-safe limits.
PROFILES = (
    Profile("OCRBench_OrinAGX64", 2_000_000, 2048, 64),
    Profile("OCRBench_OrinNX16", 750_000, 1280, 16),
    Profile("OCRBench_OrinNano8", 262_144, 768, 8),
)

AUDIT_COLUMNS = (
    "index", "category", "image_count", "width", "height", "max_edge",
    "total_pixels", "image_bytes", "decision", "reason",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing per-sample manifest: {path}\n"
            "Only the category CSV and JSON summary are not sufficient to "
            "determine individual sample IDs. First run "
            "tools/analyze_ocrbench_images.py to create the manifest."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"index", "total_pixels", "max_edge", "decision"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    df["index"] = df["index"].astype(str)
    if df["index"].duplicated().any():
        raise ValueError("Manifest has duplicate index values")
    if not set(df["decision"]).issubset({"KEEP", "EXCLUDE", "ERROR"}):
        raise ValueError("Manifest has unknown decision values")
    for col in ("total_pixels", "max_edge"):
        df[f"_{col}"] = pd.to_numeric(df[col], errors="coerce")
        bad = df.loc[(df["decision"] != "ERROR") &
                     (df[f"_{col}"].isna() | (df[f"_{col}"] <= 0)), "index"]
        if len(bad):
            raise ValueError(f"Invalid {col} in non-error rows: {bad.tolist()[:10]}")
    return df


def load_original_dataset(tsv: Path | None) -> tuple[pd.DataFrame, str]:
    if tsv:
        if not tsv.is_file():
            raise FileNotFoundError(f"Original TSV not found: {tsv}")
        df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False,
                         encoding="utf-8", low_memory=False)
        source = str(tsv.resolve())
    else:
        # Import from the user's VLMEvalKit checkout, never download inside this script.
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            from vlmeval.dataset.image_vqa import OCRBench
        except ImportError as exc:
            raise ImportError(
                "Could not import VLMEvalKit OCRBench. Run inside the checkout "
                "or supply --source-tsv /path/to/OCRBench.tsv"
            ) from exc
        print("[LOAD] VLMEvalKit OCRBench (CPU-side metadata; no CUDA)", flush=True)
        df = OCRBench(dataset="OCRBench", skip_noimg=False).data.copy()
        source = "VLMEvalKit:OCRBench"
    required = {"index", "image", "question", "answer", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Source dataset missing required columns: {sorted(missing)}")
    df["index"] = df["index"].astype(str)
    if df["index"].duplicated().any():
        raise ValueError("Original dataset has duplicate index values")
    return df, source


def parse_images(value: Any) -> Any:
    """Parse stringified image lists without evaluating arbitrary code."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (tuple, list)):
                return list(parsed)
        except (ValueError, SyntaxError):
            pass
    return value


def expand_image_references(data: pd.DataFrame) -> pd.DataFrame:
    """Resolve image-by-index references BEFORE dropping large-image rows.

    OCRBench encodes repeated images as another row's index. Once the referred
    row has been filtered out, these references would otherwise be broken.
    """
    df = data.copy()
    image_map = dict(zip(df["index"], df["image"]))
    keys = set(image_map)

    def resolve(value: Any, seen: set[str]) -> Any:
        value = parse_images(value)
        if isinstance(value, list):
            return [resolve(part, set(seen)) for part in value]
        if isinstance(value, str):
            value = value.strip()
            while len(value) <= 64 and value in keys:
                if value in seen:
                    raise ValueError(f"Cyclic image reference at index {value}")
                seen.add(value)
                value = parse_images(image_map[value])
                if isinstance(value, list):
                    return [resolve(part, set(seen)) for part in value]
                if not isinstance(value, str):
                    raise ValueError("Unsupported value in referenced image cell")
                value = value.strip()
            if not value:
                raise ValueError("Image cell is empty after reference expansion")
            return value
        raise ValueError(f"Unexpected image cell type: {type(value).__name__}")

    expanded = [resolve(value, set()) for value in df["image"]]
    # VLMEvalKit accepts Base64 string or Python-list-string (via toliststr()).
    df["image"] = [repr(v) if isinstance(v, list) else v for v in expanded]
    return df


def evaluate_profile(manifest: pd.DataFrame, profile: Profile) -> pd.DataFrame:
    out = manifest.drop(columns=["_total_pixels", "_max_edge"]).copy()
    reasons = []
    decisions = []
    for rowvals in manifest.to_dict(orient="records"):
        # Ignore original KEEP/EXCLUDE; recompute for the new thresholds.
        reason_parts = []
        if rowvals["decision"] == "ERROR":
            reason_parts.append("AUDIT_ERROR")
            if rowvals.get("reason"):
                reason_parts.append(str(rowvals["reason"]))
            decisions.append("EXCLUDE")
        else:
            if float(rowvals["_total_pixels"]) > profile.max_pixels:
                reason_parts.append("MAX_PIXELS")
            if float(rowvals["_max_edge"]) > profile.max_edge:
                reason_parts.append("MAX_EDGE")
            decisions.append("EXCLUDE" if reason_parts else "KEEP")
        reasons.append("|".join(reason_parts))
    out["decision"] = decisions
    out["reason"] = reasons
    return out


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def category_summary(audit: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category, group in audit.groupby("category", dropna=False, sort=True):
        keep = int((group["decision"] == "KEEP").sum())
        rows.append({
            "category": str(category), "total": len(group), "keep": keep,
            "exclude": len(group) - keep,
            "coverage_pct": round(100 * keep / len(group), 3),
        })
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=Path("reports/ocrbench_thor_manifest.csv"))
    p.add_argument("--source-tsv", type=Path, default=None,
                   help="Original OCRBench.tsv; otherwise use the locally installed VLMEvalKit OCRBench")
    p.add_argument("--out-dir", type=Path, default=Path("datasets/ocrbench_orin"))
    p.add_argument("--reference-summary", type=Path, default=None,
                   help="Optional prior summary JSON; checks the original 2M/2048 audit count")
    p.add_argument("--expected-total", type=int, default=1000,
                   help="Expected original OCRBench sample count (0 disables check)")
    p.add_argument("--smoke-per-category", type=int, default=2,
                   help="Generate a low-pixel-count smoke TSV with N samples per category (default: 2; 0 disables)")
    for label, default_pixels, default_edge in (
        ("agx", 2_000_000, 2048),
        ("nx", 750_000, 1280),
        ("nano", 262_144, 768),
    ):
        p.add_argument(f"--{label}-max-pixels", type=int, default=default_pixels)
        p.add_argument(f"--{label}-max-edge", type=int, default=default_edge)
    args = p.parse_args()
    profiles = (
        Profile("OCRBench_OrinAGX64", args.agx_max_pixels, args.agx_max_edge, 64),
        Profile("OCRBench_OrinNX16", args.nx_max_pixels, args.nx_max_edge, 16),
        Profile("OCRBench_OrinNano8", args.nano_max_pixels, args.nano_max_edge, 8),
    )
    if args.expected_total < 0 or args.smoke_per_category < 0 or any(
        prof.max_pixels <= 0 or prof.max_edge <= 0 for prof in profiles
    ):
        p.error("Expected count must be >= 0; profile thresholds must be positive")
    if not (profiles[0].max_pixels >= profiles[1].max_pixels >= profiles[2].max_pixels and
            profiles[0].max_edge >= profiles[1].max_edge >= profiles[2].max_edge):
        p.error("Profile thresholds must be nested: AGX >= NX >= Nano")

    audit = load_manifest(args.manifest)
    if args.expected_total and len(audit) != args.expected_total:
        raise ValueError(f"Manifest has {len(audit)} rows, expected {args.expected_total}")
    if args.reference_summary:
        ref = json.loads(args.reference_summary.read_text(encoding="utf-8-sig"))
        old_thr = ref.get("thresholds_candidate_not_oom_proven", {})
        if int(ref.get("total", -1)) != len(audit):
            raise ValueError("Prior summary total does not match the manifest")
        if old_thr.get("max_pixels") and old_thr.get("max_edge"):
            check = evaluate_profile(audit, Profile("verification", int(old_thr["max_pixels"]),
                                                    int(old_thr["max_edge"]), 0))
            if int((check["decision"] == "KEEP").sum()) != int(ref.get("keep", -1)):
                raise ValueError("Manifest does not reproduce the reference summary KEEP count")
            print("[CHECK] Reference summary is consistent with the per-image manifest")

    source, source_label = load_original_dataset(args.source_tsv)
    ids_manifest = set(audit["index"])
    ids_source = set(source["index"])
    if ids_manifest != ids_source:
        extra_manifest = sorted(ids_manifest - ids_source)[:8]
        extra_source = sorted(ids_source - ids_manifest)[:8]
        raise ValueError(f"Manifest/source IDs mismatch: manifest-only={extra_manifest}, "
                         f"source-only={extra_source}")
    if len(source) != len(audit):
        raise ValueError("Source/manifest row counts do not match")
    categories = audit.set_index("index")["category"].to_dict() if "category" in audit else {}
    disagreement = [idx for idx, cat in zip(source["index"], source["category"])
                    if categories and categories[idx] != str(cat)]
    if disagreement:
        raise ValueError(f"Source/manifest categories disagree: {disagreement[:8]}")

    print("[CHECK] Expanded repeated-image references before filtering", flush=True)
    source = expand_image_references(source)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "original_dataset": source_label,
        "original_rows": len(source),
        "audit_manifest_sha256": sha256_file(args.manifest),
        "profiles_are_oom_safe": False,
        "notice": (
            "Pixel/edge limits are screening heuristics, NOT verified OOM-safe limits. "
            "Model precision, available RAM, vision token count and device power still matter."
        ),
        "boards": {},
    }
    kept_sets: dict[str, set[str]] = {}

    for profile in profiles:
        selected_audit = evaluate_profile(audit, profile)
        kept = set(selected_audit.loc[selected_audit["decision"] == "KEEP", "index"])
        if not kept:
            raise ValueError(f"No samples pass the filters for {profile.name}")
        subset = source.loc[source["index"].isin(kept)].copy()
        if len(subset) != len(kept):
            raise ValueError(f"Subset row count mismatch for {profile.name}")
        tsv_path = args.out_dir / f"{profile.name}.tsv"
        audit_path = args.out_dir / f"{profile.name}_selection.csv"
        category_path = args.out_dir / f"{profile.name}_by_category.csv"
        subset.to_csv(tsv_path, sep="\t", index=False, encoding="utf-8")
        write_csv(selected_audit, audit_path)
        category = category_summary(selected_audit)
        write_csv(category, category_path)
        smoke_count = 0
        smoke_path = args.out_dir / f"{profile.name}_Smoke.tsv"
        if args.smoke_per_category:
            # Each category contributes its smallest selected images first.
            pool = selected_audit.loc[selected_audit["decision"] == "KEEP"].copy()
            pool["_pixels"] = pd.to_numeric(pool["total_pixels"], errors="raise")
            pool["_edge"] = pd.to_numeric(pool["max_edge"], errors="raise")
            pool = pool.sort_values(["_pixels", "_edge", "index"], kind="stable")
            first_per_category = pool.groupby("category", sort=False).head(args.smoke_per_category)
            smoke_ids = set(first_per_category["index"])
            smoke = subset.loc[subset["index"].isin(smoke_ids)].copy()
            smoke.to_csv(smoke_path, sep="\t", index=False, encoding="utf-8")
            smoke_count = len(smoke)
        n = len(subset)
        metadata["boards"][profile.name] = {
            "memory_gb": profile.nominal_memory_gb,
            "max_pixels": profile.max_pixels,
            "max_edge": profile.max_edge,
            "keep": n,
            "exclude": len(audit) - n,
            "coverage_pct": round(100 * n / len(audit), 3),
            "tsv_file": tsv_path.name,
            "tsv_sha256": sha256_file(tsv_path),
            "selection_file": audit_path.name,
            "selection_sha256": sha256_file(audit_path),
            "by_category_file": category_path.name,
            "smoke_file": smoke_path.name if args.smoke_per_category else None,
            "smoke_count": smoke_count,
        }
        kept_sets[profile.name] = kept
        print(f"[GENERATED] {profile.name}: KEEP={n}/{len(audit)}, "
              f"EXCLUDE={len(audit)-n}, limit={profile.max_pixels}px / edge={profile.max_edge}")
        print(f"            {tsv_path}")
        if args.smoke_per_category:
            print(f"[SMOKE] {profile.name}_Smoke: {smoke_count} small-image samples "
                  f"across categories; {smoke_path}")

    agx, nx, nano = (kept_sets[x.name] for x in profiles)
    if not (nano <= nx <= agx):
        raise AssertionError("Nested subset property violated")
    common_ids = [idx for idx in source["index"] if idx in nano]
    common_path = args.out_dir / "OCRBench_OrinCommon8_indices.txt"
    common_path.write_text("\n".join(common_ids) + "\n", encoding="utf-8")
    metadata["common_subset"] = {
        "shared_among": [x.name for x in profiles],
        "count": len(common_ids),
        "index_list": common_path.name,
        "note": "The common subset is identical to OCRBench_OrinNano8 with nested limits.",
    }
    metadata_path = args.out_dir / "ocrbench_orin_profiles.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"[DONE] Summary: {metadata_path}")
    print("[NOTE] These are original-image subsets; they do not guarantee OOM prevention.")
    print("[NOTE] Do not compare their subset accuracy to the official 1000-image OCRBench score.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
