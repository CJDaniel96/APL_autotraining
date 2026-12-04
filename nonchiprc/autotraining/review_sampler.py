"""Sample production inference results into a folder-based human review queue."""

# 從推論結果抽 NG、Threshold 附近、OK 三種類型影像

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from production_config import load_production_config
from production_registry import load_registry, review_cycle_lookup

HISTORY_FIELDS = (
    "sampling_run_id",
    "sampled_at_utc",
    "product",
    "component",
    "backend",
    "model_version",
    "image_sha256",
    "sampling_bucket",
    "score",
    "threshold_at_sampling",
    "decision",
    "source_image_path",
    "source_predictions_csv",
    "queue_path",
)


def lifecycle_lookup(
    registry_path: Path,
) -> dict[tuple[str, str, str, str], dict[str, str]]:
    lookup: dict[tuple[str, str, str, str], dict[str, str]] = {}
    registry = load_registry(registry_path)
    for unit in registry.get("models", {}).values():
        identity = unit.get("identity") or {}
        product = str(identity.get("product") or "")
        component = str(identity.get("component") or "")
        backend = str(unit.get("backend") or "").lower()
        for version in unit.get("versions") or []:
            version_id = str(version.get("version_id") or "")
            lookup[(product, component, backend, version_id)] = {
                "threshold_status": str(
                    version.get("threshold_status") or "CALIBRATING"
                ),
                "stable_status": str(
                    version.get("stable_status") or "COLLECTING"
                ),
                "deployment_status": str(
                    version.get("deployment_status") or "SHADOW"
                ),
            }
    return lookup


def prioritize_calibrating_rows(
    rows: list[dict[str, Any]],
    lifecycle: dict[tuple[str, str, str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """Annotate lifecycle priority without removing lower-priority rows.

    Priority 0 calibrates Threshold, priority 1 accumulates Stable, and priority 2
    keeps a small production-monitoring sample whenever the higher tiers leave room.
    ``fair_pick`` exhausts an available higher tier before filling from the next one.
    """

    for row in rows:
        key = (
            str(row.get("product") or ""),
            str(row.get("component") or ""),
            str(row.get("backend") or "").lower(),
            str(row.get("model_version") or ""),
        )
        state = lifecycle.get(key, {})
        threshold_status = str(
            state.get("threshold_status") or "CALIBRATING"
        ).upper()
        stable_status = str(state.get("stable_status") or "COLLECTING").upper()
        if threshold_status != "READY":
            priority = 0
        elif stable_status != "READY":
            priority = 1
        else:
            priority = 2
        row["_lifecycle_priority"] = priority
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--inference-root",
        type=Path,
        nargs="+",
        required=True,
        help="One or more daily/shift result folders, or predictions.csv files.",
    )
    parser.add_argument("--run-id")
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--transactional", action="store_true", help=argparse.SUPPRESS
    )
    return parser.parse_args(argv)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_part(value: object, fallback: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip())
    text = text.rstrip(" .")
    return text or fallback


def normalize_production_date(value: object) -> str:
    text = str(value or "").strip()
    match = re.fullmatch(r"(20\d{2})[-_/]?(\d{2})[-_/]?(\d{2})", text)
    return (
        f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else ""
    )


def resolve_production_date(
    raw: dict[str, Any], summary: dict[str, Any], csv_path: Path, source: Path
) -> str:
    """Resolve a production date from metadata or exact date folder names."""

    candidates: list[object] = [
        raw.get("production_date"),
        summary.get("production_date"),
    ]
    summary_input = str(summary.get("input") or "").strip()
    if summary_input:
        candidates.append(Path(summary_input).name)
    candidates.append(csv_path.parent.name)
    candidates.extend(parent.name for parent in source.parents)
    for candidate in candidates:
        date = normalize_production_date(candidate)
        if date:
            return date
    return ""


def resolve_review_cycle(
    row: dict[str, Any], lookup: dict[tuple[str, str, str, str], str]
) -> str:
    key = (
        str(row.get("product") or ""),
        str(row.get("component") or ""),
        str(row.get("backend") or "").lower(),
        str(row.get("model_version") or ""),
    )
    try:
        return lookup[key]
    except KeyError as exc:
        raise RuntimeError(
            "prediction model version is not present in the production registry: "
            + "/".join(key)
        ) from exc


def prediction_csvs(roots: Iterable[Path]) -> list[Path]:
    found: set[Path] = set()
    for item in roots:
        path = item.resolve()
        if path.is_file():
            if path.name.lower() == "predictions.csv":
                found.add(path)
            continue
        if path.is_dir():
            found.update(
                file.resolve() for file in path.rglob("predictions.csv")
            )
    return sorted(found)


def read_summary(csv_path: Path) -> dict[str, Any]:
    summary_path = csv_path.with_name("summary.json")
    if not summary_path.is_file():
        return {}
    try:
        value = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def identity_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row["product"]),
        str(row["component"]),
        str(row["backend"]),
        str(row["model_version"]),
        str(row["image_sha256"]),
    )


def unit_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["product"]), str(row["component"]), str(row["backend"])


def load_predictions(
    paths: Iterable[Path],
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for csv_path in paths:
        summary = read_summary(csv_path)
        try:
            stream = csv_path.open("r", encoding="utf-8-sig", newline="")
        except OSError as exc:
            warnings.append(f"cannot read {csv_path}: {exc}")
            continue
        with stream:
            for line_number, raw in enumerate(csv.DictReader(stream), start=2):
                try:
                    product = str(
                        raw.get("product") or summary.get("product") or ""
                    ).strip()
                    component = str(
                        raw.get("component") or summary.get("component") or ""
                    ).strip()
                    backend = str(
                        raw.get("backend") or summary.get("backend") or ""
                    ).strip()
                    model_version = str(
                        raw.get("model_version")
                        or summary.get("model_version")
                        or ""
                    ).strip()
                    if not all((product, component, backend, model_version)):
                        raise ValueError(
                            "missing product/component/backend/model_version"
                        )
                    source = Path(str(raw.get("path") or "").strip())
                    if not source.is_absolute():
                        source = (csv_path.parent / source).resolve()
                    else:
                        source = source.resolve()
                    if not source.is_file():
                        raise FileNotFoundError(source)
                    score = float(raw.get("decision_score", ""))
                    threshold_text = raw.get("decision_threshold")
                    if threshold_text in (None, "", "None"):
                        threshold_text = summary.get("threshold")
                    threshold = float(threshold_text)
                    if not math.isfinite(score) or not math.isfinite(threshold):
                        raise ValueError("score or threshold is not finite")
                    image_hash = (
                        str(raw.get("image_sha256") or "").strip().lower()
                    )
                    if not re.fullmatch(r"[0-9a-f]{64}", image_hash):
                        image_hash = sha256_file(source)
                    decision = str(raw.get("decision") or "").strip().upper()
                    if decision not in {"OK", "NG"}:
                        decision = "NG" if score >= threshold else "OK"
                    production_date = resolve_production_date(
                        raw, summary, csv_path, source
                    )
                    row: dict[str, Any] = {
                        "product": product,
                        "component": component,
                        "backend": backend,
                        "model_version": model_version,
                        "image_sha256": image_hash,
                        "score": score,
                        "threshold_at_sampling": threshold,
                        "decision": decision,
                        "production_date": production_date,
                        "source_image_path": str(source),
                        "source_predictions_csv": str(csv_path),
                        "inference_time_utc": str(
                            raw.get("inference_time_utc") or ""
                        ),
                    }
                    key = identity_key(row)
                    if key not in seen:
                        seen.add(key)
                        rows.append(row)
                except (OSError, TypeError, ValueError) as exc:
                    warnings.append(f"skip {csv_path}:{line_number}: {exc}")
    return rows, warnings


def load_sampling_history(
    history_path: Path,
) -> tuple[
    set[tuple[str, str, str, str, str]],
    dict[tuple[str, str, str], int],
]:
    if not history_path.is_file():
        return set(), {}
    with history_path.open("r", encoding="utf-8-sig", newline="") as stream:
        sampled: set[tuple[str, str, str, str, str]] = set()
        unit_totals: dict[tuple[str, str, str], int] = defaultdict(int)
        for row in csv.DictReader(stream):
            key = (
                str(row.get("product", "")),
                str(row.get("component", "")),
                str(row.get("backend", "")),
                str(row.get("model_version", "")),
                str(row.get("image_sha256", "")),
            )
            if key not in sampled:
                sampled.add(key)
                unit_totals[key[:3]] += 1
    return sampled, dict(unit_totals)


def load_sampled_keys(
    history_path: Path,
) -> set[tuple[str, str, str, str, str]]:
    """Backward-compatible view used by callers that only need deduplication."""

    return load_sampling_history(history_path)[0]


def quota_targets(total: int, ratios: list[float]) -> list[int]:
    if total <= 0:
        return [0] * len(ratios)
    if any(value < 0.0 or not math.isfinite(value) for value in ratios):
        raise ValueError(
            "review sampling ratios must be finite and non-negative"
        )
    ratio_sum = sum(ratios)
    if ratio_sum <= 0.0:
        raise ValueError("at least one review sampling ratio must be positive")
    raw = [total * value / ratio_sum for value in ratios]
    result = [int(math.floor(value)) for value in raw]
    for index in sorted(
        range(len(raw)), key=lambda item: raw[item] - result[item], reverse=True
    )[: total - sum(result)]:
        result[index] += 1
    return result


def fair_pick(
    candidates: list[dict[str, Any]],
    limit: int,
    selected_keys: set[tuple[str, str, str, str, str]],
    unit_counts: dict[tuple[str, str, str], int],
    max_per_component: int,
    historical_unit_counts: dict[tuple[str, str, str], int] | None = None,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        if identity_key(row) not in selected_keys:
            groups[unit_key(row)].append(row)
    for rows in groups.values():
        rows.sort(key=lambda row: int(row.get("_lifecycle_priority", 0)))
    picked: list[dict[str, Any]] = []
    while len(picked) < limit:
        history = historical_unit_counts or {}
        available_units = [
            unit
            for unit, rows in groups.items()
            if rows and unit_counts[unit] < max_per_component
        ]
        if not available_units:
            break
        best_priority = min(
            int(groups[unit][0].get("_lifecycle_priority", 0))
            for unit in available_units
        )
        ordered_units = sorted(
            (
                unit
                for unit in available_units
                if int(groups[unit][0].get("_lifecycle_priority", 0))
                == best_priority
            ),
            key=lambda unit: (history.get(unit, 0) + unit_counts[unit], unit),
        )
        progressed = False
        for unit in ordered_units:
            if len(picked) >= limit:
                break
            if unit_counts[unit] >= max_per_component or not groups[unit]:
                continue
            row = groups[unit].pop(0)
            key = identity_key(row)
            if key in selected_keys:
                continue
            selected_keys.add(key)
            unit_counts[unit] += 1
            picked.append(row)
            progressed = True
        if not progressed:
            break
    return picked


def select_rows(
    rows: list[dict[str, Any]],
    max_per_run: int,
    max_per_component: int,
    ratios: list[float],
    near_margin: float,
    seed: int,
    historical_unit_counts: dict[tuple[str, str, str], int] | None = None,
) -> list[tuple[dict[str, Any], str]]:
    if max_per_run <= 0 or max_per_component <= 0:
        raise ValueError("review sampling limits must be positive")
    if near_margin < 0.0 or not math.isfinite(near_margin):
        raise ValueError(
            "near_threshold_relative_margin must be finite and non-negative"
        )
    total = min(max_per_run, len(rows))
    near_target, ng_target, ok_target = quota_targets(total, ratios)
    rng = random.Random(seed)
    selected_keys: set[tuple[str, str, str, str, str]] = set()
    unit_counts: dict[tuple[str, str, str], int] = defaultdict(int)

    for row in rows:
        threshold = float(row["threshold_at_sampling"])
        row["_relative_margin"] = abs(float(row["score"]) - threshold) / max(
            abs(threshold), 1e-12
        )
    near = [
        row for row in rows if float(row["_relative_margin"]) <= near_margin
    ]
    near.sort(
        key=lambda row: (float(row["_relative_margin"]), identity_key(row))
    )
    below = [
        row
        for row in near
        if float(row["score"]) < float(row["threshold_at_sampling"])
    ]
    above = [
        row
        for row in near
        if float(row["score"]) >= float(row["threshold_at_sampling"])
    ]
    lower_target = near_target // 2
    upper_target = near_target - lower_target
    picked_near = fair_pick(
        below,
        lower_target,
        selected_keys,
        unit_counts,
        max_per_component,
        historical_unit_counts,
    )
    picked_near += fair_pick(
        above,
        upper_target,
        selected_keys,
        unit_counts,
        max_per_component,
        historical_unit_counts,
    )
    if len(picked_near) < near_target:
        picked_near += fair_pick(
            near,
            near_target - len(picked_near),
            selected_keys,
            unit_counts,
            max_per_component,
            historical_unit_counts,
        )

    ng = [row for row in rows if row["decision"] == "NG"]
    ok = [row for row in rows if row["decision"] == "OK"]
    rng.shuffle(ng)
    rng.shuffle(ok)
    picked_ng = fair_pick(
        ng,
        ng_target,
        selected_keys,
        unit_counts,
        max_per_component,
        historical_unit_counts,
    )
    picked_ok = fair_pick(
        ok,
        ok_target,
        selected_keys,
        unit_counts,
        max_per_component,
        historical_unit_counts,
    )

    selected: list[tuple[dict[str, Any], str]] = [
        *((row, "near_threshold") for row in picked_near),
        *((row, "predicted_NG") for row in picked_ng),
        *((row, "predicted_OK") for row in picked_ok),
    ]
    remaining = total - len(selected)
    if remaining > 0:
        for candidates, bucket in (
            (near, "near_threshold"),
            (ng, "predicted_NG"),
            (ok, "predicted_OK"),
        ):
            extra = fair_pick(
                candidates,
                remaining,
                selected_keys,
                unit_counts,
                max_per_component,
                historical_unit_counts,
            )
            selected.extend((row, bucket) for row in extra)
            remaining = total - len(selected)
            if remaining <= 0:
                break
    return selected


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in HISTORY_FIELDS}
            for row in rows
        )


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(HISTORY_FIELDS) + [
        "production_date",
        "review_cycle",
        "review_ok_dir",
        "review_ng_dir",
        "inference_time_utc",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".review-" + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in fields} for row in rows
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def commit_history(path, additions):
    """The old CSV or the complete new CSV survives a process/PC interruption."""
    previous = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            previous = list(csv.DictReader(stream))
    known = {identity_key(row) for row in previous}
    for row in additions:
        if identity_key(row) not in known:
            previous.append(row)
            known.add(identity_key(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".review-" + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=HISTORY_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in HISTORY_FIELDS}
            for row in previous
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    production = load_production_config(args.config)
    settings = production.review_sampling
    max_per_run = int(settings.get("max_per_run", 300))
    max_per_component = int(settings.get("max_per_component", 10))
    ratios = [
        float(settings.get("near_threshold_ratio", 0.4)),
        float(settings.get("predicted_ng_ratio", 0.3)),
        float(settings.get("predicted_ok_ratio", 0.3)),
    ]
    near_margin = float(settings.get("near_threshold_relative_margin", 0.1))
    csv_paths = prediction_csvs(args.inference_root)
    if not csv_paths:
        raise RuntimeError(
            "no predictions.csv found under the supplied inference roots"
        )
    rows, warnings = load_predictions(csv_paths)
    from fixed_holdout import excluded_keys, key as holdout_key

    excluded = excluded_keys(production)
    rows = [row for row in rows if holdout_key(row) not in excluded]
    cycle_lookup = review_cycle_lookup(production.registry_path)
    for row in rows:
        row["review_cycle"] = resolve_review_cycle(row, cycle_lookup)
    history_path = production.review_queue_root / "sampling_history.csv"
    sampled, historical_unit_counts = load_sampling_history(history_path)
    eligible = [row for row in rows if identity_key(row) not in sampled]
    if bool(settings.get("prioritize_calibrating", True)):
        eligible = prioritize_calibrating_rows(
            eligible, lifecycle_lookup(production.registry_path)
        )
    selected = select_rows(
        eligible,
        max_per_run,
        max_per_component,
        ratios,
        near_margin,
        args.seed,
        historical_unit_counts,
    )
    undated = [
        row for row, _bucket in selected if not row.get("production_date")
    ]
    if undated:
        examples = ", ".join(
            str(row.get("source_predictions_csv") or "") for row in undated[:3]
        )
        raise RuntimeError(
            "selected predictions are missing production_date; rerun daily inference "
            "with --production-date YYYY-MM-DD. Examples: " + examples
        )
    run_id = safe_part(
        args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "review",
    )
    sampled_at = utc_now()
    manifest_rows: list[dict[str, Any]] = []
    for row, bucket in selected:
        source = Path(str(row["source_image_path"]))
        queue_date_root = (
            production.review_queue_root
            / safe_part(row["product"], "product")
            / safe_part(row["component"], "component")
            / safe_part(row["review_cycle"], "cycle")
            / str(row["production_date"])
        )
        queue_dir = queue_date_root / bucket
        destination = queue_dir / (
            f"{str(row['image_sha256'])[:12]}__{safe_part(source.name, 'image')}"
        )
        review_base = (
            production.review_root
            / safe_part(row["product"], "product")
            / safe_part(row["component"], "component")
            / safe_part(row["review_cycle"], "cycle")
        )
        review_ok_dir = review_base / "OK" / str(row["production_date"])
        review_ng_dir = review_base / "NG" / str(row["production_date"])
        manifest_row = {
            **row,
            "sampling_run_id": run_id,
            "sampled_at_utc": sampled_at,
            "sampling_bucket": bucket,
            "queue_path": str(destination),
            "review_ok_dir": str(review_ok_dir),
            "review_ng_dir": str(review_ng_dir),
        }
        manifest_rows.append(manifest_row)

    if args.transactional and not args.dry_run:
        from inference_recovery import atomic_json, checksum

        plan_path = production.review_queue_root / "_plans" / (run_id + ".json")
        identity = hashlib.sha256(
            json.dumps(
                [
                    [
                        identity_key(row),
                        row["score"],
                        row["threshold_at_sampling"],
                        row["decision"],
                        row["production_date"],
                        row["source_image_path"],
                    ]
                    for row in rows
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            if plan["identity"] != identity:
                raise ValueError("Review recovery predictions changed")
            manifest_rows = plan["rows"]
        else:
            atomic_json(plan_path, dict(identity=identity, rows=manifest_rows))
    if not args.dry_run:
        for row in manifest_rows:
            source, destination = Path(row["source_image_path"]), Path(
                row["queue_path"]
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            Path(row["review_ok_dir"]).mkdir(parents=True, exist_ok=True)
            Path(row["review_ng_dir"]).mkdir(parents=True, exist_ok=True)
            from immutable_image_storage import enabled as share_enabled, store as store_image

            if share_enabled(production, source):
                if args.transactional and destination.exists():
                    from immutable_image_storage import checksum

                    if checksum(destination) != row["image_sha256"]:
                        raise ValueError("Review recovery destination changed")
                else:
                    store_image(source, destination, row["image_sha256"])
            elif args.transactional:
                if destination.exists():
                    if checksum(destination) != row["image_sha256"]:
                        raise ValueError("Review recovery destination changed")
                else:
                    temporary = destination.with_name(
                        ".review-" + uuid.uuid4().hex + ".tmp"
                    )
                    shutil.copy2(source, temporary)
                    if checksum(temporary) != row["image_sha256"]:
                        raise ValueError("Review source image changed")
                    os.replace(temporary, destination)
            else:
                shutil.copy2(source, destination)

    if not args.dry_run and manifest_rows:
        write_manifest(
            production.review_queue_root / "_manifests" / f"{run_id}.csv",
            manifest_rows,
        )
        grouped_manifests: dict[Path, list[dict[str, Any]]] = defaultdict(list)
        for row in manifest_rows:
            date_root = (
                production.review_queue_root
                / safe_part(row["product"], "product")
                / safe_part(row["component"], "component")
                / safe_part(row["review_cycle"], "cycle")
                / str(row["production_date"])
            )
            grouped_manifests[date_root].append(row)
        for date_root, date_rows in grouped_manifests.items():
            write_manifest(
                date_root / f"review_manifest__{run_id}.csv", date_rows
            )
        if args.transactional:
            commit_history(history_path, manifest_rows)
        else:
            append_csv(history_path, manifest_rows)

    counts: dict[str, int] = defaultdict(int)
    if args.transactional:
        for row in manifest_rows:
            counts[row["sampling_bucket"]] += 1
    else:
        for _, bucket in selected:
            counts[bucket] += 1
    print(
        "review sampling: "
        f"csv={len(csv_paths)} rows={len(rows)} eligible={len(eligible)} "
        f"already_sampled={len(rows) - len(eligible)} selected={len(manifest_rows)} "
        f"near={counts['near_threshold']} ng={counts['predicted_NG']} "
        f"ok={counts['predicted_OK']} dry_run={args.dry_run}",
        flush=True,
    )
    for warning in warnings:
        print(f"warning: {warning}", flush=True)


if __name__ == "__main__":
    main()
