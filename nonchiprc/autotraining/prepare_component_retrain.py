"""Prepare a deterministic Hard-OK split for one component retraining cycle.

Only images predicted NG by the source model and confirmed OK by a human are
eligible for model adaptation. The configured fraction is materialized below
``OK/retrain``; the remainder and every other confirmed label stay outside the
training set and are recorded for candidate threshold calibration/comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from production_config import load_production_config
from production_ingest import IMAGE_SUFFIXES, safe_part
from production_registry import identity_dict, resolve_component_version

MANIFEST_FIELDS = [
    "source_type",
    "product",
    "component",
    "source_backend",
    "source_model_version",
    "source_review_cycle",
    "review_date",
    "human_label",
    "prediction_at_sampling",
    "sampling_bucket",
    "score_at_sampling",
    "split_assignment",
    "source_path",
    "destination_path",
    "content_sha256",
    "materialization_status",
]


@dataclass(frozen=True)
class ReviewRecord:
    human_label: str
    review_date: str
    path: Path
    content_sha256: str
    prediction_at_sampling: str = ""
    sampling_bucket: str = ""
    score_at_sampling: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument(
        "--component",
        required=True,
        help="exact model unit such as U0200__top; a physical name is accepted if unique",
    )
    parser.add_argument(
        "--source-model-role",
        choices=("auto", "active", "candidate"),
        default="auto",
        help="auto uses a candidate when present, otherwise the active version",
    )
    parser.add_argument(
        "--cycle", action="append", help="optional review cycle filter"
    )
    parser.add_argument(
        "--date", action="append", help="optional YYYY-MM-DD filter"
    )
    parser.add_argument(
        "--max-per-date",
        type=int,
        default=0,
        help="0 keeps every new Hard OK; otherwise caps eligible Hard OK per date",
    )
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--file-action", choices=("copy", "hardlink"), default=None
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def find_named_directory(root: Path, name: str, kind: str) -> Path:
    if not root.is_dir():
        raise NotADirectoryError(root)
    wanted = safe_part(name).casefold()
    matches = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.casefold() == wanted
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"could not resolve one {kind} {name!r} below {root}"
        )
    return matches[0].resolve()


def resolve_component_directory(product_root: Path, requested: str) -> Path:
    wanted = safe_part(requested).casefold()
    exact = [
        path
        for path in product_root.iterdir()
        if path.is_dir() and path.name.casefold() == wanted
    ]
    if len(exact) == 1:
        return exact[0].resolve()
    physical = wanted.rsplit("__", 1)[0]
    candidates = [
        path
        for path in product_root.iterdir()
        if path.is_dir() and path.name.casefold().rsplit("__", 1)[0] == physical
    ]
    if len(candidates) == 1:
        return candidates[0].resolve()
    choices = ", ".join(sorted(path.name for path in candidates)) or "none"
    raise RuntimeError(
        f"component {requested!r} is missing or ambiguous; pass an exact model unit. "
        f"choices: {choices}"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source_model(
    production: Any,
    product: str,
    component: str,
    role: str,
) -> tuple[str, Path, dict[str, Any]]:
    identity = identity_dict(product, component)
    preferred = production.backend_for(component)
    normalized = str(role or "auto").lower()
    if normalized == "auto":
        try:
            return resolve_component_version(
                production.registry_path,
                identity,
                role="candidate",
                preferred_backend=preferred,
            )
        except KeyError:
            normalized = "active"
    return resolve_component_version(
        production.registry_path,
        identity,
        role=normalized,
        preferred_backend=preferred,
    )


def list_labeled_reviews(
    component_root: Path,
    source_cycle: str,
    cycles: list[str] | None = None,
    dates: list[str] | None = None,
) -> list[ReviewRecord]:
    cycle_filter = {safe_part(value).casefold() for value in cycles or []}
    if cycle_filter and safe_part(source_cycle).casefold() not in cycle_filter:
        return []
    date_filter = {str(value).strip() for value in dates or []}
    cycle_root = component_root / source_cycle
    if not cycle_root.is_dir() and source_cycle == "initial":
        cycle_root = component_root
    by_hash: dict[str, ReviewRecord] = {}
    for label in ("OK", "NG"):
        label_root = cycle_root / label
        if not label_root.is_dir():
            continue
        for path in sorted(label_root.rglob("*")):
            if (
                not path.is_file()
                or path.suffix.casefold() not in IMAGE_SUFFIXES
            ):
                continue
            relative = path.relative_to(label_root)
            review_date = (
                relative.parts[0] if len(relative.parts) > 1 else "undated"
            )
            if date_filter and review_date not in date_filter:
                continue
            digest = file_sha256(path)
            existing = by_hash.get(digest)
            if existing is not None and existing.human_label != label:
                raise RuntimeError(
                    f"conflicting human labels for image {digest}: "
                    f"{existing.path} and {path}"
                )
            by_hash.setdefault(
                digest,
                ReviewRecord(label, review_date, path.resolve(), digest),
            )
    return sorted(
        by_hash.values(), key=lambda row: (row.review_date, row.content_sha256)
    )


def load_sampling_index(
    history_path: Path,
    *,
    product: str,
    component: str,
    backend: str,
    model_version: str,
) -> dict[str, dict[str, str]]:
    if not history_path.is_file():
        return {}
    output: dict[str, dict[str, str]] = {}
    with history_path.open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if str(row.get("product") or "").casefold() != product.casefold():
                continue
            if (
                str(row.get("component") or "").casefold()
                != component.casefold()
            ):
                continue
            if str(row.get("backend") or "").casefold() != backend.casefold():
                continue
            if str(row.get("model_version") or "") != model_version:
                continue
            digest = str(row.get("image_sha256") or "").strip().lower()
            if digest:
                output[digest] = row
    return output


def annotate_reviews(
    rows: list[ReviewRecord], sampling: dict[str, dict[str, str]]
) -> list[ReviewRecord]:
    output: list[ReviewRecord] = []
    for row in rows:
        sampled = sampling.get(row.content_sha256, {})
        output.append(
            ReviewRecord(
                row.human_label,
                row.review_date,
                row.path,
                row.content_sha256,
                str(sampled.get("decision") or "").strip().upper(),
                str(sampled.get("sampling_bucket") or ""),
                str(sampled.get("score") or ""),
            )
        )
    return output


def training_hashes(ok_root: Path) -> set[str]:
    if not ok_root.is_dir():
        return set()
    return {
        file_sha256(path)
        for path in ok_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    }


def prior_split_assignments(
    manifest_root: Path, source_model_version: str
) -> dict[str, str]:
    """Keep a prior holdout out of training on retries of the same model cycle."""

    assignments: dict[str, str] = {}
    if not manifest_root.is_dir():
        return assignments
    for path in sorted(manifest_root.glob("*.csv")):
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if (
                    str(row.get("source_model_version") or "")
                    != source_model_version
                ):
                    continue
                digest = str(row.get("content_sha256") or "").strip().lower()
                assignment = str(row.get("split_assignment") or "")
                if digest and assignment:
                    assignments.setdefault(digest, assignment)
    return assignments


def capped_hard_ok_hashes(
    rows: list[ReviewRecord], maximum: int, seed: int
) -> set[str]:
    hard_ok = [
        row
        for row in rows
        if row.human_label == "OK" and row.prediction_at_sampling == "NG"
    ]
    if maximum <= 0:
        return {row.content_sha256 for row in hard_ok}
    grouped: dict[str, list[ReviewRecord]] = {}
    for row in hard_ok:
        grouped.setdefault(row.review_date, []).append(row)
    selected: set[str] = set()
    for date, candidates in sorted(grouped.items()):
        ranked = sorted(
            candidates,
            key=lambda row: hashlib.sha256(
                f"cap:{seed}:{date}:{row.content_sha256}".encode("utf-8")
            ).hexdigest(),
        )
        selected.update(row.content_sha256 for row in ranked[:maximum])
    return selected


def hard_ok_training_hashes(
    rows: list[ReviewRecord], ratio: float, seed: int, eligible_hashes: set[str]
) -> set[str]:
    candidates = [
        row
        for row in rows
        if row.content_sha256 in eligible_hashes
        and row.human_label == "OK"
        and row.prediction_at_sampling == "NG"
    ]
    ranked = sorted(
        candidates,
        key=lambda row: hashlib.sha256(
            f"split:{seed}:{row.content_sha256}".encode("utf-8")
        ).hexdigest(),
    )
    if not ranked:
        return set()
    train_count = int(math.floor(len(ranked) * ratio + 0.5))
    if len(ranked) == 1:
        train_count = 1
    else:
        train_count = min(max(train_count, 1), len(ranked) - 1)
    return {row.content_sha256 for row in ranked[:train_count]}


def materialize(source: Path, destination: Path, action: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if action == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def atomic_write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_retrain_split(
    production: Any,
    *,
    product: str,
    requested_component: str,
    source_model_role: str = "auto",
    cycles: list[str] | None = None,
    dates: list[str] | None = None,
    maximum_per_date: int = 0,
    train_ratio: float = 0.8,
    seed: int = 42,
    run_id: str = "",
    file_action: str = "copy",
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if maximum_per_date < 0:
        raise ValueError("maximum_per_date must be at least 0")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    review_product_root = find_named_directory(
        production.review_root, product, "review product"
    )
    review_component_root = resolve_component_directory(
        review_product_root, requested_component
    )
    component = review_component_root.name
    backend, _model_path, version = resolve_source_model(
        production, product, component, source_model_role
    )
    source_version = str(version["version_id"])
    source_cycle = str(version.get("review_cycle") or "initial")
    rows = list_labeled_reviews(
        review_component_root, source_cycle, cycles=cycles, dates=dates
    )
    from fixed_holdout import filter_reviews

    rows = filter_reviews(production, product, component, rows)
    sampling = load_sampling_index(
        production.review_queue_root / "sampling_history.csv",
        product=product,
        component=component,
        backend=backend,
        model_version=source_version,
    )
    rows = annotate_reviews(rows, sampling)
    train_component_root = (
        production.train_root / safe_part(product) / safe_part(component)
    )
    existing_hashes = training_hashes(train_component_root / "OK")
    manifest_root = (
        production.train_root
        / "_manifests"
        / "retrain"
        / safe_part(product)
        / safe_part(component)
    )
    prior_assignments = prior_split_assignments(manifest_root, source_version)
    reserved_calibration_hashes = {
        digest
        for digest, assignment in prior_assignments.items()
        if assignment == "calibration_hard_ok"
    }
    eligible_hashes = (
        capped_hard_ok_hashes(rows, maximum_per_date, seed)
        - existing_hashes
        - reserved_calibration_hashes
    )
    selected_train_hashes = hard_ok_training_hashes(
        rows, train_ratio, seed, eligible_hashes
    )
    selected_hard_ok_hashes = {
        row.content_sha256
        for row in rows
        if row.content_sha256 in eligible_hashes
        and row.human_label == "OK"
        and row.prediction_at_sampling == "NG"
    }
    safe_run_id = safe_part(
        run_id or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    )
    manifest_path = (
        production.train_root
        / "_manifests"
        / "retrain"
        / safe_part(product)
        / safe_part(component)
        / f"{safe_run_id}.csv"
    )

    manifest_rows: list[dict[str, str]] = []
    created = 0
    existing = 0
    counts: dict[str, int] = {}
    for row in rows:
        is_hard_ok = (
            row.human_label == "OK" and row.prediction_at_sampling == "NG"
        )
        if row.content_sha256 in reserved_calibration_hashes and is_hard_ok:
            assignment = "excluded_reserved_calibration"
        elif row.content_sha256 in existing_hashes and is_hard_ok:
            assignment = "excluded_already_training"
        elif row.content_sha256 in selected_train_hashes:
            assignment = "train_hard_ok"
        elif row.content_sha256 in selected_hard_ok_hashes:
            assignment = "calibration_hard_ok"
        elif is_hard_ok:
            assignment = "excluded_hard_ok_cap"
        elif row.human_label == "NG":
            assignment = "calibration_confirmed_ng"
        elif row.prediction_at_sampling == "OK":
            assignment = "calibration_easy_ok"
        else:
            assignment = "calibration_untracked_ok"
        counts[assignment] = counts.get(assignment, 0) + 1
        destination = ""
        status = "not_materialized"
        if assignment == "train_hard_ok":
            target = (
                train_component_root
                / "OK"
                / "retrain"
                / safe_run_id
                / safe_part(row.review_date)
                / f"{row.content_sha256[:20]}{row.path.suffix.casefold()}"
            )
            destination = str(target)
            if target.is_file():
                status = "already_present"
                existing += 1
            elif dry_run:
                status = "would_create"
                created += 1
            else:
                materialize(row.path, target, file_action)
                status = "created"
                created += 1
        manifest_rows.append(
            {
                "source_type": "human_confirmed_review",
                "product": product,
                "component": component,
                "source_backend": backend,
                "source_model_version": source_version,
                "source_review_cycle": source_cycle,
                "review_date": row.review_date,
                "human_label": row.human_label,
                "prediction_at_sampling": row.prediction_at_sampling,
                "sampling_bucket": row.sampling_bucket,
                "score_at_sampling": row.score_at_sampling,
                "split_assignment": assignment,
                "source_path": str(row.path),
                "destination_path": destination,
                "content_sha256": row.content_sha256,
                "materialization_status": status,
            }
        )

    summary: dict[str, Any] = {
        "schema_version": 2,
        "purpose": "prepare_component_retrain_hard_ok_split",
        "dry_run": dry_run,
        "product": product,
        "component": component,
        "source_backend": backend,
        "source_model_version": source_version,
        "source_review_cycle": source_cycle,
        "source_review_root": str(review_component_root),
        "training_component_root": str(train_component_root),
        "confirmed_review_images": len(rows),
        "hard_ok_total": sum(
            row.human_label == "OK" and row.prediction_at_sampling == "NG"
            for row in rows
        ),
        "new_hard_ok_eligible": len(selected_hard_ok_hashes),
        "train_hard_ok": counts.get("train_hard_ok", 0),
        "calibration_hard_ok": counts.get("calibration_hard_ok", 0),
        "calibration_easy_ok": counts.get("calibration_easy_ok", 0),
        "calibration_confirmed_ng": counts.get("calibration_confirmed_ng", 0),
        "calibration_untracked_ok": counts.get("calibration_untracked_ok", 0),
        "created_images": created,
        "already_present_images": existing,
        "file_action": file_action,
        "hard_ok_train_ratio": train_ratio,
        "split_seed": seed,
        "max_per_date": maximum_per_date,
        "manifest_path": str(manifest_path),
        "created_at": datetime.now().astimezone().isoformat(),
    }
    if not dry_run:
        atomic_write_csv(manifest_path, manifest_rows)
        summary_path = manifest_path.with_suffix(".json")
        summary["summary_path"] = str(summary_path)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return summary, manifest_rows


def main() -> None:
    args = parse_args()
    production = load_production_config(args.config)
    settings = production.retraining
    ratio = (
        float(args.train_ratio)
        if args.train_ratio is not None
        else float(settings["hard_ok_train_ratio"])
    )
    seed = (
        int(args.seed) if args.seed is not None else int(settings["split_seed"])
    )
    action = (
        args.file_action
        or str(production.ingestion.get("file_action", "copy")).strip().lower()
    )
    if action not in {"copy", "hardlink"}:
        raise ValueError(f"unsupported file action: {action}")
    summary, _rows = prepare_retrain_split(
        production,
        product=args.product,
        requested_component=args.component,
        source_model_role=args.source_model_role,
        cycles=args.cycle,
        dates=args.date,
        maximum_per_date=args.max_per_date,
        train_ratio=ratio,
        seed=seed,
        run_id=args.run_id,
        file_action=action,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
