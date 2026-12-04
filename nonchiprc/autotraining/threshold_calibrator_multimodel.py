#!/usr/bin/env python3
"""Accumulate confirmed OK/NG scores and calibrate BiCov v2.3 thresholds.

Supported review layouts::

    review/component/OK/image.jpg          (product comes from JSON)
    review/product/component/OK/image.jpg
    review/product/component/review_cycle/OK/YYYY-MM-DD/image.jpg

The cycle-aware layout is the production default. Legacy layouts are treated as
``initial`` data. Scores are isolated by review cycle, complete model identity,
and active ``version_id``.
When a component is retrained, its previous score pool remains auditable but is
never mixed into candidates for the new model version.
"""

# 掃描人工復判結果、累積分數、調整 Threshold

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
from runtime_progress import emit_progress
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bicov_v23.runtime import BiCovDeploymentModel
from patchcore_runtime import PatchCoreRuntime
from final_policy import PROFILE_NAME
from ok_only_policy import MODE as OK_BUDGET_MODE, budget_threshold, tiered_budget_rate
from production_config import (
    canonical_backend,
    load_production_config,
    single_component_backend_override,
)
from production_registry import (
    IDENTITY_FIELDS,
    identity_dict,
    identity_key,
    record_promotion_evaluation,
    review_cycle_lookup,
    refresh_threshold_readiness,
    registry_lock,
    resolve_component_version,
    resolve_version,
    set_deployment_threshold,
)
from subspacead.core.extractor import DEVICE, FeatureExtractor

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MODEL_FIELDS = (*IDENTITY_FIELDS, "backend")


def resolve_calibration_version(
    registry: Path,
    identity: dict[str, str],
    backend: str,
    role: str,
) -> tuple[Path, dict[str, Any]]:
    normalized = str(role or "auto").lower()
    if normalized == "auto":
        try:
            return resolve_version(
                registry, identity, backend, role="candidate"
            )
        except KeyError:
            return resolve_version(registry, identity, backend, role="active")
    return resolve_version(registry, identity, backend, role=normalized)


def resolve_selected_calibration_version(
    args: argparse.Namespace, identity: dict[str, str]
) -> tuple[str, Path, dict[str, Any]]:
    preferred_backend = canonical_backend(
        args.backend_resolver(identity["component"])
    )
    requested_role = str(getattr(args, "model_role", "auto") or "auto").lower()
    if requested_role == "auto":
        try:
            return resolve_component_version(
                args.registry,
                identity,
                role="candidate",
                preferred_backend=preferred_backend,
            )
        except KeyError:
            requested_role = "active"
    return resolve_component_version(
        args.registry,
        identity,
        role=requested_role,
        preferred_backend=preferred_backend,
    )


POOL_FIELDS = [
    "first_seen_at",
    "run_id",
    "confirm_label",
    *MODEL_FIELDS,
    "routing_key",
    "model_version",
    "model_sha256",
    "image_sha256",
    "image_path",
    "score",
    "threshold_at_scoring",
    "threshold_source_at_scoring",
    "prediction_at_scoring",
    "model_path",
    "source",
]
SCORE_FIELDS = [
    "timestamp",
    "run_id",
    "confirm_label",
    *MODEL_FIELDS,
    "routing_key",
    "model_version",
    "model_sha256",
    "file",
    "image_path",
    "image_sha256",
    "score",
    "threshold",
    "threshold_source",
    "prediction",
    "model_path",
    "infer_time_s",
    "error",
]
CANDIDATE_FIELDS = [
    "timestamp",
    *MODEL_FIELDS,
    "routing_key",
    "model_version",
    "threshold_status",
    "mode",
    "raw_candidate_threshold",
    "threshold",
    "threshold_source",
    "ok_count",
    "ng_count",
    "overkill_count",
    "overkill_rate",
    "underkill_count",
    "underkill_rate",
    "total_error",
    "accuracy",
    "balanced_accuracy",
    "current_threshold",
    "prior_apply_count",
    "relative_threshold_change",
    "step_limited",
    "step_limit_policy",
    "current_overkill_count",
    "current_underkill_count",
    "current_total_error",
    "current_accuracy",
    "current_balanced_accuracy",
    "delta_overkill",
    "delta_underkill",
    "delta_total_error",
    "delta_accuracy",
    "score_ok_min",
    "score_ok_quantile",
    "score_ok_max",
    "score_ng_min",
    "score_ng_max",
    "applied",
    "apply_blocked_reason",
    "reason",
    "model_path",
    "ok_only_max_overkill_rate",
    "ok_only_allowed_overkill_count",
    "excluded_training_count",
    "evidence_error",
]
HISTORY_FIELDS = [
    "timestamp",
    *MODEL_FIELDS,
    "routing_key",
    "model_version",
    "apply_mode",
    "old_threshold",
    "raw_candidate_threshold",
    "new_threshold",
    "threshold_source",
    "ok_count",
    "ng_count",
    "overkill_count",
    "underkill_count",
    "total_error",
    "accuracy",
    "balanced_accuracy",
    "underkill_limit",
    "max_relative_change",
    "prior_apply_count",
    "step_limited",
    "step_limit_policy",
    "model_path",
]


@dataclass(frozen=True)
class ReviewJob:
    path: Path
    label: str
    identity: dict[str, str]
    backend: str
    model_path: Path | None
    version: dict[str, Any] | None
    error: str = ""


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_name(value: str) -> str:
    return (
        "".join(c if c.isalnum() or c in "-_." else "_" for c in value) or "run"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def list_images(root: Path, recursive: bool = True) -> list[Path]:
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def selected(value: str, filters: list[str] | None) -> bool:
    return filters is None or value.casefold() in {
        item.casefold() for item in filters
    }


def identity_selected(
    identity: dict[str, str], args: argparse.Namespace
) -> bool:
    return all(
        selected(identity[field], getattr(args, field))
        for field in IDENTITY_FIELDS
    )


def parse_label_first(
    path: Path, review_root: Path
) -> tuple[str, dict[str, str]] | None:
    parts = path.relative_to(review_root).parts
    if len(parts) < 4 or parts[0].upper() not in {"OK", "NG"}:
        return None
    return parts[0].upper(), identity_dict(parts[1], parts[2])


def parse_group_first(
    path: Path, review_root: Path
) -> tuple[str, dict[str, str]] | None:
    parts = path.relative_to(review_root).parts
    if len(parts) < 4 or parts[2].upper() not in {"OK", "NG"}:
        return None
    return parts[2].upper(), identity_dict(parts[0], parts[1])


def parse_cycle_group_first(
    path: Path, review_root: Path
) -> tuple[str, dict[str, str], str] | None:
    parts = path.relative_to(review_root).parts
    if len(parts) < 6 or parts[3].upper() not in {"OK", "NG"}:
        return None
    cycle = str(parts[2]).strip()
    if not cycle:
        return None
    return parts[3].upper(), identity_dict(parts[0], parts[1]), cycle


def parse_component_first(
    path: Path, review_root: Path, product: str
) -> tuple[str, dict[str, str]] | None:
    parts = path.relative_to(review_root).parts
    if len(parts) < 3 or parts[1].upper() not in {"OK", "NG"}:
        return None
    return parts[1].upper(), identity_dict(product, parts[0])


def _review_registry_signature(path: Path) -> tuple[int, int, int, int] | None:
    """Detect both in-place registry writes and atomic replacement."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def collect_review_jobs(args: argparse.Namespace) -> list[ReviewJob]:
    collection_started = time.perf_counter()
    jobs: list[ReviewJob] = []
    registry_signature = _review_registry_signature(args.registry)
    cycle_lookup = review_cycle_lookup(args.registry)
    # Local to this collection call: never retain metadata across scoring,
    # threshold application, promotion, or the next calibration invocation.
    resolved_versions: dict[
        tuple[str, str, str, str], tuple[str, Path, dict[str, Any]]
    ] = {}
    cache_hits = cache_lookups = cache_refreshes = 0
    for path in list_images(args.confirmed_review, args.recursive):
        parsed = None
        parsed_cycle = ""
        if args.review_layout in {"auto", "group_first"}:
            cycle_parsed = parse_cycle_group_first(path, args.confirmed_review)
            if cycle_parsed is not None:
                label, identity, parsed_cycle = cycle_parsed
                parsed = (label, identity)
        if (
            args.review_layout in {"auto", "component_first"}
            and args.default_product
        ):
            parsed = parsed or parse_component_first(
                path, args.confirmed_review, args.default_product
            )
        if args.review_layout in {"auto", "label_first"}:
            parsed = parsed or parse_label_first(path, args.confirmed_review)
        if parsed is None and args.review_layout in {"auto", "group_first"}:
            parsed = parse_group_first(path, args.confirmed_review)
        if parsed is None:
            continue
        label, identity = parsed
        if not identity_selected(identity, args):
            continue
        holdout = getattr(args, "holdout_keys", frozenset())
        if (
            holdout
            and (identity["product"], identity["component"], sha256_file(path))
            in holdout
        ):
            continue
        backend = ""
        try:
            backend = canonical_backend(
                args.backend_resolver(identity["component"])
            )
            signature = _review_registry_signature(args.registry)
            if signature != registry_signature:
                resolved_versions.clear()
                cycle_lookup = review_cycle_lookup(args.registry)
                registry_signature = signature
                cache_refreshes += 1
            cache_key = (
                identity["product"],
                identity["component"],  # Includes the configured light suffix.
                str(getattr(args, "model_role", "auto") or "auto").lower(),
                backend,
            )
            resolved = resolved_versions.get(cache_key)
            if resolved is None:
                cache_lookups += 1
                resolved = resolve_selected_calibration_version(args, identity)
                resolved_versions[cache_key] = resolved
            else:
                cache_hits += 1
            backend, model_path, cached_version = resolved
            # Keep the independent version dictionaries the original collector
            # returned; one job must not mutate another job's metadata.
            version = copy.deepcopy(cached_version)
            expected_cycle = cycle_lookup.get(
                (
                    identity["product"],
                    identity["component"],
                    backend,
                    str(version["version_id"]),
                )
            )
            actual_cycle = parsed_cycle or "initial"
            if expected_cycle is None:
                raise KeyError("active model has no review-cycle mapping")
            # Ground truth remains valid after a model switch. Its score does
            # not: filter_new_jobs/score_jobs use this selected version afresh.
            # Keep old OK/provenance isolated so retraining gates do not change.
            cross_cycle_ng = label == "NG" and getattr(
                args, "fastv9_policy", False
            )
            if actual_cycle != expected_cycle and not cross_cycle_ng:
                logging.debug(
                    "Skipping stale review cycle %s for %s/%s; active cycle is %s",
                    actual_cycle,
                    identity["product"],
                    identity["component"],
                    expected_cycle,
                )
                continue
            jobs.append(
                ReviewJob(path, label, identity, backend, model_path, version)
            )
        except (KeyError, ValueError, FileNotFoundError) as exc:
            jobs.append(
                ReviewJob(
                    path,
                    label,
                    identity,
                    backend,
                    None,
                    None,
                    f"model_resolution_failed:{type(exc).__name__}:{exc}",
                )
            )
    logging.info(
        "review collection: jobs=%s registry_lookups=%s cache_hits=%s registry_refreshes=%s elapsed=%.3fs",
        len(jobs),
        cache_lookups,
        cache_hits,
        cache_refreshes,
        time.perf_counter() - collection_started,
    )
    return jobs


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def atomic_write_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fields, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str]
) -> None:
    if not rows:
        return
    previous = load_csv(path)
    atomic_write_csv(path, previous + rows, fields)


def pool_key(
    label: str,
    identity: dict[str, str],
    backend: str,
    model_version: str,
    image_sha256: str,
) -> tuple[str, ...]:
    return (
        label,
        *(identity[field] for field in IDENTITY_FIELDS),
        backend,
        model_version,
        image_sha256,
    )


def conflict_key(
    identity: dict[str, str],
    backend: str,
    model_version: str,
    image_sha256: str,
) -> tuple[str, ...]:
    return (
        *(identity[field] for field in IDENTITY_FIELDS),
        backend,
        model_version,
        image_sha256,
    )


def filter_new_jobs(
    jobs: list[ReviewJob], existing_pool: list[dict[str, str]]
) -> tuple[list[ReviewJob], dict[str, str], int, int]:
    existing = {
        (
            row.get("confirm_label", ""),
            *(row.get(field, "") for field in MODEL_FIELDS),
            row.get("model_version", ""),
            row.get("image_sha256", ""),
        )
        for row in existing_pool
    }
    labels_by_image: dict[tuple[str, ...], set[str]] = {}
    for row in existing_pool:
        no_label_key = (
            *(row.get(field, "") for field in MODEL_FIELDS),
            row.get("model_version", ""),
            row.get("image_sha256", ""),
        )
        labels_by_image.setdefault(no_label_key, set()).add(
            row.get("confirm_label", "")
        )
    seen: set[tuple[str, ...]] = set()
    hashes: dict[str, str] = {}
    output: list[ReviewJob] = []
    duplicate_count = 0
    conflict_count = 0

    # Hash first so conflicting labels in the same round block every copy of
    # that image rather than allowing the first encountered label into the pool.
    for job in jobs:
        if job.error or job.version is None:
            continue
        image_hash = sha256_file(job.path)
        hashes[str(job.path)] = image_hash
        no_label_key = conflict_key(
            job.identity,
            job.backend,
            str(job.version["version_id"]),
            image_hash,
        )
        labels_by_image.setdefault(no_label_key, set()).add(job.label)
    conflicting = {
        key for key, labels in labels_by_image.items() if len(labels - {""}) > 1
    }

    for job in jobs:
        if job.error or job.version is None:
            output.append(job)
            continue
        image_hash = hashes[str(job.path)]
        version_id = str(job.version["version_id"])
        key = pool_key(
            job.label, job.identity, job.backend, version_id, image_hash
        )
        no_label_key = conflict_key(
            job.identity, job.backend, version_id, image_hash
        )
        if no_label_key in conflicting:
            output.append(
                ReviewJob(
                    job.path,
                    job.label,
                    job.identity,
                    job.backend,
                    job.model_path,
                    job.version,
                    "label_conflict_for_same_model_and_image",
                )
            )
            conflict_count += 1
            continue
        if key in existing or key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        output.append(job)
    return output, hashes, duplicate_count, conflict_count


def prediction_text(value: bool | None) -> str:
    if value is None:
        return ""
    return "NG" if value else "OK"


def _score_jobs_reference(
    jobs: list[ReviewJob],
    image_hashes: dict[str, str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid_groups: dict[tuple[str, str], list[ReviewJob]] = {}
    for job in jobs:
        if job.error or job.model_path is None or job.version is None:
            rows.append(
                {
                    "timestamp": now_text(),
                    "run_id": args.run_id,
                    "confirm_label": job.label,
                    **job.identity,
                    "backend": job.backend,
                    "routing_key": identity_key(job.identity, job.backend),
                    "file": job.path.name,
                    "image_path": str(job.path),
                    "image_sha256": image_hashes.get(str(job.path), ""),
                    "error": job.error or "missing_active_model",
                }
            )
            continue
        key = (str(job.model_path), str(job.version["version_id"]))
        valid_groups.setdefault(key, []).append(job)

    extractor = getattr(args, "shared_extractor", None)
    for (model_text, version_id), group in sorted(valid_groups.items()):
        model_path = Path(model_text)
        version = group[0].version or {}
        threshold = version.get("deployment_threshold")
        threshold_source = version.get("deployment_threshold_source") or ""
        if group[0].backend == "patchcore":
            try:
                runtime = PatchCoreRuntime(
                    model_path, device="auto", trust=True
                )
                for job in group:
                    started = time.perf_counter()
                    prediction = runtime.predict(job.path)
                    elapsed = time.perf_counter() - started
                    score = float(prediction.score)
                    rows.append(
                        {
                            "timestamp": now_text(),
                            "run_id": args.run_id,
                            "confirm_label": job.label,
                            **job.identity,
                            "backend": job.backend,
                            "routing_key": identity_key(
                                job.identity, job.backend
                            ),
                            "model_version": version_id,
                            "model_sha256": version.get("model_sha256", ""),
                            "file": job.path.name,
                            "image_path": str(job.path),
                            "image_sha256": image_hashes.get(
                                str(job.path), sha256_file(job.path)
                            ),
                            "score": score,
                            "threshold": ""
                            if threshold is None
                            else float(threshold),
                            "threshold_source": threshold_source,
                            "prediction": (
                                ""
                                if threshold is None
                                else (
                                    "NG" if score >= float(threshold) else "OK"
                                )
                            ),
                            "model_path": str(model_path),
                            "infer_time_s": elapsed,
                            "error": "",
                        }
                    )
            except Exception as exc:
                for job in group:
                    rows.append(
                        {
                            "timestamp": now_text(),
                            "run_id": args.run_id,
                            "confirm_label": job.label,
                            **job.identity,
                            "backend": job.backend,
                            "routing_key": identity_key(
                                job.identity, job.backend
                            ),
                            "model_version": version_id,
                            "model_sha256": version.get("model_sha256", ""),
                            "file": job.path.name,
                            "image_path": str(job.path),
                            "image_sha256": image_hashes.get(str(job.path), ""),
                            "model_path": str(model_path),
                            "error": f"scoring_failed:{type(exc).__name__}:{exc}",
                        }
                    )
            continue

        if extractor is None:
            extractor = FeatureExtractor(str(args.backbone))
            args.shared_extractor = extractor
        model = BiCovDeploymentModel(model_path)
        config = model.preprocessing
        layers = [
            int(value.strip())
            for value in str(config["layers"]).split(",")
            if value.strip()
        ]
        grouped_layers = config.get("grouped_layers") or []
        for start in range(0, len(group), args.batch_size):
            batch_jobs = group[start : start + args.batch_size]
            images: list[Image.Image] = []
            started = time.perf_counter()
            try:
                for job in batch_jobs:
                    with Image.open(job.path) as opened:
                        images.append(opened.convert("RGB"))
                tokens, _, _ = extractor.extract_tokens(
                    images,
                    int(config["image_res"]),
                    layers,
                    str(config["agg_method"]),
                    grouped_layers,
                    bool(config.get("docrop", False)),
                    use_clahe=bool(config.get("use_clahe", False)),
                    dino_saliency_layer=int(
                        config.get("dino_saliency_layer", 6)
                    ),
                )
                tokens = np.asarray(tokens, dtype=np.float32)
                global_maps, global_scores = model.global_maps_and_scores(
                    tokens
                )
                elapsed = (time.perf_counter() - started) / max(
                    len(batch_jobs), 1
                )
                for job, query, global_map, global_score in zip(
                    batch_jobs, tokens, global_maps, global_scores
                ):
                    if version.get("score_field") == "global_ratio":
                        result = {
                            "global_ratio": model.global_ratio(global_score)
                        }
                    else:
                        result, _ = model.score(
                            query,
                            global_map,
                            global_score,
                            map_version="v2.3",
                            decision_threshold=(
                                None if threshold is None else float(threshold)
                            ),
                        )
                    rows.append(
                        {
                            "timestamp": now_text(),
                            "run_id": args.run_id,
                            "confirm_label": job.label,
                            **job.identity,
                            "backend": job.backend,
                            "routing_key": identity_key(
                                job.identity, job.backend
                            ),
                            "model_version": version_id,
                            "model_sha256": version.get("model_sha256", ""),
                            "file": job.path.name,
                            "image_path": str(job.path),
                            "image_sha256": image_hashes.get(
                                str(job.path), sha256_file(job.path)
                            ),
                            "score": float(
                                result[
                                    version.get("score_field", "decision_score")
                                ]
                            ),
                            "threshold": ""
                            if threshold is None
                            else float(threshold),
                            "threshold_source": threshold_source,
                            "prediction": (
                                ""
                                if threshold is None
                                else (
                                    "NG"
                                    if float(
                                        result[
                                            version.get(
                                                "score_field", "decision_score"
                                            )
                                        ]
                                    )
                                    >= float(threshold)
                                    else "OK"
                                )
                            ),
                            "model_path": str(model_path),
                            "infer_time_s": elapsed,
                            "error": "",
                        }
                    )
            except Exception as exc:
                for job in batch_jobs:
                    rows.append(
                        {
                            "timestamp": now_text(),
                            "run_id": args.run_id,
                            "confirm_label": job.label,
                            **job.identity,
                            "backend": job.backend,
                            "routing_key": identity_key(
                                job.identity, job.backend
                            ),
                            "model_version": version_id,
                            "model_sha256": version.get("model_sha256", ""),
                            "file": job.path.name,
                            "image_path": str(job.path),
                            "image_sha256": image_hashes.get(str(job.path), ""),
                            "model_path": str(model_path),
                            "error": f"scoring_failed:{type(exc).__name__}:{exc}",
                        }
                    )
            finally:
                for image in images:
                    image.close()
    return rows


def score_jobs(jobs, image_hashes, args):
    from calibration_options import options

    execution = options(getattr(args, "calibration_runtime", None))
    if execution["enabled"]:
        from calibration_fast import eligible, score_jobs as score_fast

        if eligible(jobs):
            return score_fast(jobs, image_hashes, args, globals())
    return _score_jobs_reference(jobs, image_hashes, args)


def build_new_pool_rows(
    score_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in score_rows:
        if row.get("error") or row.get("score") in {None, ""}:
            continue
        output.append(
            {
                "first_seen_at": row["timestamp"],
                "run_id": row["run_id"],
                "confirm_label": row["confirm_label"],
                **{field: row[field] for field in MODEL_FIELDS},
                "routing_key": row["routing_key"],
                "model_version": row["model_version"],
                "model_sha256": row["model_sha256"],
                "image_sha256": row["image_sha256"],
                "image_path": row["image_path"],
                "score": row["score"],
                "threshold_at_scoring": row.get("threshold", ""),
                "threshold_source_at_scoring": row.get("threshold_source", ""),
                "prediction_at_scoring": row.get("prediction", ""),
                "model_path": row["model_path"],
                "source": "confirmed_review_folder",
            }
        )
    return output


def quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def scores_for(rows: list[dict[str, Any]], label: str) -> list[float]:
    output = []
    for row in rows:
        if row.get("confirm_label") != label:
            continue
        try:
            output.append(float(row["score"]))
        except (KeyError, TypeError, ValueError):
            pass
    return output


def evaluate_threshold(
    ok_scores: list[float], ng_scores: list[float], threshold: float
) -> dict[str, Any]:
    # Runtime rule: score >= threshold is NG.
    overkill = sum(score >= threshold for score in ok_scores)
    underkill = sum(score < threshold for score in ng_scores)
    total = len(ok_scores) + len(ng_scores)
    errors = overkill + underkill
    overkill_rate = overkill / len(ok_scores) if ok_scores else ""
    underkill_rate = underkill / len(ng_scores) if ng_scores else ""
    balanced_accuracy = (
        1.0 - (overkill_rate + underkill_rate) / 2.0
        if overkill_rate != "" and underkill_rate != ""
        else ""
    )
    return {
        "overkill_count": overkill,
        "overkill_rate": overkill_rate,
        "underkill_count": underkill,
        "underkill_rate": underkill_rate,
        "total_error": errors,
        "accuracy": (total - errors) / total if total else "",
        "balanced_accuracy": balanced_accuracy,
    }


def evaluate_candidate_against_active(
    args: argparse.Namespace,
    identity: dict[str, str],
    candidate_backend: str,
    candidate_version: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    candidate_threshold: float,
) -> dict[str, Any]:
    """Compare a calibrated candidate and active model on identical human labels."""

    candidate_version_id = str(candidate_version.get("version_id") or "")
    retraining = candidate_version.get("retraining") or {}
    adaptation_round = int(retraining.get("adaptation_round") or 0)
    first_retrain = adaptation_round == 1
    preferred_backend = canonical_backend(
        args.backend_resolver(identity["component"])
    )
    base: dict[str, Any] = {
        "metric": args.promotion_metric,
        "minimum_improvement": 0.0
        if first_retrain
        else args.promotion_min_improvement,
        "adaptation_round": adaptation_round,
        "promotion_policy": (
            "first_retrain_no_error_regression"
            if first_retrain
            else "minimum_metric_improvement"
        ),
        "minimum_ok": args.promotion_min_compare_ok,
        "minimum_ng": args.promotion_min_compare_ng,
        "maximum_underkill_rate_increase": args.promotion_max_underkill_rate_increase,
        "candidate_backend": candidate_backend,
        "candidate_version": candidate_version_id,
        "candidate_threshold": float(candidate_threshold),
        "run_id": args.run_id,
    }
    if str(candidate_version.get("registry_role") or "").lower() != "candidate":
        return {
            **base,
            "status": "NOT_REQUIRED",
            "reason": "target_is_not_candidate",
        }
    try:
        active_backend, active_path, active_version = resolve_component_version(
            args.registry,
            identity,
            role="active",
            preferred_backend=preferred_backend,
        )
    except KeyError:
        result = {**base, "status": "NOT_REQUIRED", "reason": "no_active_model"}
        record_promotion_evaluation(
            args.registry,
            identity,
            candidate_backend,
            candidate_version_id,
            result,
        )
        return result

    active_version_id = str(active_version.get("version_id") or "")
    base.update(
        {
            "active_backend": active_backend,
            "active_version": active_version_id,
            "active_threshold": active_version.get("deployment_threshold"),
        }
    )
    if (
        active_backend == candidate_backend
        and active_version_id == candidate_version_id
    ):
        result = {
            **base,
            "status": "NOT_REQUIRED",
            "reason": "candidate_is_active",
        }
        record_promotion_evaluation(
            args.registry,
            identity,
            candidate_backend,
            candidate_version_id,
            result,
        )
        return result

    unique_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for row in candidate_rows:
        label = str(row.get("confirm_label") or "").upper()
        image_path = Path(str(row.get("image_path") or ""))
        if label not in {"OK", "NG"} or not image_path.is_file():
            continue
        image_key = str(row.get("image_sha256") or image_path.resolve())
        unique_rows[(label, image_key)] = row
    rows = list(unique_rows.values())
    ok_count = sum(
        str(row.get("confirm_label") or "").upper() == "OK" for row in rows
    )
    ng_count = sum(
        str(row.get("confirm_label") or "").upper() == "NG" for row in rows
    )
    base.update({"ok_count": ok_count, "ng_count": ng_count})
    ok_only = ng_count == 0
    required_ok = (
        getattr(args, "promotion_min_compare_ok_only", 3)
        if ok_only
        else args.promotion_min_compare_ok
    )
    base.update(
        {
            "evidence": "OK_ONLY_NG_UNVERIFIED" if ok_only else "OK_AND_NG",
            "minimum_ok": required_ok,
            "minimum_ng": 0 if ok_only else args.promotion_min_compare_ng,
        }
    )
    if first_retrain and not ok_only:
        base["promotion_policy"] = (
            "first_retrain_total_error_no_underkill_regression"
        )
    if ok_count < required_ok or (
        not ok_only and ng_count < args.promotion_min_compare_ng
    ):
        result = {
            **base,
            "status": "WAITING_FOR_DATA",
            "reason": "paired_review_count_below_minimum",
        }
        record_promotion_evaluation(
            args.registry,
            identity,
            candidate_backend,
            candidate_version_id,
            result,
        )
        return result

    active_jobs = [
        ReviewJob(
            Path(str(row["image_path"])),
            str(row["confirm_label"]).upper(),
            identity,
            active_backend,
            active_path,
            active_version,
        )
        for row in rows
    ]
    hashes = {
        str(row["image_path"]): str(row.get("image_sha256") or "")
        for row in rows
    }
    active_rows = score_jobs(active_jobs, hashes, args)
    errors = [str(row.get("error")) for row in active_rows if row.get("error")]
    if errors:
        result = {
            **base,
            "status": "ERROR",
            "reason": errors[0],
            "scoring_error_count": len(errors),
        }
        record_promotion_evaluation(
            args.registry,
            identity,
            candidate_backend,
            candidate_version_id,
            result,
        )
        return result

    candidate_ok = scores_for(rows, "OK")
    candidate_ng = scores_for(rows, "NG")
    active_ok = scores_for(active_rows, "OK")
    active_ng = scores_for(active_rows, "NG")
    active_threshold = float(active_version["deployment_threshold"])
    candidate_metrics = evaluate_threshold(
        candidate_ok, candidate_ng, candidate_threshold
    )
    active_metrics = evaluate_threshold(active_ok, active_ng, active_threshold)
    # Balanced accuracy and underkill are undefined without confirmed NG.
    # In that case compare independent, held-out confirmed OK on both models.
    metric = "accuracy" if ok_only else args.promotion_metric
    candidate_metric = float(candidate_metrics[metric])
    active_metric = float(active_metrics[metric])
    improvement = candidate_metric - active_metric
    underkill_increase = (
        None
        if ok_only
        else float(candidate_metrics["underkill_rate"])
        - float(active_metrics["underkill_rate"])
    )
    if first_retrain:
        # Compare the same held-out review images; ties are acceptable on the
        # first attempt. With NG present, allow an overkill increase only when
        # fewer underkills offset it without raising the total error.
        if ok_only:
            passed = (
                candidate_metrics["overkill_count"]
                <= active_metrics["overkill_count"]
            )
        else:
            passed = (
                candidate_metrics["total_error"]
                <= active_metrics["total_error"]
                and candidate_metrics["underkill_count"]
                <= active_metrics["underkill_count"]
            )
    else:
        passed = improvement + 1.0e-12 >= args.promotion_min_improvement and (
            ok_only
            or underkill_increase
            <= args.promotion_max_underkill_rate_increase + 1.0e-12
        )
    result = {
        **base,
        "status": "PASS" if passed else "FAIL",
        "reason": (
            "first_retrain_non_inferior"
            if passed
            else "first_retrain_error_regression"
        )
        if first_retrain
        else ("candidate_better" if passed else "candidate_not_better"),
        "candidate_metrics": candidate_metrics,
        "active_metrics": active_metrics,
        "candidate_metric": candidate_metric,
        "active_metric": active_metric,
        "comparison_metric": metric,
        "improvement": improvement,
        "underkill_rate_increase": underkill_increase,
    }
    record_promotion_evaluation(
        args.registry,
        identity,
        candidate_backend,
        candidate_version_id,
        result,
    )
    return result


def threshold_candidates(
    ok_scores: list[float], ng_scores: list[float]
) -> list[float]:
    values = sorted(set(ok_scores + ng_scores))
    if not values:
        return []
    candidates = {
        math.nextafter(values[0], -math.inf),
        math.nextafter(values[-1], math.inf),
        *values,
    }
    candidates.update(
        (left + right) / 2.0 for left, right in zip(values, values[1:])
    )
    return sorted(candidates)


def best_zero_underkill(
    ok_scores: list[float],
    ng_scores: list[float],
    *,
    margin_abs: float = 1e-5,
    margin_relative: float = 1e-5,
) -> float | None:
    if not ng_scores:
        return None
    valid = [
        value
        for value in threshold_candidates(ok_scores, ng_scores)
        if evaluate_threshold(ok_scores, ng_scores, value)["underkill_count"]
        == 0
    ]
    if not valid:
        return None
    threshold = max(valid)
    # Protect against small scoring/serialization drift at an equal-score boundary.
    margin = max(margin_abs, abs(threshold) * margin_relative)
    return math.nextafter(threshold - margin, -math.inf)


def best_underkill_limited(
    ok_scores: list[float], ng_scores: list[float], limit: float
) -> float | None:
    if not ng_scores:
        return None
    candidates = threshold_candidates(ok_scores, ng_scores)
    valid = [
        value
        for value in candidates
        if evaluate_threshold(ok_scores, ng_scores, value)["underkill_rate"]
        <= limit
    ]
    if valid:
        return max(valid)
    return min(
        candidates,
        key=lambda value: (
            evaluate_threshold(ok_scores, ng_scores, value)["underkill_count"],
            evaluate_threshold(ok_scores, ng_scores, value)["overkill_count"],
            -value,
        ),
    )


def best_min_total_error(
    ok_scores: list[float],
    ng_scores: list[float],
    current_threshold: float | None = None,
) -> float | None:
    """Choose a stable threshold among the minimum-error candidates.

    If the deployed threshold already has the same best error objective, keep it.
    Otherwise prefer the candidate with the largest distance from every observed
    score.  For a separable OK/NG pair this selects the midpoint of the safe gap
    instead of placing the threshold directly on an NG score, where tiny runtime
    floating-point differences could flip the decision.
    """
    candidates = threshold_candidates(ok_scores, ng_scores)
    if not candidates:
        return None

    def objective(value: float) -> tuple[int, int, int]:
        metrics = evaluate_threshold(ok_scores, ng_scores, value)
        return (
            int(metrics["total_error"]),
            int(metrics["underkill_count"]),
            int(metrics["overkill_count"]),
        )

    best_objective = min(objective(value) for value in candidates)
    if (
        current_threshold is not None
        and math.isfinite(current_threshold)
        and objective(current_threshold) == best_objective
    ):
        return current_threshold

    optimal = [
        value for value in candidates if objective(value) == best_objective
    ]
    observed_scores = ok_scores + ng_scores

    def stability_key(value: float) -> tuple[float, float, float]:
        margin = min(abs(value - score) for score in observed_scores)
        distance_from_current = (
            abs(value - current_threshold)
            if current_threshold is not None
            else 0.0
        )
        return (margin, -distance_from_current, -value)

    return max(optimal, key=stability_key)


def blank_metrics() -> dict[str, Any]:
    return {
        "overkill_count": "",
        "overkill_rate": "",
        "underkill_count": "",
        "underkill_rate": "",
        "total_error": "",
        "accuracy": "",
        "balanced_accuracy": "",
    }


def candidate_row(
    identity: dict[str, str],
    version: dict[str, Any],
    mode: str,
    threshold: float | None,
    ok_scores: list[float],
    ng_scores: list[float],
    current_threshold: float | None,
    model_path: Path,
    reason: str,
    probability: float,
) -> dict[str, Any]:
    metrics = (
        blank_metrics()
        if threshold is None
        else evaluate_threshold(ok_scores, ng_scores, threshold)
    )
    current = (
        blank_metrics()
        if current_threshold is None
        else evaluate_threshold(ok_scores, ng_scores, current_threshold)
    )

    def delta(name: str) -> Any:
        if metrics[name] == "" or current[name] == "":
            return ""
        return metrics[name] - current[name]

    relative_change = ""
    if (
        threshold is not None
        and current_threshold is not None
        and current_threshold > 0.0
    ):
        relative_change = abs(threshold / current_threshold - 1.0)

    return {
        "timestamp": now_text(),
        **identity,
        "backend": version["backend"],
        "routing_key": identity_key(identity, version["backend"]),
        "model_version": version["version_id"],
        "threshold_status": str(
            version.get("threshold_status") or "CALIBRATING"
        ).upper(),
        "mode": mode,
        "raw_candidate_threshold": "" if threshold is None else threshold,
        "threshold": "" if threshold is None else threshold,
        "threshold_source": mode,
        "ok_count": len(ok_scores),
        "ng_count": len(ng_scores),
        **metrics,
        "current_threshold": ""
        if current_threshold is None
        else current_threshold,
        "prior_apply_count": 0,
        "relative_threshold_change": relative_change,
        "step_limited": False,
        "step_limit_policy": "not_selected",
        **{f"current_{key}": value for key, value in current.items()},
        "delta_overkill": delta("overkill_count"),
        "delta_underkill": delta("underkill_count"),
        "delta_total_error": delta("total_error"),
        "delta_accuracy": delta("accuracy"),
        "score_ok_min": min(ok_scores) if ok_scores else "",
        "score_ok_quantile": quantile(ok_scores, probability)
        if ok_scores
        else "",
        "score_ok_max": max(ok_scores) if ok_scores else "",
        "score_ng_min": min(ng_scores) if ng_scores else "",
        "score_ng_max": max(ng_scores) if ng_scores else "",
        "applied": False,
        "apply_blocked_reason": "",
        "reason": reason,
        "model_path": str(model_path),
    }


def apply_block_reason(row: dict[str, Any], args: argparse.Namespace) -> str:
    # Evidence isolation is never bypassed by --force-apply.
    if row.get("evidence_error"):
        return str(row["evidence_error"])
    if args.force_apply:
        return ""
    pending_ng = getattr(args, "fastv9_policy", False) and row.get(
        "has_new_eligible_ng_scores", False
    )
    # A process may have saved exact-version NG scores before threshold apply.
    # Unconsumed confirmed NG must survive that restart without another forward.
    if row.get("has_new_eligible_scores") is False and not pending_ng:
        return "no_new_confirmed_scores"
    if str(row.get("threshold_status") or "CALIBRATING").upper() == "READY":
        current_balanced_accuracy = row.get("current_balanced_accuracy", "")
        minimum_balanced_accuracy = float(
            getattr(args, "threshold_ready_min_balanced_accuracy", 0.0)
        )
        # An OK-only READY threshold may be re-evaluated when the first
        # confirmed NG arrives; it has never been validated for underkill.
        if getattr(args, "fastv9_policy", False):
            if not row.get("has_new_eligible_ng_scores", False):
                return "threshold_status_ready_locked"
        elif int(row.get("ng_count") or 0) == 0 or (
            row.get("previous_validation_mode") != "OK_ONLY_NG_UNVERIFIED"
            and current_balanced_accuracy != ""
            and float(current_balanced_accuracy) + 1.0e-12
            >= minimum_balanced_accuracy
        ):
            return "threshold_status_ready_locked"
    models_with_new_scores = getattr(args, "models_with_new_scores", None)
    row_model_key = (
        row.get("product", ""),
        row.get("component", ""),
        row.get("backend", ""),
        row.get("model_version", ""),
    )
    if (
        models_with_new_scores is not None
        and row_model_key not in models_with_new_scores
        and not pending_ng
    ):
        return "no_new_confirmed_scores"
    only_ok_mode = row["mode"] in {"q995_ok_only", OK_BUDGET_MODE}
    required_ok = (
        getattr(args, "min_apply_ok_only", 1)
        if only_ok_mode
        else args.min_apply_ok
    )
    # Exact-version confirmed NG can correct a leaking threshold immediately.
    # Keep provenance, READY/new-evidence and zero-underkill checks in force.
    correcting_known_ng = (
        row["mode"] == "zero_underkill"
        and int(row["ng_count"]) >= 1
        and row.get("threshold", "") != ""
        and row.get("current_threshold", "") != ""
        and float(row["threshold"]) < float(row["current_threshold"])
        and int(row.get("current_underkill_count") or 0) > 0
        and int(row.get("underkill_count") or 0) == 0
    )
    if int(row["ok_count"]) < required_ok and not correcting_known_ng:
        return f"ok_count_lt_{required_ok}"
    if not only_ok_mode and int(row["ng_count"]) < args.min_apply_ng:
        return f"ng_count_lt_{args.min_apply_ng}"
    if row["mode"] == OK_BUDGET_MODE and int(row["overkill_count"]) > int(
        row["ok_only_allowed_overkill_count"]
    ):
        return "ok_only_overkill_budget_exceeded"
    if row["mode"] in {"underkill_limited", "zero_underkill"}:
        rate = row.get("underkill_rate", "")
        allowed_underkill = (
            0.0 if row["mode"] == "zero_underkill" else args.underkill_limit
        )
        if rate == "" or float(rate) > allowed_underkill + 1e-12:
            return f"underkill_rate_gt_{allowed_underkill:g}"
    if (
        row["mode"] == "zero_underkill"
        and row.get("threshold", "") != ""
        and row.get("current_threshold", "") != ""
        and float(row["threshold"]) > float(row["current_threshold"])
    ):
        current_overkill = row.get("current_overkill_count", "")
        if (
            current_overkill == ""
            or row.get("overkill_count", "") == ""
            or int(row["overkill_count"]) >= int(current_overkill)
        ):
            return "no_ok_overkill_improvement"
    relative_change = row.get("relative_threshold_change", "")
    if relative_change == "":
        return "current_threshold_missing_for_change_guard"
    return ""


def limit_candidate_step(
    row: dict[str, Any],
    ok_scores: list[float],
    ng_scores: list[float],
    args: argparse.Namespace,
    *,
    prior_apply_count: int = 1,
) -> None:
    """Leave the first confirmed-review apply raw; limit later relative steps."""
    row["prior_apply_count"] = prior_apply_count
    if row.get("threshold", "") == "" or args.force_apply:
        row["step_limit_policy"] = (
            "force_apply" if args.force_apply else "candidate_missing"
        )
        return
    current_value = row.get("current_threshold", "")
    if current_value == "":
        return
    current = float(current_value)
    if current <= 0.0:
        return
    raw_candidate = float(row["threshold"])
    row["raw_candidate_threshold"] = raw_candidate
    if args.max_relative_change is None:
        row["step_limit_policy"] = "unlimited"
        row["relative_threshold_change"] = abs(raw_candidate / current - 1.0)
        row["step_limited"] = False
        return
    first_apply_unlimited = bool(getattr(args, "first_apply_unlimited", True))
    if first_apply_unlimited and prior_apply_count == 0:
        row["step_limit_policy"] = "first_apply_unlimited"
        row["relative_threshold_change"] = abs(raw_candidate / current - 1.0)
        row["step_limited"] = False
        return

    row["step_limit_policy"] = "relative_cap"
    lower = current * (1.0 - args.max_relative_change)
    upper = current * (1.0 + args.max_relative_change)
    bounded = min(max(raw_candidate, lower), upper)
    row["threshold"] = bounded
    row["relative_threshold_change"] = abs(bounded / current - 1.0)
    row["step_limited"] = not math.isclose(
        bounded, raw_candidate, rel_tol=1e-12, abs_tol=1e-12
    )
    metrics = evaluate_threshold(ok_scores, ng_scores, bounded)
    row.update(metrics)
    for metric in (
        "overkill_count",
        "underkill_count",
        "total_error",
        "accuracy",
    ):
        current_metric = row.get(f"current_{metric}", "")
        row[f"delta_{metric.replace('_count', '')}"] = (
            "" if current_metric == "" else metrics[metric] - current_metric
        )


def held_out_rows(rows, version, registry):
    from calibration_evidence import held_out_rows as filter_evidence

    return filter_evidence(rows, version, registry)


def build_candidates(
    pool: list[dict[str, Any]], args: argparse.Namespace
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in pool:
        if (
            row.get("product"),
            row.get("component"),
            row.get("image_sha256"),
        ) in getattr(args, "holdout_keys", frozenset()):
            continue
        key = (
            *(row.get(field, "") for field in MODEL_FIELDS),
            row.get("model_version", ""),
        )
        if all(key):
            grouped.setdefault(key, []).append(row)

    candidates: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        identity = identity_dict(*key[:2])
        backend = key[2]
        version_id = key[3]
        try:
            selected_backend, model_path, version = (
                resolve_selected_calibration_version(args, identity)
            )
        except (KeyError, ValueError, FileNotFoundError):
            continue
        if selected_backend != backend or version["version_id"] != version_id:
            logging.info(
                "Skipping stale pool version %s for %s", version_id, identity
            )
            continue
        excluded_training = 0
        evidence_error = ""
        if getattr(args, "exclude_training_images", False):
            rows, excluded_training, evidence_error = held_out_rows(
                rows, version, args.registry
            )
            if evidence_error:
                logging.warning(
                    "Calibration blocked for %s/%s: %s",
                    identity,
                    version_id,
                    evidence_error,
                )
        ok_scores = scores_for(rows, "OK")
        ng_scores = scores_for(rows, "NG")
        current_value = version.get("deployment_threshold")
        current = None if current_value is None else float(current_value)
        prior_apply_count = sum(
            1
            for event in version.get("threshold_history") or []
            if str(event.get("new_source") or "").startswith(
                "confirmed_review:"
            )
        )
        values = [
            ("current", current, "current_registry_threshold"),
            (
                "q995_ok_only",
                quantile(ok_scores, args.quantile),
                "confirmed_ok_quantile",
            ),
        ]
        only_ok_mode = getattr(args, "ok_only_mode", "q995_ok_only")
        allowed_overkill = 0
        budget_rate = float(getattr(args, "ok_only_max_overkill_rate", 0.10))
        if not ng_scores and only_ok_mode == OK_BUDGET_MODE:
            budget_rate = tiered_budget_rate(
                len(ok_scores),
                getattr(args, "ok_only_budget_tiers", None),
                budget_rate,
            )
            budget_value, allowed_overkill = budget_threshold(
                ok_scores, budget_rate
            )
            values.append(
                (
                    OK_BUDGET_MODE,
                    budget_value,
                    "minimum_threshold_within_confirmed_ok_overkill_budget",
                )
            )
        if ng_scores:
            values.extend(
                [
                    (
                        "zero_underkill",
                        best_zero_underkill(
                            ok_scores,
                            ng_scores,
                            margin_abs=getattr(
                                args, "zero_underkill_margin_abs", 1e-5
                            ),
                            margin_relative=getattr(
                                args, "zero_underkill_margin_relative", 1e-5
                            ),
                        ),
                        "zero_confirmed_ng_underkill_with_safety_margin",
                    ),
                    (
                        "underkill_limited",
                        best_underkill_limited(
                            ok_scores, ng_scores, args.underkill_limit
                        ),
                        f"highest_threshold_with_underkill_rate_le_{args.underkill_limit:g}",
                    ),
                    (
                        "min_total_error",
                        best_min_total_error(ok_scores, ng_scores, current),
                        "minimum_overkill_plus_underkill",
                    ),
                ]
            )
        group_candidates = [
            candidate_row(
                identity,
                version,
                mode,
                threshold,
                ok_scores,
                ng_scores,
                current,
                model_path,
                reason,
                args.quantile,
            )
            for mode, threshold, reason in values
        ]
        for row in group_candidates:
            new_hashes = getattr(args, "new_score_hashes", None)
            if new_hashes is not None:
                row["has_new_eligible_scores"] = any(
                    (key, str(item.get("image_sha256") or "")) in new_hashes
                    for item in rows
                )
            row["has_new_eligible_ng_scores"] = new_hashes is not None and any(
                str(item.get("confirm_label") or "").upper() == "NG"
                and (key, str(item.get("image_sha256") or "")) in new_hashes
                for item in rows
            )
            if getattr(args, "fastv9_policy", False):
                ng_hashes = {
                    str(item.get("image_sha256") or "")
                    for item in rows
                    if str(item.get("confirm_label") or "").upper() == "NG"
                }
                applied_ng_hashes = next(
                    (
                        set(
                            event.get("metadata", {}).get("confirmed_ng_hashes")
                            or []
                        )
                        for event in reversed(
                            version.get("threshold_history") or []
                        )
                        if "confirmed_ng_hashes"
                        in (event.get("metadata") or {})
                    ),
                    set(),
                )
                row["confirmed_ng_hashes"] = sorted(ng_hashes)
                row["has_new_eligible_ng_scores"] = bool(
                    ng_hashes - applied_ng_hashes
                )
            row["evidence_error"] = evidence_error
            row["excluded_training_count"] = excluded_training
            row["ok_only_max_overkill_rate"] = (
                budget_rate if row["mode"] == OK_BUDGET_MODE else ""
            )
            row["ok_only_allowed_overkill_count"] = (
                allowed_overkill if row["mode"] == OK_BUDGET_MODE else ""
            )
            row["prior_apply_count"] = prior_apply_count
            row["previous_validation_mode"] = next(
                (
                    str(event.get("metadata", {}).get("validation_mode") or "")
                    for event in reversed(
                        version.get("lifecycle_history") or []
                    )
                    if event.get("metadata", {}).get("event")
                    == "THRESHOLD_READINESS_EVALUATED"
                ),
                "",
            )
        selected_mode = (
            only_ok_mode
            if not ng_scores and args.apply_mode != "none"
            else args.apply_mode
        )
        selected_row = next(
            (row for row in group_candidates if row["mode"] == selected_mode),
            None,
        )
        if args.apply_mode != "none" and selected_row is not None:
            limit_candidate_step(
                selected_row,
                ok_scores,
                ng_scores,
                args,
                prior_apply_count=prior_apply_count,
            )
            # With no NG, do not increase confirmed-OK overkill merely to
            # follow the quantile. A no-change application still records a
            # fresh review round, which is needed for readiness validation.
            if (
                selected_mode == "q995_ok_only"
                and not ng_scores
                and current is not None
                and selected_row["threshold"] != ""
            ):
                current_metrics = evaluate_threshold(ok_scores, [], current)
                if (
                    selected_row["overkill_count"]
                    > current_metrics["overkill_count"]
                ):
                    selected_row["threshold"] = current
                    selected_row.update(current_metrics)
                    selected_row["relative_threshold_change"] = 0.0
                    selected_row["step_limit_policy"] = (
                        "keep_current_no_ok_improvement"
                    )
            blocked = apply_block_reason(selected_row, args)
            if selected_row["threshold"] == "" and not evidence_error:
                blocked = "candidate_threshold_missing"
            selected_row["apply_blocked_reason"] = blocked
            if not blocked and not args.dry_run:
                metadata = {
                    key: selected_row[key]
                    for key in (
                        "ok_count",
                        "ng_count",
                        "overkill_count",
                        "underkill_count",
                        "total_error",
                        "accuracy",
                        "overkill_rate",
                        "underkill_rate",
                        "balanced_accuracy",
                        "delta_total_error",
                        "delta_accuracy",
                        "relative_threshold_change",
                        "raw_candidate_threshold",
                        "prior_apply_count",
                        "step_limited",
                        "step_limit_policy",
                    )
                }
                if selected_mode == OK_BUDGET_MODE:
                    metadata.update(
                        {
                            "ok_only_max_overkill_rate": budget_rate,
                            "ok_only_allowed_overkill_count": allowed_overkill,
                            "excluded_training_count": excluded_training,
                            "validation_mode": "OK_ONLY_NG_UNVERIFIED",
                        }
                    )
                if getattr(args, "fastv9_policy", False):
                    metadata["confirmed_ng_hashes"] = selected_row.get(
                        "confirmed_ng_hashes", []
                    )
                if selected_mode == "zero_underkill":
                    metadata["zero_underkill_margin_abs"] = getattr(
                        args, "zero_underkill_margin_abs", 1e-5
                    )
                    metadata["zero_underkill_margin_relative"] = getattr(
                        args, "zero_underkill_margin_relative", 1e-5
                    )
                set_deployment_threshold(
                    args.registry,
                    identity,
                    float(selected_row["threshold"]),
                    f"confirmed_review:{selected_mode}:{args.run_id}",
                    backend=backend,
                    expected_version_id=version_id,
                    target_version_id=version_id,
                    metadata=metadata,
                )
                readiness = refresh_threshold_readiness(
                    args.registry,
                    identity,
                    backend,
                    version_id,
                    minimum_applies=args.threshold_ready_min_applies,
                    consecutive_rounds=args.threshold_ready_consecutive_rounds,
                    relative_tolerance=args.threshold_ready_relative_tolerance,
                    minimum_balanced_accuracy=(
                        args.threshold_ready_min_balanced_accuracy
                    ),
                    minimum_ok_only=getattr(
                        args, "threshold_ready_min_ok_only", 10
                    ),
                    maximum_ok_only_overkill_rate=getattr(
                        args, "threshold_ready_max_ok_only_overkill_rate", 0.20
                    ),
                )
                promotion_evaluation = evaluate_candidate_against_active(
                    args,
                    identity,
                    backend,
                    version,
                    rows,
                    float(selected_row["threshold"]),
                )
                logging.info(
                    "Threshold lifecycle %s/%s/%s version=%s status=%s applies=%s recent_changes=%s balanced_accuracy=%s promotion=%s",
                    identity["product"],
                    identity["component"],
                    backend,
                    version_id,
                    readiness["threshold_status"],
                    readiness["applied_updates"],
                    readiness["recent_relative_changes"],
                    readiness["balanced_accuracy"],
                    promotion_evaluation["status"],
                )
                selected_row["applied"] = True
                history.append(
                    {
                        "timestamp": now_text(),
                        **identity,
                        "backend": backend,
                        "routing_key": identity_key(identity, backend),
                        "model_version": version_id,
                        "apply_mode": selected_mode,
                        "old_threshold": current,
                        "raw_candidate_threshold": selected_row.get(
                            "raw_candidate_threshold", selected_row["threshold"]
                        ),
                        "new_threshold": selected_row["threshold"],
                        "threshold_source": f"confirmed_review:{selected_mode}:{args.run_id}",
                        "ok_count": selected_row["ok_count"],
                        "ng_count": selected_row["ng_count"],
                        "overkill_count": selected_row["overkill_count"],
                        "underkill_count": selected_row["underkill_count"],
                        "total_error": selected_row["total_error"],
                        "accuracy": selected_row["accuracy"],
                        "balanced_accuracy": selected_row["balanced_accuracy"],
                        "underkill_limit": args.underkill_limit,
                        "max_relative_change": args.max_relative_change,
                        "prior_apply_count": selected_row.get(
                            "prior_apply_count", 0
                        ),
                        "step_limited": selected_row.get("step_limited", False),
                        "step_limit_policy": selected_row.get(
                            "step_limit_policy", ""
                        ),
                        "model_path": str(model_path),
                    }
                )
            elif (
                not args.dry_run
                and blocked
                in {"no_new_confirmed_scores", "threshold_status_ready_locked"}
                and str(version.get("registry_role") or "").lower()
                == "candidate"
                and current is not None
            ):
                # Threshold application and Candidate promotion are separate
                # decisions.  A rerun may intentionally contain no new labels
                # (for example after changing model_promotion limits in JSON).
                # Keep the existing threshold/history untouched, but refresh
                # the Active-vs-Candidate evaluation with the current config.
                promotion_evaluation = evaluate_candidate_against_active(
                    args,
                    identity,
                    backend,
                    version,
                    rows,
                    float(current),
                )
                logging.info(
                    "Candidate promotion re-evaluated without threshold apply "
                    "%s/%s/%s version=%s promotion=%s reason=%s",
                    identity["product"],
                    identity["component"],
                    backend,
                    version_id,
                    promotion_evaluation["status"],
                    promotion_evaluation.get("reason", ""),
                )
        candidates.extend(group_candidates)
    return candidates, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--confirmed-review",
        "--confirmed_review",
        dest="confirmed_review",
        type=Path,
    )
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--default-product", "--default_product", dest="default_product"
    )
    parser.add_argument(
        "--backend",
        default=None,
        help=(
            "override JSON backend for exactly one --component; omitted uses "
            "component_overrides/default_backend"
        ),
    )
    parser.add_argument("--product", action="append")
    parser.add_argument("--component", action="append")
    parser.add_argument(
        "--model-role",
        choices=("auto", "active", "candidate"),
        default="auto",
        help="auto calibrates candidate when present, otherwise active",
    )
    parser.add_argument(
        "--review-layout",
        "--review_layout",
        dest="review_layout",
        choices=("auto", "component_first", "group_first", "label_first"),
        default="auto",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", dest="batch_size", type=int, default=4
    )
    parser.add_argument("--quantile", type=float)
    parser.add_argument(
        "--underkill-limit",
        "--underkill_limit",
        dest="underkill_limit",
        type=float,
    )
    parser.add_argument(
        "--min-apply-ok", "--min_apply_ok", dest="min_apply_ok", type=int
    )
    parser.add_argument(
        "--min-apply-ng", "--min_apply_ng", dest="min_apply_ng", type=int
    )
    parser.add_argument(
        "--max-relative-change",
        "--max_relative_change",
        dest="max_relative_change",
        type=float,
    )
    parser.add_argument(
        "--first-apply-unlimited",
        dest="first_apply_unlimited",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="do not relative-step-limit the first confirmed-review apply for a model version",
    )
    parser.add_argument(
        "--force-apply",
        "--force_apply",
        dest="force_apply",
        action="store_true",
    )
    parser.add_argument(
        "--apply-mode",
        "--apply_mode",
        dest="apply_mode",
        choices=(
            "none",
            "q995_ok_only",
            "zero_underkill",
            "underkill_limited",
            "min_total_error",
        ),
        default=None,
    )
    parser.add_argument(
        "--recursive", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--run-id", "--run_id", dest="run_id", default=None)
    parser.add_argument(
        "--dry-run", "--dry_run", dest="dry_run", action="store_true"
    )
    parser.add_argument(
        "--log-level", "--log_level", dest="log_level", default="INFO"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    threshold_config: dict[str, Any] = {}
    lifecycle_config: dict[str, Any] = {}
    promotion_config: dict[str, Any] = {}
    if args.config is not None:
        production = load_production_config(args.config)
        from calibration_options import options as runtime_options

        args.calibration_runtime = runtime_options(
            production.raw.get("calibration_runtime")
        )
        args.feature_cache_root = (
            production.calibration_root.parent / "cache/calibration_tokens"
        )
        if production.raw.get("policy_profile") == PROFILE_NAME:
            locked_overrides = {
                "quantile": args.quantile,
                "underkill_limit": args.underkill_limit,
                "min_apply_ok": args.min_apply_ok,
                "min_apply_ng": args.min_apply_ng,
                "max_relative_change": args.max_relative_change,
                "first_apply_unlimited": args.first_apply_unlimited,
                "apply_mode": args.apply_mode,
            }
            specified = [
                name
                for name, value in locked_overrides.items()
                if value is not None
            ]
            if specified:
                raise ValueError(
                    "final policy does not allow CLI overrides for: "
                    + ", ".join(specified)
                )
        args.confirmed_review = args.confirmed_review or production.review_root
        args.registry = args.registry or production.registry_path
        args.backbone = args.backbone or production.backbone
        args.output = args.output or production.calibration_root
        args.default_product = args.default_product or production.product
        args.product = args.product or [production.product]
        backend_override = single_component_backend_override(
            args.backend, args.component
        )
        args.backend_resolver = (
            (lambda _component: backend_override)
            if backend_override is not None
            else production.backend_for
        )
        args.fastv9_policy = (
            production.raw.get("continuous_update") or {}
        ).get("policy") == "fastv9"
        from fixed_holdout import excluded_keys

        args.holdout_keys = excluded_keys(production)
        threshold_config = production.threshold
        lifecycle_config = production.lifecycle
        promotion_config = production.model_promotion
    else:
        selected_backend = canonical_backend(args.backend or "bicov_v2_3")
        args.backend_resolver = lambda _component: selected_backend
    missing = [
        name
        for name in ("confirmed_review", "registry", "backbone", "output")
        if getattr(args, name) is None
    ]
    if missing:
        raise ValueError(
            "pass --config or provide: "
            + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        )
    if args.default_product is None and args.product and len(args.product) == 1:
        args.default_product = args.product[0]
    args.quantile = float(
        args.quantile
        if args.quantile is not None
        else threshold_config.get("quantile", 0.995)
    )
    args.underkill_limit = float(
        args.underkill_limit
        if args.underkill_limit is not None
        else threshold_config.get("underkill_limit", 0.005)
    )
    args.zero_underkill_margin_abs = float(
        threshold_config.get("zero_underkill_margin_abs", 1e-5)
    )
    args.zero_underkill_margin_relative = float(
        threshold_config.get("zero_underkill_margin_relative", 1e-5)
    )
    args.min_apply_ok = int(
        args.min_apply_ok
        if args.min_apply_ok is not None
        else threshold_config.get("min_apply_ok", 30)
    )
    args.min_apply_ng = int(
        args.min_apply_ng
        if args.min_apply_ng is not None
        else threshold_config.get("min_apply_ng", 10)
    )
    args.min_apply_ok_only = int(threshold_config.get("min_apply_ok_only", 1))
    args.ok_only_mode = str(
        threshold_config.get("ok_only_mode", "q995_ok_only")
    )
    args.ok_only_max_overkill_rate = float(
        threshold_config.get("ok_only_max_overkill_rate", 0.10)
    )
    args.ok_only_budget_tiers = threshold_config.get("ok_only_budget_tiers")
    args.exclude_training_images = bool(
        threshold_config.get("exclude_training_images", False)
    )
    if args.ok_only_mode not in {"q995_ok_only", OK_BUDGET_MODE}:
        raise ValueError(
            f"unsupported threshold.ok_only_mode: {args.ok_only_mode}"
        )
    budget_threshold([], args.ok_only_max_overkill_rate)
    for count in (0, 20, 21, 50, 51):
        tiered_budget_rate(
            count, args.ok_only_budget_tiers, args.ok_only_max_overkill_rate
        )
    if args.min_apply_ok_only < 1:
        raise ValueError("threshold.min_apply_ok_only must be positive")
    configured_max_change = (
        args.max_relative_change
        if args.max_relative_change is not None
        else threshold_config.get("max_relative_change", 0.15)
    )
    args.max_relative_change = (
        None if configured_max_change is None else float(configured_max_change)
    )
    args.first_apply_unlimited = bool(
        args.first_apply_unlimited
        if args.first_apply_unlimited is not None
        else threshold_config.get("first_apply_unlimited", True)
    )
    args.apply_mode = str(
        args.apply_mode
        if args.apply_mode is not None
        else threshold_config.get("apply_mode", "none")
    )
    args.threshold_ready_min_applies = int(
        lifecycle_config.get("threshold_ready_min_applies", 2)
    )
    args.threshold_ready_consecutive_rounds = int(
        lifecycle_config.get("threshold_ready_consecutive_rounds", 2)
    )
    args.threshold_ready_relative_tolerance = float(
        lifecycle_config.get("threshold_ready_relative_tolerance", 0.05)
    )
    args.threshold_ready_min_balanced_accuracy = float(
        lifecycle_config.get("threshold_ready_min_balanced_accuracy", 0.0)
    )
    args.threshold_ready_min_ok_only = int(
        lifecycle_config.get("threshold_ready_min_ok_only", 10)
    )
    args.threshold_ready_max_ok_only_overkill_rate = float(
        lifecycle_config.get("threshold_ready_max_ok_only_overkill_rate", 0.20)
    )
    args.promotion_metric = str(
        promotion_config.get("metric", "balanced_accuracy")
    ).strip()
    args.promotion_min_improvement = float(
        promotion_config.get("min_improvement", 0.02)
    )
    args.promotion_min_compare_ok = int(
        promotion_config.get("min_compare_ok", 30)
    )
    args.promotion_min_compare_ok_only = int(
        promotion_config.get("min_compare_ok_only", 3)
    )
    args.promotion_min_compare_ng = int(
        promotion_config.get("min_compare_ng", 10)
    )
    args.promotion_max_underkill_rate_increase = float(
        promotion_config.get("max_underkill_rate_increase", 0.02)
    )
    allowed_apply_modes = {
        "none",
        "q995_ok_only",
        "zero_underkill",
        "underkill_limited",
        "min_total_error",
    }
    if args.apply_mode not in allowed_apply_modes:
        raise ValueError(
            f"unsupported threshold apply_mode: {args.apply_mode!r}"
        )
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if not 0.0 < args.quantile < 1.0:
        raise ValueError("--quantile must be between 0 and 1")
    if not 0.0 <= args.underkill_limit <= 1.0:
        raise ValueError("--underkill-limit must be between 0 and 1")
    if args.min_apply_ok < 0 or args.min_apply_ng < 0:
        raise ValueError("minimum apply counts must be non-negative")
    if (
        args.threshold_ready_min_applies < 1
        or args.threshold_ready_consecutive_rounds < 1
    ):
        raise ValueError("Threshold readiness round counts must be positive")
    if not 0.0 <= args.threshold_ready_relative_tolerance < 1.0:
        raise ValueError(
            "Threshold readiness relative tolerance must be in [0, 1)"
        )
    if not 0.0 <= args.threshold_ready_min_balanced_accuracy <= 1.0:
        raise ValueError(
            "Threshold readiness minimum balanced accuracy must be in [0, 1]"
        )
    if args.promotion_metric not in {"balanced_accuracy", "accuracy"}:
        raise ValueError(
            "model_promotion.metric must be balanced_accuracy or accuracy"
        )
    if args.promotion_min_compare_ok < 0 or args.promotion_min_compare_ng < 0:
        raise ValueError("model promotion minimum counts must be non-negative")
    if not 0.0 <= args.promotion_min_improvement <= 1.0:
        raise ValueError(
            "model promotion minimum improvement must be in [0, 1]"
        )
    if not 0.0 <= args.promotion_max_underkill_rate_increase <= 1.0:
        raise ValueError("model promotion underkill increase must be in [0, 1]")
    if (
        args.max_relative_change is not None
        and not 0.0 <= args.max_relative_change <= 1.0
    ):
        raise ValueError("--max-relative-change must be between 0 and 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    args.confirmed_review = args.confirmed_review.resolve()
    args.registry = args.registry.resolve()
    args.backbone = args.backbone.resolve()
    args.output = args.output.resolve()
    args.run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.confirmed_review.is_dir():
        raise NotADirectoryError(args.confirmed_review)
    if not args.registry.is_file():
        raise FileNotFoundError(args.registry)
    if not args.backbone.exists():
        raise FileNotFoundError(args.backbone)
    args.output.mkdir(parents=True, exist_ok=True)

    pool_path = args.output / "confirmed_score_pool.csv"
    scores_path = (
        args.output / f"calibration_scores_{safe_name(args.run_id)}.csv"
    )
    candidates_path = args.output / "threshold_candidates.csv"
    run_report_path = (
        args.output / f"threshold_candidates_{safe_name(args.run_id)}.csv"
    )
    history_path = args.output / "threshold_history.csv"
    summary_path = (
        args.output / f"calibration_summary_{safe_name(args.run_id)}.json"
    )

    # One calibration round owns the pool from read through atomic write.
    with registry_lock(args.output / "calibration_run", timeout_seconds=3600):
        existing_pool = load_csv(pool_path)
        jobs = collect_review_jobs(args)
        new_jobs, hashes, duplicate_count, conflict_count = filter_new_jobs(
            jobs, existing_pool
        )
        logging.info(
            "review jobs=%s new=%s duplicate=%s conflicts=%s device=%s",
            len(jobs),
            len(new_jobs),
            duplicate_count,
            conflict_count,
            DEVICE,
        )
        emit_progress(
            "計算校準分數",
            completed=0,
            total=len(new_jobs),
            scope=args.run_id,
            unit="張",
            detail="本批複判影像",
        )
        score_rows = score_jobs(new_jobs, hashes, args)
        runtime_stats = getattr(args, "calibration_runtime_stats", None)
        if runtime_stats is not None:
            logging.info(
                "calibration execution: %s",
                json.dumps(runtime_stats, ensure_ascii=False),
            )
            print(
                "CALIBRATION_RUNTIME_JSON "
                + json.dumps(runtime_stats, ensure_ascii=False),
                flush=True,
            )
        emit_progress(
            "計算校準分數",
            completed=len(score_rows),
            total=len(new_jobs),
            scope=args.run_id,
            unit="張",
        )
        atomic_write_csv(scores_path, score_rows, SCORE_FIELDS)
        new_pool = build_new_pool_rows(score_rows)
        all_pool = existing_pool + new_pool
        atomic_write_csv(pool_path, all_pool, POOL_FIELDS)
        args.models_with_new_scores = {
            (
                row.get("product", ""),
                row.get("component", ""),
                row.get("backend", ""),
                row.get("model_version", ""),
            )
            for row in new_pool
        }
        args.new_score_hashes = {
            (
                tuple(
                    str(row.get(field) or "")
                    for field in (*MODEL_FIELDS, "model_version")
                ),
                str(row.get("image_sha256") or ""),
            )
            for row in new_pool
        }
        emit_progress("選擇與套用Threshold", scope=args.run_id)
        candidate_rows, history_rows = build_candidates(all_pool, args)
        atomic_write_csv(candidates_path, candidate_rows, CANDIDATE_FIELDS)
        atomic_write_csv(run_report_path, candidate_rows, CANDIDATE_FIELDS)
        append_csv(history_path, history_rows, HISTORY_FIELDS)
        summary = {
            "run_id": args.run_id,
            "created_at": now_text(),
            "review_root": str(args.confirmed_review),
            "registry": str(args.registry),
            "backbone": str(args.backbone),
            "review_job_count": len(jobs),
            "new_score_count": len(new_pool),
            "duplicate_count": duplicate_count,
            "label_conflict_count": conflict_count,
            "score_error_count": sum(
                bool(row.get("error")) for row in score_rows
            ),
            "pool_count": len(all_pool),
            "candidate_count": len(candidate_rows),
            "applied_count": len(history_rows),
            "apply_mode": args.apply_mode,
            "ok_only_mode": args.ok_only_mode,
            "ok_only_max_overkill_rate": args.ok_only_max_overkill_rate,
            "ok_only_budget_tiers": args.ok_only_budget_tiers,
            "exclude_training_images": args.exclude_training_images,
            "max_relative_change": args.max_relative_change,
            "first_apply_unlimited": args.first_apply_unlimited,
            "dry_run": args.dry_run,
            "model_version_isolation": True,
        }
        if runtime_stats is not None:
            summary["calibration_runtime"] = runtime_stats
            summary["calibration_runtime_totals"] = (
                args.calibration_runtime_totals
            )
            logging.info(
                "calibration execution totals including promotion scoring: %s",
                json.dumps(args.calibration_runtime_totals, ensure_ascii=False),
            )
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    emit_progress(
        "本批校準完成",
        detail=f'評估{len(candidate_rows)}個模型、套用{len(history_rows)}筆Threshold；分數錯誤{summary["score_error_count"]}筆',
    )


if __name__ == "__main__":
    main()
