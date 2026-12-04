"""Advance reviewed components through batched Hard-OK adaptation and calibration.

Run this command after human review has been placed under ``review_root``. It is
safe to schedule repeatedly: the Registry and content hashes determine whether
each component is waiting for review, needs candidate V2/V3, or should continue
threshold calibration. Supplying only ``--product`` processes reviewed
components for that product; supplying only ``--config`` processes reviewed
components across all products. Production inference uses only Active by
default; Candidate scoring and comparison are performed offline from the same
confirmed review labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any
from runtime_progress import emit_progress

from prepare_component_retrain import (
    MANIFEST_FIELDS,
    annotate_reviews,
    find_named_directory,
    list_labeled_reviews,
    load_sampling_index,
    materialize,
    prepare_retrain_split,
    resolve_component_directory,
)
import adaptation_policy
from production_config import canonical_backend, load_production_config
from production_ingest import safe_part
from production_registry import (
    activate_candidate_version,
    get_adaptation_state,
    identity_dict,
    load_registry,
    record_retraining_metadata,
    refresh_threshold_readiness,
    reject_candidate_version,
    resolve_component_version,
    update_adaptation_state,
)

CARRY_FIELDS = [
    *MANIFEST_FIELDS,
    "target_review_cycle",
    "target_path",
    "carry_status",
]
REVIEW_IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--product",
        help="optional product filter; omitted processes all reviewed products",
    )
    parser.add_argument(
        "--component",
        help="optional single component; requires --product",
    )
    parser.add_argument(
        "--backend",
        help="optional candidate backend; use this to try a different model",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help=(
            "start a new drift/manual adaptation incident from active review data; "
            "an existing candidate is replaced"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--review-date", help="YYYY-MM-DD used by daily retraining gates"
    )
    parser.add_argument(
        "--confirmed-labels",
        type=Path,
        help="Trusted RS/HUMAN CSV with receipt review_date",
    )
    parser.add_argument(
        "--legacy-sequential",
        action="store_true",
        help="use the original one-component-at-a-time executor for comparison/fallback",
    )
    parser.add_argument(
        "--component-batch-size",
        type=int,
        default=400,
        help=(
            "maximum components per shared-DINO subprocess; 400 stays below "
            "the Windows command-line limit while keeping normal 159-component runs in one batch"
        ),
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="stop a batch after the first failed component",
    )
    return parser.parse_args()


def atomic_write_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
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


def resolve_role(
    production: Any, product: str, component: str, role: str
) -> tuple[str, Path, dict[str, Any]]:
    return resolve_component_version(
        production.registry_path,
        identity_dict(product, component),
        role=role,
        preferred_backend=production.backend_for(component),
    )


def try_candidate(
    production: Any, product: str, component: str
) -> tuple[str, Path, dict[str, Any]] | None:
    try:
        return resolve_role(production, product, component, "candidate")
    except KeyError:
        return None


def component_has_review_images(
    production: Any, product: str, component: str
) -> bool:
    """Return whether a registered model unit has any human review images."""

    try:
        product_root = find_named_directory(
            production.review_root, product, "review product"
        )
        component_root = resolve_component_directory(product_root, component)
    except (FileNotFoundError, KeyError, RuntimeError):
        return False
    return any(
        path.is_file() and path.suffix.casefold() in REVIEW_IMAGE_SUFFIXES
        for path in component_root.rglob("*")
    )


def discover_review_targets(
    production: Any, product_filter: str | None = None
) -> list[tuple[str, str]]:
    """Find unique registered product/components that contain human reviews."""

    wanted = str(product_filter or "").strip().casefold()
    registry = load_registry(production.registry_path)
    identities: set[tuple[str, str]] = set()
    for unit in registry.get("models", {}).values():
        identity = unit.get("identity") or {}
        product = str(identity.get("product") or "").strip()
        component = str(identity.get("component") or "").strip()
        if not product or not component:
            continue
        if wanted and product.casefold() != wanted:
            continue
        channels = (
            production.channels_for(product)
            if hasattr(production, "channels_for")
            else ("mixed",)
        )
        if channels != ("mixed",) and not any(
            component.casefold().endswith("__" + view) for view in channels
        ):
            continue
        if component_has_review_images(production, product, component):
            identities.add((product, component))
    return sorted(
        identities, key=lambda item: (item[0].casefold(), item[1].casefold())
    )


def requested_targets(
    production: Any,
    *,
    product: str | None,
    component: str | None,
) -> list[tuple[str, str]]:
    """Resolve CLI selection into one target or reviewed batch targets."""

    selected_product = str(product or "").strip()
    selected_component = str(component or "").strip()
    if selected_component and not selected_product:
        raise ValueError("--component requires --product")
    if selected_component:
        return [(selected_product, selected_component)]
    return discover_review_targets(production, selected_product or None)


def tracked_review_stats(
    production: Any,
    *,
    product: str,
    component: str,
    backend: str,
    version: dict[str, Any],
    exclude_hashes: set[str] | None = None,
    review_date: str | None = None,
    confirmed_labels: Path | None = None,
) -> dict[str, Any]:
    review_product_root = find_named_directory(
        production.review_root, product, "review product"
    )
    component_root = resolve_component_directory(review_product_root, component)
    cycle = str(version.get("review_cycle") or "initial")
    rows = list_labeled_reviews(component_root, cycle)
    from fixed_holdout import filter_reviews

    rows = filter_reviews(production, product, component, rows)
    sampling = load_sampling_index(
        production.review_queue_root / "sampling_history.csv",
        product=product,
        component=component_root.name,
        backend=backend,
        model_version=str(version["version_id"]),
    )
    rows = annotate_reviews(rows, sampling)
    excluded = {value.lower() for value in exclude_hashes or set()}
    tracked = [
        row
        for row in rows
        if row.prediction_at_sampling in {"OK", "NG"}
        and row.content_sha256.lower() not in excluded
    ]
    # Restrict only trigger evidence. Training, calibration and consumed-hash
    # baselines deliberately continue to use the complete reviewed history.
    gate_uses_forward_date = False
    if review_date is not None:
        date.fromisoformat(review_date)
        if confirmed_labels is not None:
            dated_labels = set()
            with Path(confirmed_labels).open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                for item in csv.DictReader(stream):
                    if (
                        str(item.get("product") or "").casefold()
                        != product.casefold()
                        or str(item.get("component") or "").casefold()
                        != component_root.name.casefold()
                    ):
                        continue
                    # Late historical RS enters a forward gate without changing
                    # its original review date or prediction/model provenance.
                    label_date = str(
                        item.get("gate_review_date")
                        or item.get("review_date")
                        or ""
                    )
                    gate_uses_forward_date |= bool(
                        item.get("gate_review_date")
                        and item["gate_review_date"] != item.get("review_date")
                    )
                    date.fromisoformat(label_date)
                    if item.get("gate_review_date") and label_date < str(
                        item["review_date"]
                    ):
                        raise ValueError(
                            "feedback gate cannot precede original review date"
                        )
                    if label_date != review_date:
                        continue
                    label = str(item.get("ground_truth") or "").strip().upper()
                    if (
                        item.get("label_source") not in {"RS", "HUMAN"}
                        or not item.get("reference_id")
                        or label not in {"OK", "NG"}
                    ):
                        raise ValueError(
                            "daily retraining gates require confirmed RS/HUMAN labels"
                        )
                    dated_labels.add(
                        (str(item["sha256"]).strip().lower(), label)
                    )
            tracked = [
                row
                for row in tracked
                if (row.content_sha256.lower(), row.human_label) in dated_labels
            ]
        else:
            tracked = [row for row in tracked if row.review_date == review_date]
    confirmed_ok = sum(row.human_label == "OK" for row in tracked)
    confirmed_ng = sum(row.human_label == "NG" for row in tracked)
    hard_ok = sum(
        row.human_label == "OK" and row.prediction_at_sampling == "NG"
        for row in tracked
    )
    underkill = sum(
        row.human_label == "NG" and row.prediction_at_sampling == "OK"
        for row in tracked
    )
    return {
        "review_cycle": cycle,
        "tracked_review_images": len(tracked),
        "confirmed_ok": confirmed_ok,
        "confirmed_ng": confirmed_ng,
        "hard_ok": hard_ok,
        "overkill_rate": hard_ok / confirmed_ok if confirmed_ok else None,
        "underkill": underkill,
        "underkill_rate": underkill / confirmed_ng if confirmed_ng else None,
        "tracked_hashes": sorted(row.content_sha256 for row in tracked),
        "excluded_baseline_images": len(excluded),
        "retraining_gate_scope": "daily" if review_date else "cumulative",
        "retraining_gate_date": review_date,
        "retraining_gate_date_source": (
            "confirmed_labels.gate_review_date"
            if confirmed_labels and review_date and gate_uses_forward_date
            else "confirmed_labels.review_date"
            if confirmed_labels and review_date
            else "review_folder_date"
            if review_date
            else None
        ),
    }


def gate_date_args(
    production, args=None, *, review_date=None, confirmed_labels=None
):
    if production.retraining.get("gate_scope", "cumulative") != "daily":
        return {}
    selected = (
        review_date
        or getattr(args, "review_date", None)
        or date.today().isoformat()
    )
    date.fromisoformat(selected)
    return dict(
        review_date=selected,
        confirmed_labels=confirmed_labels
        or getattr(args, "confirmed_labels", None),
    )


def fastv9_enabled(production) -> bool:
    return (getattr(production, "raw", {}).get("continuous_update") or {}).get(
        "policy"
    ) == "fastv9"


def has_new_confirmed_ng(production, *, product, component, version) -> bool:
    """Include carried NG, not just images having an active sampling record."""
    product_root = find_named_directory(
        production.review_root, product, "review product"
    )
    component_root = resolve_component_directory(product_root, component)
    reviews = list_labeled_reviews(
        component_root, str(version.get("review_cycle") or "initial")
    )
    from fixed_holdout import filter_reviews, excluded_keys

    reviews = filter_reviews(production, product, component, reviews)
    pending = {
        row.content_sha256.lower() for row in reviews if row.human_label == "NG"
    }
    if fastv9_enabled(production):
        from confirmed_ng_feedback import component_ng_images

        excluded = excluded_keys(production)
        pending.update(
            h
            for h in component_ng_images(component_root)
            if (product, component, h) not in excluded
        )
    # Scoring alone does not consume an NG: calibration may still lack enough OK.
    # Only a successful threshold evaluation for this version consumes its hashes.
    for event in reversed(version.get("threshold_history") or []):
        metadata = event.get("metadata") or {}
        if "confirmed_ng_hashes" in metadata:
            pending.difference_update(
                str(h).lower() for h in metadata["confirmed_ng_hashes"]
            )
            break
    return bool(pending)


def continuous_action(
    production, *, action, reason, product, component, version
):
    if not fastv9_enabled(production) or action == "TRAIN_CANDIDATE":
        return action, reason
    if has_new_confirmed_ng(
        production, product=product, component=component, version=version
    ):
        return (
            "CALIBRATE",
            "new confirmed NG requires configured threshold evaluation, including READY models",
        )
    if str(version.get("threshold_status") or "").upper() == "READY":
        return (
            "HOLD_THRESHOLD",
            "READY: no new confirmed NG and retraining gate not met",
        )
    return action, reason


def resume_finalized_review(
    production,
    *,
    product,
    component,
    backend,
    version,
    state,
    candidate,
    review_date=None,
    confirmed_labels=None,
):
    """Recheck confirmed reviews without resetting an incident or its attempt count.

    Opt-in only. The original first/second gates, observation baseline and candidate
    comparison remain authoritative; an unlabeled NG event never authorizes training.
    This function only creates a local planning view, including during dry runs.
    """
    enabled = (
        getattr(production, "raw", {}).get("continuous_update") or {}
    ).get("resume_finalized", False)
    closed = (
        str(state.get("status", "")).upper() in {"FROZEN", "COMPLETED"}
        or str(version.get("deployment_status", "")).upper() == "MONITORING"
    )
    if not enabled or not closed:
        return False, state
    if candidate is not None:
        # Continue the existing candidate, never replace it with a new incident.
        return True, state
    if state.get("pending_candidate_version"):
        raise RuntimeError(
            "pending candidate is missing from registry; recover before updating"
        )
    count = int(state.get("attempt_count") or 0)
    if fastv9_enabled(production):
        return True, dict(
            state,
            status="SECOND_ROUND_OBSERVING" if count else "IDLE",
            _resumed_from=state.get("status"),
        )
    settings = production.retraining
    if adaptation_policy.round_limit_reached(
        count, int(settings["max_adaptation_rounds"])
    ):
        return False, state
    try:
        stats = tracked_review_stats(
            production,
            product=product,
            component=component,
            backend=backend,
            version=version,
            exclude_hashes=set(state.get("observation_baseline_hashes") or []),
            **gate_date_args(
                production,
                review_date=review_date,
                confirmed_labels=confirmed_labels,
            ),
        )
    except FileNotFoundError:
        return False, state
    action, _reason = adaptation_policy.decide_action(
        adaptation_round=count,
        stats=stats,
        minimum_second_round_ok=int(settings["second_round_min_confirmed_ok"]),
        second_round_overkill_threshold=float(
            settings["second_round_overkill_threshold"]
        ),
        maximum_rounds=int(settings["max_adaptation_rounds"]),
        small_sample_trigger=settings.get("small_sample_trigger"),
    )
    if action != "TRAIN_CANDIDATE":
        return False, state
    return True, dict(
        state,
        status="SECOND_ROUND_OBSERVING" if count else "IDLE",
        _resumed_from=state.get("status"),
    )


def carry_calibration_rows(
    production: Any,
    *,
    product: str,
    component: str,
    target_version: dict[str, Any],
    split_rows: list[dict[str, str]],
    file_action: str,
    dry_run: bool,
) -> tuple[Path, int]:
    target_cycle = str(target_version.get("review_cycle") or "")
    target_version_id = str(target_version.get("version_id") or "")
    if not target_cycle or not target_version_id:
        raise ValueError("candidate version is missing review_cycle/version_id")
    carried: list[dict[str, Any]] = []
    for row in split_rows:
        assignment = str(row.get("split_assignment") or "")
        if not assignment.startswith("calibration_"):
            continue
        source = Path(str(row["source_path"]))
        label = str(row["human_label"]).upper()
        date = safe_part(str(row.get("review_date") or "undated"))
        destination = (
            production.review_root
            / safe_part(product)
            / safe_part(component)
            / safe_part(target_cycle)
            / label
            / date
            / f"carry_{str(row['content_sha256'])[:20]}{source.suffix.casefold()}"
        )
        if destination.is_file():
            status = "already_present"
        elif dry_run:
            status = "would_create"
        else:
            materialize(source, destination, file_action)
            status = "created"
        carried.append(
            {
                **row,
                "target_review_cycle": target_cycle,
                "target_path": str(destination),
                "carry_status": status,
            }
        )
    manifest_path = (
        production.calibration_root
        / "retrain_workflow"
        / safe_part(product)
        / safe_part(component)
        / safe_part(target_version_id)
        / "carried_calibration_labels.csv"
    )
    if not dry_run:
        existing: list[dict[str, Any]] = []
        if manifest_path.is_file():
            with manifest_path.open(
                "r", newline="", encoding="utf-8-sig"
            ) as stream:
                existing = list(csv.DictReader(stream))
        merged = {
            (
                str(row.get("content_sha256") or ""),
                str(row.get("human_label") or ""),
            ): row
            for row in existing
        }
        for row in carried:
            merged[(str(row["content_sha256"]), str(row["human_label"]))] = row
        atomic_write_csv(manifest_path, list(merged.values()), CARRY_FIELDS)
    return manifest_path, len(carried)


def run_checked(command: list[str], *, dry_run: bool) -> None:
    print("command: " + subprocess.list2cmdline(command), flush=True)
    if not dry_run:
        from time import perf_counter

        started = perf_counter()
        succeeded = False
        try:
            subprocess.run(command, check=True)
            succeeded = True
        finally:
            print(
                "STAGE_TIMING_JSON "
                + json.dumps(
                    {
                        "command": list(map(str, command)),
                        "elapsed_seconds": perf_counter() - started,
                        "succeeded": succeeded,
                    }
                ),
                flush=True,
            )


def calibrate(
    release_root: Path,
    config_path: Path,
    product: str,
    component: str,
    backend: str,
    role: str,
    run_id: str,
    dry_run: bool,
) -> None:
    command = [
        sys.executable,
        str(release_root / "threshold_calibrator_multimodel.py"),
        "--config",
        str(config_path),
        "--product",
        product,
        "--component",
        component,
        "--backend",
        backend,
        "--model-role",
        role,
        "--run-id",
        run_id,
    ]
    if dry_run:
        command.append("--dry-run")
    run_checked(command, dry_run=dry_run)


def calibration_rows_from_active(
    production: Any,
    *,
    product: str,
    component: str,
    active_backend: str,
    active_version: dict[str, Any],
    candidate_version: dict[str, Any],
) -> list[dict[str, str]]:
    """Build idempotent offline Candidate labels from Active human review data."""

    product_root = find_named_directory(
        production.review_root, product, "review product"
    )
    component_root = resolve_component_directory(product_root, component)
    source_cycle = str(active_version.get("review_cycle") or "initial")
    rows = list_labeled_reviews(component_root, source_cycle)
    from fixed_holdout import filter_reviews

    rows = filter_reviews(production, product, component, rows)
    sampling = load_sampling_index(
        production.review_queue_root / "sampling_history.csv",
        product=product,
        component=component_root.name,
        backend=active_backend,
        model_version=str(active_version["version_id"]),
    )
    rows = annotate_reviews(rows, sampling)

    train_hashes: set[str] = set()
    split_path = Path(
        str(
            (candidate_version.get("retraining") or {}).get("split_manifest")
            or ""
        )
    )
    if split_path.is_file():
        with split_path.open("r", newline="", encoding="utf-8-sig") as stream:
            for item in csv.DictReader(stream):
                if str(item.get("split_assignment") or "") == "train_hard_ok":
                    train_hashes.add(
                        str(item.get("content_sha256") or "").lower()
                    )

    output: list[dict[str, str]] = []
    for row in rows:
        prediction = row.prediction_at_sampling
        if prediction not in {"OK", "NG"}:
            continue
        if row.content_sha256.lower() in train_hashes:
            continue
        if row.human_label == "NG":
            assignment = "calibration_confirmed_ng"
        elif prediction == "NG":
            assignment = "calibration_hard_ok"
        else:
            assignment = "calibration_easy_ok"
        values = {field: "" for field in MANIFEST_FIELDS}
        values.update(
            {
                "source_type": "offline_active_review",
                "product": product,
                "component": component_root.name,
                "source_backend": active_backend,
                "source_model_version": str(active_version["version_id"]),
                "source_review_cycle": source_cycle,
                "review_date": row.review_date,
                "human_label": row.human_label,
                "prediction_at_sampling": prediction,
                "sampling_bucket": row.sampling_bucket,
                "score_at_sampling": row.score_at_sampling,
                "split_assignment": assignment,
                "source_path": str(row.path),
                "content_sha256": row.content_sha256,
                "materialization_status": "source_review",
            }
        )
        output.append(values)
    return output


def refresh_active_readiness(
    production: Any,
    product: str,
    component: str,
) -> dict[str, Any]:
    backend, _path, version = resolve_role(
        production, product, component, "active"
    )
    lifecycle = production.lifecycle
    return refresh_threshold_readiness(
        production.registry_path,
        identity_dict(product, component),
        backend,
        str(version["version_id"]),
        minimum_applies=int(lifecycle.get("threshold_ready_min_applies", 2)),
        consecutive_rounds=int(
            lifecycle.get("threshold_ready_consecutive_rounds", 2)
        ),
        relative_tolerance=float(
            lifecycle.get("threshold_ready_relative_tolerance", 0.05)
        ),
        minimum_balanced_accuracy=float(
            lifecycle.get("threshold_ready_min_balanced_accuracy", 0.0)
        ),
        minimum_ok_only=int(lifecycle.get("threshold_ready_min_ok_only", 10)),
        maximum_ok_only_overkill_rate=float(
            lifecycle.get("threshold_ready_max_ok_only_overkill_rate", 0.20)
        ),
    )


def resolve_candidate_outcome(
    production: Any,
    *,
    product: str,
    component: str,
    candidate_backend: str,
    candidate_version: dict[str, Any],
    attempt_count: int,
    maximum_rounds: int,
) -> dict[str, Any]:
    """Accept/reject one evaluated Candidate and begin the correct next phase."""

    identity = identity_dict(product, component)
    evaluation = candidate_version.get("promotion_evaluation") or {}
    status = str(evaluation.get("status") or "WAITING").upper()
    if status not in {"PASS", "FAIL"}:
        return {"status": "CANDIDATE_WAITING", "evaluation": evaluation}

    candidate_id = str(candidate_version["version_id"])
    if status == "PASS":
        activate_candidate_version(
            production.registry_path,
            identity,
            candidate_backend,
            candidate_id,
            metadata={"promotion_evaluation": evaluation},
        )
        result = "PASS_ACTIVATED"
    else:
        reject_candidate_version(
            production.registry_path,
            identity,
            candidate_backend,
            candidate_id,
            metadata={"promotion_evaluation": evaluation},
        )
        result = "FAIL_REJECTED"

    active_backend, _active_path, active_version = resolve_role(
        production, product, component, "active"
    )
    active_stats = tracked_review_stats(
        production,
        product=product,
        component=component,
        backend=active_backend,
        version=active_version,
    )
    completed = adaptation_policy.round_limit_reached(
        attempt_count, maximum_rounds
    ) or (fastv9_enabled(production) and attempt_count >= 2)
    next_status = "COMPLETED" if completed else "SECOND_ROUND_OBSERVING"
    update_adaptation_state(
        production.registry_path,
        identity,
        {
            "status": next_status,
            "attempt_count": attempt_count,
            "pending_candidate_backend": None,
            "pending_candidate_version": None,
            "observation_baseline_hashes": list(active_stats["tracked_hashes"]),
            "last_attempt_result": result,
        },
        event="CANDIDATE_EVALUATION_RESOLVED",
        metadata={
            "candidate_backend": candidate_backend,
            "candidate_version": candidate_id,
            "active_backend": active_backend,
            "active_version": str(active_version["version_id"]),
            "evaluation": evaluation,
        },
    )
    # A previously READY Active must be re-evaluated when a new adaptation
    # observation starts; otherwise its stale READY lock blocks calibration.
    readiness = refresh_active_readiness(production, product, component)
    return {
        "status": result,
        "next_status": next_status,
        "active_backend": active_backend,
        "active_version": str(active_version["version_id"]),
        "readiness": readiness,
        "evaluation": evaluation,
    }


def advance_component(
    args: argparse.Namespace,
    production: Any,
    release_root: Path,
    *,
    product: str,
    component: str,
) -> dict[str, Any]:
    settings = production.retraining
    identity = identity_dict(product, component)
    active_backend, _active_path, active_version = resolve_role(
        production, product, component, "active"
    )
    if fastv9_enabled(production):
        from sample_waiting import unchanged_waiting

        if unchanged_waiting(
            production, product, component, active_backend, active_version
        ):
            held = dict(
                schema_version=2,
                product=product,
                component=component,
                action="HOLD_THRESHOLD",
                reason="WAITING_SAMPLES: no new eligible confirmed images",
                active_backend=active_backend,
                active_version=str(active_version["version_id"]),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            print(json.dumps(held, ensure_ascii=False, indent=2), flush=True)
            return held
    candidate = try_candidate(production, product, component)
    explicit_backend = canonical_backend(args.backend) if args.backend else None

    restart = bool(args.restart)
    if explicit_backend is not None:
        comparison_backend = (
            candidate[0] if candidate is not None else active_backend
        )
        restart = restart or explicit_backend != comparison_backend
    if restart and not args.dry_run:
        update_adaptation_state(
            production.registry_path,
            identity,
            {
                "incident_id": uuid.uuid4().hex,
                "status": "IDLE",
                "attempt_count": 0,
                "pending_candidate_backend": None,
                "pending_candidate_version": None,
                "observation_baseline_hashes": [],
                "last_attempt_result": None,
            },
            event="ADAPTATION_INCIDENT_RESTARTED",
            reset=True,
        )
    state = get_adaptation_state(production.registry_path, identity)
    if not state.get("incident_id") and not args.dry_run:
        state = update_adaptation_state(
            production.registry_path,
            identity,
            {"incident_id": uuid.uuid4().hex},
            event="ADAPTATION_INCIDENT_INITIALIZED",
        )

    # Recover attempt count from a v2 registry produced by the previous workflow.
    if candidate is not None and int(state.get("attempt_count") or 0) == 0:
        legacy_round = int(
            (candidate[2].get("retraining") or {}).get("adaptation_round", 0)
        )
        if legacy_round > 0 and not args.dry_run:
            state = update_adaptation_state(
                production.registry_path,
                identity,
                {
                    "status": "CANDIDATE_EVALUATION",
                    "attempt_count": legacy_round,
                    "pending_candidate_backend": candidate[0],
                    "pending_candidate_version": str(
                        candidate[2]["version_id"]
                    ),
                },
                event="LEGACY_CANDIDATE_STATE_RECOVERED",
            )

    resumed, state = (
        resume_finalized_review(
            production,
            product=product,
            component=component,
            backend=active_backend,
            version=active_version,
            state=state,
            candidate=candidate,
            review_date=getattr(args, "review_date", None),
            confirmed_labels=getattr(args, "confirmed_labels", None),
        )
        if not restart
        else (False, state)
    )
    deployment = str(
        active_version.get("deployment_status") or "SHADOW"
    ).upper()
    if (
        not restart
        and not resumed
        and (
            deployment == "MONITORING"
            or str(state.get("status") or "").upper() == "FROZEN"
        )
    ):
        plan = {
            "schema_version": 2,
            "product": product,
            "component": component,
            "action": "FROZEN",
            "reason": "finalized model requires --restart for a new drift/manual incident",
            "active_backend": active_backend,
            "active_version": str(active_version["version_id"]),
            "adaptation": state,
            "dry_run": args.dry_run,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return plan

    file_action = str(production.ingestion.get("file_action", "copy")).lower()
    maximum_rounds = int(settings["max_adaptation_rounds"])

    # A Candidate never needs to run beside Active in production. New Active
    # review labels are copied into its isolated cycle and scored offline here.
    if candidate is not None and not restart:
        candidate_backend, _candidate_path, candidate_version = candidate
        active_rows = calibration_rows_from_active(
            production,
            product=product,
            component=component,
            active_backend=active_backend,
            active_version=active_version,
            candidate_version=candidate_version,
        )
        carry_manifest, carried_count = carry_calibration_rows(
            production,
            product=product,
            component=component,
            target_version=candidate_version,
            split_rows=active_rows,
            file_action=file_action,
            dry_run=args.dry_run,
        )
        plan = {
            "schema_version": 2,
            "product": product,
            "component": component,
            "action": "EVALUATE_CANDIDATE_OFFLINE",
            "active_backend": active_backend,
            "active_version": str(active_version["version_id"]),
            "candidate_backend": candidate_backend,
            "candidate_version": str(candidate_version["version_id"]),
            "offline_labels": carried_count,
            "carry_manifest": str(carry_manifest),
            "adaptation": state,
            "dry_run": args.dry_run,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return plan
        calibrate(
            release_root,
            args.config.resolve(),
            product,
            component,
            candidate_backend,
            "candidate",
            "candidate_offline_" + datetime.now().strftime("%Y%m%d_%H%M%S"),
            False,
        )
        refreshed = try_candidate(production, product, component)
        if refreshed is None:
            raise RuntimeError(
                "candidate disappeared during offline calibration"
            )
        outcome = resolve_candidate_outcome(
            production,
            product=product,
            component=component,
            candidate_backend=refreshed[0],
            candidate_version=refreshed[2],
            attempt_count=max(1, int(state.get("attempt_count") or 0)),
            maximum_rounds=maximum_rounds,
        )
        plan["candidate_outcome"] = outcome
        if outcome["status"] in {"CANDIDATE_WAITING", "FAIL_REJECTED"}:
            # A rejected or still-pending Candidate must not pause calibration
            # of the model actually serving production inference.
            calibrate(
                release_root,
                args.config.resolve(),
                product,
                component,
                active_backend,
                "active",
                "active_while_candidate_waits_"
                + datetime.now().strftime("%Y%m%d_%H%M%S"),
                False,
            )
            plan["active_calibrated_after_candidate"] = True
            if outcome["status"] == "CANDIDATE_WAITING":
                plan["active_calibrated_while_candidate_waits"] = True
        print(
            json.dumps(
                {"candidate_outcome": outcome}, ensure_ascii=False, indent=2
            )
        )
        return plan

    adaptation_round = int(state.get("attempt_count") or 0)
    observation_status = str(state.get("status") or "IDLE").upper()
    excluded_hashes = (
        set(state.get("observation_baseline_hashes") or [])
        if observation_status == "SECOND_ROUND_OBSERVING"
        or fastv9_enabled(production)
        else set()
    )
    stats = tracked_review_stats(
        production,
        product=product,
        component=component,
        backend=active_backend,
        version=active_version,
        exclude_hashes=excluded_hashes,
        **gate_date_args(production, args),
    )
    action, reason = adaptation_policy.decide_action(
        adaptation_round=adaptation_round,
        stats=stats,
        minimum_second_round_ok=int(settings["second_round_min_confirmed_ok"]),
        second_round_overkill_threshold=float(
            settings["second_round_overkill_threshold"]
        ),
        maximum_rounds=maximum_rounds,
        small_sample_trigger=settings.get("small_sample_trigger"),
    )
    action, reason = continuous_action(
        production,
        action=action,
        reason=reason,
        product=product,
        component=component,
        version=active_version,
    )
    if observation_status in {"COMPLETED", "FROZEN"}:
        action, reason = "CALIBRATE", "adaptation attempts are resolved"
    elif adaptation_policy.round_limit_reached(
        adaptation_round, maximum_rounds
    ):
        action, reason = (
            "CALIBRATE",
            "maximum automatic adaptation attempts reached",
        )
        if not args.dry_run:
            state = update_adaptation_state(
                production.registry_path,
                identity,
                {"status": "COMPLETED"},
                event="ADAPTATION_COMPLETED_MAX_ATTEMPTS",
            )
    elif (
        adaptation_round > 0
        and action == "CALIBRATE"
        and observation_status == "SECOND_ROUND_OBSERVING"
    ):
        if not args.dry_run:
            state = update_adaptation_state(
                production.registry_path,
                identity,
                {"status": "COMPLETED"},
                event="SECOND_ROUND_OBSERVATION_PASSED",
                metadata={"review_stats": stats},
            )
        reason = (
            "second-round observation passed; continue Threshold finalization"
        )

    target_backend = explicit_backend or active_backend
    run_id = safe_part(
        datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        + "_"
        + product
        + "_"
        + component
    )
    plan: dict[str, Any] = {
        "schema_version": 2,
        "product": product,
        "component": component,
        "source_role": "active",
        "source_backend": active_backend,
        "source_version": str(active_version["version_id"]),
        "source_review_cycle": str(
            active_version.get("review_cycle") or "initial"
        ),
        "adaptation_round": adaptation_round,
        "adaptation_status": observation_status,
        "resumed_from_status": state.get("_resumed_from"),
        "target_backend": target_backend,
        "review_stats": stats,
        "action": action,
        "reason": reason,
        "dry_run": args.dry_run,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if action == "HOLD_THRESHOLD":
        return plan
    if action == "WAITING_SECOND_REVIEW":
        if not args.dry_run:
            # The 15-OK gate controls only a second retraining attempt. Keep
            # calibrating Active from new human labels during observation.
            if (
                str(active_version.get("threshold_status") or "").upper()
                == "READY"
            ):
                plan["threshold_readiness"] = refresh_active_readiness(
                    production, product, component
                )
            calibrate(
                release_root,
                args.config.resolve(),
                product,
                component,
                active_backend,
                "active",
                f"active_while_second_review_waits_{run_id}",
                False,
            )
            plan["active_calibrated_while_second_review_waits"] = True
        return plan
    if action.startswith("WAITING_"):
        return plan
    if action == "CALIBRATE":
        calibrate(
            release_root,
            args.config.resolve(),
            product,
            component,
            active_backend,
            "active",
            f"workflow_{run_id}",
            args.dry_run,
        )
        if (
            not args.dry_run
            and str(state.get("status") or "").upper() == "COMPLETED"
        ):
            plan["threshold_readiness"] = refresh_active_readiness(
                production, product, component
            )
        return plan

    split_summary, split_rows = prepare_retrain_split(
        production,
        product=product,
        requested_component=component,
        source_model_role="active",
        train_ratio=float(settings["hard_ok_train_ratio"]),
        seed=int(settings["split_seed"]),
        run_id=run_id,
        file_action=file_action,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {"retrain_split": split_summary}, ensure_ascii=False, indent=2
        )
    )
    if int(split_summary["train_hard_ok"]) == 0:
        print(
            "No new Hard OK is eligible for training; continuing calibration."
        )
        calibrate(
            release_root,
            args.config.resolve(),
            product,
            component,
            active_backend,
            "active",
            f"workflow_{run_id}",
            args.dry_run,
        )
        return plan
    if args.dry_run:
        return plan

    train_command = [
        sys.executable,
        str(release_root / "auto_train_multimodel_fast.py"),
        "--config",
        str(args.config.resolve()),
        "--component",
        component,
        "--backend",
        target_backend,
        "--registration-role",
        "candidate",
        "--seed",
        str(settings["split_seed"]),
    ]
    run_checked(train_command, dry_run=False)
    candidate_backend, _candidate_path, candidate_version = (
        resolve_component_version(
            production.registry_path,
            identity,
            role="candidate",
            preferred_backend=target_backend,
        )
    )
    if str(candidate_version["version_id"]) == str(
        active_version["version_id"]
    ):
        raise RuntimeError("training did not register a new candidate version")
    carry_manifest, carried_count = carry_calibration_rows(
        production,
        product=product,
        component=component,
        target_version=candidate_version,
        split_rows=split_rows,
        file_action=file_action,
        dry_run=False,
    )
    new_round = adaptation_round + 1
    record_retraining_metadata(
        production.registry_path,
        identity,
        candidate_backend,
        str(candidate_version["version_id"]),
        {
            "adaptation_round": new_round,
            "source_role": "active",
            "source_backend": active_backend,
            "source_version": str(active_version["version_id"]),
            "source_review_cycle": str(
                active_version.get("review_cycle") or "initial"
            ),
            "split_manifest": str(split_summary["manifest_path"]),
            "carried_calibration_manifest": str(carry_manifest),
            "train_hard_ok": int(split_summary["train_hard_ok"]),
            "calibration_hard_ok": int(split_summary["calibration_hard_ok"]),
            "carried_calibration_images": carried_count,
            "trigger_reason": reason,
        },
    )
    update_adaptation_state(
        production.registry_path,
        identity,
        {
            "status": "CANDIDATE_EVALUATION",
            "attempt_count": new_round,
            "pending_candidate_backend": candidate_backend,
            "pending_candidate_version": str(candidate_version["version_id"]),
            "last_attempt_result": None,
        },
        event="ADAPTATION_ATTEMPT_TRAINED",
        metadata={
            "trigger_reason": reason,
            "source_backend": active_backend,
            "source_version": str(active_version["version_id"]),
        },
    )
    calibrate(
        release_root,
        args.config.resolve(),
        product,
        component,
        candidate_backend,
        "candidate",
        f"workflow_{run_id}",
        False,
    )
    refreshed = try_candidate(production, product, component)
    if refreshed is None:
        raise RuntimeError("candidate disappeared after calibration")
    outcome = resolve_candidate_outcome(
        production,
        product=product,
        component=component,
        candidate_backend=refreshed[0],
        candidate_version=refreshed[2],
        attempt_count=new_round,
        maximum_rounds=maximum_rounds,
    )
    plan["candidate_outcome"] = outcome
    if outcome["status"] == "FAIL_REJECTED" or (
        fastv9_enabled(production) and outcome["status"] == "CANDIDATE_WAITING"
    ):
        calibrate(
            release_root,
            args.config.resolve(),
            product,
            component,
            active_backend,
            "active",
            f"active_after_candidate_rejected_{run_id}",
            False,
        )
        plan["active_calibrated_after_candidate"] = True
    print(
        json.dumps({"candidate_outcome": outcome}, ensure_ascii=False, indent=2)
    )
    return plan


def batch_calibrate(
    *,
    args: argparse.Namespace,
    production: Any,
    release_root: Path,
    items: list[dict[str, Any]],
    role: str,
    run_prefix: str,
) -> None:
    """Calibrate compatible components together so one process owns one DINO."""

    if not items:
        return
    emit_progress(
        "校準Threshold",
        completed=0,
        total=len(items),
        scope=role,
        detail="候選模型" if role == "candidate" else "目前模型",
    )
    compatible: dict[str, list[dict[str, Any]]] = {}
    fallback: list[dict[str, Any]] = []
    for item in items:
        configured = canonical_backend(
            production.backend_for(item["component"])
        )
        if item["backend"] == configured:
            compatible.setdefault(item["product"], []).append(item)
        else:
            # A manually switched backend cannot currently be represented by the
            # production config's multi-component resolver. Preserve legacy
            # behavior for this uncommon case.
            fallback.append(item)

    for product, group in compatible.items():
        for batch_index, start in enumerate(
            range(0, len(group), args.component_batch_size), start=1
        ):
            batch = group[start : start + args.component_batch_size]
            command = [
                sys.executable,
                str(release_root / "threshold_calibrator_multimodel.py"),
                "--config",
                str(args.config.resolve()),
                "--product",
                product,
                "--model-role",
                role,
                "--run-id",
                (
                    f"{run_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    f"_b{batch_index:03d}"
                ),
            ]
            for item in batch:
                command.extend(["--component", item["component"]])
            run_checked(command, dry_run=args.dry_run)

    for item in fallback:
        calibrate(
            release_root,
            args.config.resolve(),
            item["product"],
            item["component"],
            item["backend"],
            role,
            f"{run_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            args.dry_run,
        )


def prepare_batch_component(
    args: argparse.Namespace,
    production: Any,
    *,
    product: str,
    component: str,
) -> dict[str, Any]:
    """Run the original policy planning without launching DINO subprocesses."""

    settings = production.retraining
    identity = identity_dict(product, component)
    active_backend, _active_path, active_version = resolve_role(
        production, product, component, "active"
    )
    if fastv9_enabled(production):
        from sample_waiting import unchanged_waiting

        if unchanged_waiting(
            production, product, component, active_backend, active_version
        ):
            held = dict(
                schema_version=2,
                product=product,
                component=component,
                action="HOLD_THRESHOLD",
                reason="WAITING_SAMPLES: no new eligible confirmed images",
                active_backend=active_backend,
                active_version=str(active_version["version_id"]),
                dry_run=bool(getattr(args, "dry_run", False)),
            )
            print(json.dumps(held, ensure_ascii=False, indent=2), flush=True)
            return {"kind": "done", "plan": held}
    candidate = try_candidate(production, product, component)
    state = get_adaptation_state(production.registry_path, identity)
    if not state.get("incident_id"):
        state = update_adaptation_state(
            production.registry_path,
            identity,
            {"incident_id": uuid.uuid4().hex},
            event="ADAPTATION_INCIDENT_INITIALIZED",
        )

    if candidate is not None and int(state.get("attempt_count") or 0) == 0:
        legacy_round = int(
            (candidate[2].get("retraining") or {}).get("adaptation_round", 0)
        )
        if legacy_round > 0:
            state = update_adaptation_state(
                production.registry_path,
                identity,
                {
                    "status": "CANDIDATE_EVALUATION",
                    "attempt_count": legacy_round,
                    "pending_candidate_backend": candidate[0],
                    "pending_candidate_version": str(
                        candidate[2]["version_id"]
                    ),
                },
                event="LEGACY_CANDIDATE_STATE_RECOVERED",
            )

    resumed, state = resume_finalized_review(
        production,
        product=product,
        component=component,
        backend=active_backend,
        version=active_version,
        state=state,
        candidate=candidate,
        review_date=getattr(args, "review_date", None),
        confirmed_labels=getattr(args, "confirmed_labels", None),
    )
    deployment = str(
        active_version.get("deployment_status") or "SHADOW"
    ).upper()
    if not resumed and (
        deployment == "MONITORING"
        or str(state.get("status") or "").upper() == "FROZEN"
    ):
        plan = {
            "schema_version": 2,
            "product": product,
            "component": component,
            "action": "FROZEN",
            "reason": "finalized model requires --restart for a new drift/manual incident",
            "active_backend": active_backend,
            "active_version": str(active_version["version_id"]),
            "adaptation": state,
            "dry_run": False,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return {"kind": "done", "plan": plan}

    file_action = str(production.ingestion.get("file_action", "copy")).lower()
    maximum_rounds = int(settings["max_adaptation_rounds"])

    if candidate is not None:
        candidate_backend, _candidate_path, candidate_version = candidate
        active_rows = calibration_rows_from_active(
            production,
            product=product,
            component=component,
            active_backend=active_backend,
            active_version=active_version,
            candidate_version=candidate_version,
        )
        carry_manifest, carried_count = carry_calibration_rows(
            production,
            product=product,
            component=component,
            target_version=candidate_version,
            split_rows=active_rows,
            file_action=file_action,
            dry_run=False,
        )
        plan = {
            "schema_version": 2,
            "product": product,
            "component": component,
            "action": "EVALUATE_CANDIDATE_OFFLINE",
            "active_backend": active_backend,
            "active_version": str(active_version["version_id"]),
            "candidate_backend": candidate_backend,
            "candidate_version": str(candidate_version["version_id"]),
            "offline_labels": carried_count,
            "carry_manifest": str(carry_manifest),
            "adaptation": state,
            "dry_run": False,
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return {
            "kind": "candidate_calibrate",
            "origin": "existing",
            "product": product,
            "component": component,
            "backend": candidate_backend,
            "active_backend": active_backend,
            "candidate_version": candidate_version,
            "attempt_count": max(1, int(state.get("attempt_count") or 0)),
            "maximum_rounds": maximum_rounds,
            "plan": plan,
        }

    adaptation_round = int(state.get("attempt_count") or 0)
    observation_status = str(state.get("status") or "IDLE").upper()
    excluded_hashes = (
        set(state.get("observation_baseline_hashes") or [])
        if observation_status == "SECOND_ROUND_OBSERVING"
        or fastv9_enabled(production)
        else set()
    )
    stats = tracked_review_stats(
        production,
        product=product,
        component=component,
        backend=active_backend,
        version=active_version,
        exclude_hashes=excluded_hashes,
        **gate_date_args(production, args),
    )
    action, reason = adaptation_policy.decide_action(
        adaptation_round=adaptation_round,
        stats=stats,
        minimum_second_round_ok=int(settings["second_round_min_confirmed_ok"]),
        second_round_overkill_threshold=float(
            settings["second_round_overkill_threshold"]
        ),
        maximum_rounds=maximum_rounds,
        small_sample_trigger=settings.get("small_sample_trigger"),
    )
    action, reason = continuous_action(
        production,
        action=action,
        reason=reason,
        product=product,
        component=component,
        version=active_version,
    )
    if observation_status in {"COMPLETED", "FROZEN"}:
        action, reason = "CALIBRATE", "adaptation attempts are resolved"
    elif adaptation_policy.round_limit_reached(
        adaptation_round, maximum_rounds
    ):
        action, reason = (
            "CALIBRATE",
            "maximum automatic adaptation attempts reached",
        )
        state = update_adaptation_state(
            production.registry_path,
            identity,
            {"status": "COMPLETED"},
            event="ADAPTATION_COMPLETED_MAX_ATTEMPTS",
        )
    elif (
        adaptation_round > 0
        and action == "CALIBRATE"
        and observation_status == "SECOND_ROUND_OBSERVING"
    ):
        state = update_adaptation_state(
            production.registry_path,
            identity,
            {"status": "COMPLETED"},
            event="SECOND_ROUND_OBSERVATION_PASSED",
            metadata={"review_stats": stats},
        )
        reason = (
            "second-round observation passed; continue Threshold finalization"
        )

    target_backend = active_backend
    run_id = safe_part(
        datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        + "_"
        + product
        + "_"
        + component
    )
    plan: dict[str, Any] = {
        "schema_version": 2,
        "product": product,
        "component": component,
        "source_role": "active",
        "source_backend": active_backend,
        "source_version": str(active_version["version_id"]),
        "source_review_cycle": str(
            active_version.get("review_cycle") or "initial"
        ),
        "adaptation_round": adaptation_round,
        "adaptation_status": observation_status,
        "resumed_from_status": state.get("_resumed_from"),
        "target_backend": target_backend,
        "review_stats": stats,
        "action": action,
        "reason": reason,
        "dry_run": False,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)

    if action == "HOLD_THRESHOLD":
        return {"kind": "done", "plan": plan}
    if action == "WAITING_SECOND_REVIEW":
        if str(active_version.get("threshold_status") or "").upper() == "READY":
            plan["threshold_readiness"] = refresh_active_readiness(
                production, product, component
            )
        plan["active_calibrated_while_second_review_waits"] = True
        return {
            "kind": "active_calibrate",
            "product": product,
            "component": component,
            "backend": active_backend,
            "refresh_after": False,
            "plan": plan,
        }
    if action.startswith("WAITING_"):
        return {"kind": "done", "plan": plan}
    if action == "CALIBRATE":
        return {
            "kind": "active_calibrate",
            "product": product,
            "component": component,
            "backend": active_backend,
            "refresh_after": str(state.get("status") or "").upper()
            == "COMPLETED",
            "plan": plan,
        }

    split_summary, split_rows = prepare_retrain_split(
        production,
        product=product,
        requested_component=component,
        source_model_role="active",
        train_ratio=float(settings["hard_ok_train_ratio"]),
        seed=int(settings["split_seed"]),
        run_id=run_id,
        file_action=file_action,
        dry_run=False,
    )
    print(
        json.dumps(
            {"retrain_split": split_summary}, ensure_ascii=False, indent=2
        )
    )
    if int(split_summary["train_hard_ok"]) == 0:
        print(
            "No new Hard OK is eligible for training; continuing calibration."
        )
        return {
            "kind": "active_calibrate",
            "product": product,
            "component": component,
            "backend": active_backend,
            "refresh_after": False,
            "plan": plan,
        }
    return {
        "kind": "train_candidate",
        "product": product,
        "component": component,
        "backend": target_backend,
        "active_backend": active_backend,
        "active_version": active_version,
        "adaptation_round": adaptation_round,
        "maximum_rounds": maximum_rounds,
        "reason": reason,
        "run_id": run_id,
        "file_action": file_action,
        "split_summary": split_summary,
        "split_rows": split_rows,
        "plan": plan,
    }


def train_candidate_batch(
    *,
    args: argparse.Namespace,
    production: Any,
    release_root: Path,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Train compatible Candidate components with one resident DINO executor."""

    if not items:
        return []
    settings = production.retraining
    compatible: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    for item in items:
        configured = canonical_backend(
            production.backend_for(item["component"])
        )
        (compatible if item["backend"] == configured else fallback).append(item)

    if compatible:
        for start in range(0, len(compatible), args.component_batch_size):
            batch = compatible[start : start + args.component_batch_size]
            command = [
                sys.executable,
                str(release_root / "auto_train_multimodel_fast.py"),
                "--config",
                str(args.config.resolve()),
                "--registration-role",
                "candidate",
                "--seed",
                str(settings["split_seed"]),
            ]
            for item in batch:
                command.extend(["--component", item["component"]])
            run_checked(command, dry_run=False)

    for item in fallback:
        command = [
            sys.executable,
            str(release_root / "auto_train_multimodel_fast.py"),
            "--config",
            str(args.config.resolve()),
            "--component",
            item["component"],
            "--backend",
            item["backend"],
            "--registration-role",
            "candidate",
            "--seed",
            str(settings["split_seed"]),
        ]
        run_checked(command, dry_run=False)

    candidate_items: list[dict[str, Any]] = []
    for item in items:
        identity = identity_dict(item["product"], item["component"])
        candidate_backend, _candidate_path, candidate_version = (
            resolve_component_version(
                production.registry_path,
                identity,
                role="candidate",
                preferred_backend=item["backend"],
            )
        )
        if str(candidate_version["version_id"]) == str(
            item["active_version"]["version_id"]
        ):
            raise RuntimeError(
                "training did not register a new candidate version"
            )
        carry_manifest, carried_count = carry_calibration_rows(
            production,
            product=item["product"],
            component=item["component"],
            target_version=candidate_version,
            split_rows=item["split_rows"],
            file_action=item["file_action"],
            dry_run=False,
        )
        new_round = int(item["adaptation_round"]) + 1
        record_retraining_metadata(
            production.registry_path,
            identity,
            candidate_backend,
            str(candidate_version["version_id"]),
            {
                "adaptation_round": new_round,
                "source_role": "active",
                "source_backend": item["active_backend"],
                "source_version": str(item["active_version"]["version_id"]),
                "source_review_cycle": str(
                    item["active_version"].get("review_cycle") or "initial"
                ),
                "split_manifest": str(item["split_summary"]["manifest_path"]),
                "carried_calibration_manifest": str(carry_manifest),
                "train_hard_ok": int(item["split_summary"]["train_hard_ok"]),
                "calibration_hard_ok": int(
                    item["split_summary"]["calibration_hard_ok"]
                ),
                "carried_calibration_images": carried_count,
                "trigger_reason": item["reason"],
            },
        )
        update_adaptation_state(
            production.registry_path,
            identity,
            {
                "status": "CANDIDATE_EVALUATION",
                "attempt_count": new_round,
                "pending_candidate_backend": candidate_backend,
                "pending_candidate_version": str(
                    candidate_version["version_id"]
                ),
                "last_attempt_result": None,
            },
            event="ADAPTATION_ATTEMPT_TRAINED",
            metadata={
                "trigger_reason": item["reason"],
                "source_backend": item["active_backend"],
                "source_version": str(item["active_version"]["version_id"]),
            },
        )
        item.update(
            {
                "kind": "candidate_calibrate",
                "origin": "trained",
                "backend": candidate_backend,
                "candidate_version": candidate_version,
                "attempt_count": new_round,
            }
        )
        candidate_items.append(item)
    return candidate_items


def advance_components_batch(
    args: argparse.Namespace,
    production: Any,
    release_root: Path,
    targets: list[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Execute multi-component workflow in DINO-resident phases."""

    prepared: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    emit_progress("更新評估", completed=0, total=len(targets))
    for index, (product, component) in enumerate(targets, start=1):
        print(
            f"[{index}/{len(targets)}] batch plan: {product}/{component}",
            flush=True,
        )
        try:
            item = prepare_batch_component(
                args, production, product=product, component=component
            )
            prepared.append(item)
            emit_progress("更新評估", completed=index, total=len(targets))
            if item["kind"] == "done":
                results.append(item["plan"])
        except Exception as error:
            failure = {
                "product": product,
                "component": component,
                "error": f"{type(error).__name__}: {error}",
            }
            failures.append(failure)
            print(
                json.dumps({"workflow_error": failure}, ensure_ascii=False),
                flush=True,
            )
            if args.stop_on_error:
                raise

    train_items = [
        item for item in prepared if item["kind"] == "train_candidate"
    ]
    candidate_items = [
        item for item in prepared if item["kind"] == "candidate_calibrate"
    ]
    active_items = [
        item for item in prepared if item["kind"] == "active_calibrate"
    ]
    emit_progress(
        "更新計畫",
        detail=f"需重訓{len(train_items)}個元件、候選校準{len(candidate_items)}個、目前模型校準{len(active_items)}個；其餘依原規則維持或等待",
    )

    try:
        candidate_items.extend(
            train_candidate_batch(
                args=args,
                production=production,
                release_root=release_root,
                items=train_items,
            )
        )
    except Exception as error:
        if args.stop_on_error:
            raise
        for item in train_items:
            failures.append(
                {
                    "product": item["product"],
                    "component": item["component"],
                    "error": f"batch training failed: {type(error).__name__}: {error}",
                }
            )

    if candidate_items:
        batch_calibrate(
            args=args,
            production=production,
            release_root=release_root,
            items=candidate_items,
            role="candidate",
            run_prefix="candidate_batch",
        )
        for item in candidate_items:
            try:
                refreshed = try_candidate(
                    production, item["product"], item["component"]
                )
                if refreshed is None:
                    raise RuntimeError(
                        "candidate disappeared after batch calibration"
                    )
                outcome = resolve_candidate_outcome(
                    production,
                    product=item["product"],
                    component=item["component"],
                    candidate_backend=refreshed[0],
                    candidate_version=refreshed[2],
                    attempt_count=int(item["attempt_count"]),
                    maximum_rounds=int(item["maximum_rounds"]),
                )
                item["plan"]["candidate_outcome"] = outcome
                if (
                    item["origin"] == "existing"
                    and outcome["status"]
                    in {"CANDIDATE_WAITING", "FAIL_REJECTED"}
                ) or (
                    item["origin"] == "trained"
                    and (
                        outcome["status"] == "FAIL_REJECTED"
                        or (
                            fastv9_enabled(production)
                            and outcome["status"] == "CANDIDATE_WAITING"
                        )
                    )
                ):
                    item["active_calibrated_after_candidate"] = True
                    item["plan"]["active_calibrated_after_candidate"] = True
                    if (
                        item["origin"] == "existing"
                        and outcome["status"] == "CANDIDATE_WAITING"
                    ):
                        item["plan"][
                            "active_calibrated_while_candidate_waits"
                        ] = True
                    active_items.append(
                        {
                            "kind": "active_calibrate",
                            "product": item["product"],
                            "component": item["component"],
                            "backend": item["active_backend"],
                            "refresh_after": False,
                            "plan": item["plan"],
                        }
                    )
                results.append(item["plan"])
                print(
                    json.dumps(
                        {"candidate_outcome": outcome},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            except Exception as error:
                failure = {
                    "product": item["product"],
                    "component": item["component"],
                    "error": f"{type(error).__name__}: {error}",
                }
                failures.append(failure)
                if args.stop_on_error:
                    raise

    if active_items:
        batch_calibrate(
            args=args,
            production=production,
            release_root=release_root,
            items=active_items,
            role="active",
            run_prefix="active_batch",
        )
        for item in active_items:
            if item.get("refresh_after"):
                item["plan"]["threshold_readiness"] = refresh_active_readiness(
                    production, item["product"], item["component"]
                )
            if item["plan"] not in results:
                results.append(item["plan"])
    return results, failures


def main() -> None:
    args = parse_args()
    if args.component_batch_size < 1:
        raise ValueError("--component-batch-size must be positive")
    production = load_production_config(args.config)
    settings = production.retraining
    if not bool(settings["enabled"]):
        raise RuntimeError(
            "automatic retraining is disabled by retraining.enabled"
        )
    targets = requested_targets(
        production,
        product=args.product,
        component=args.component,
    )
    if not targets:
        scope = args.product or "all registered products"
        print(f"No reviewed model units found for {scope}.", flush=True)
        return
    if len(targets) > 1 and (args.backend or args.restart):
        raise ValueError(
            "--backend and --restart require one --product/--component target"
        )

    release_root = Path(__file__).resolve().parent
    batch_mode = len(targets) > 1 or not args.component
    use_batched_executor = (
        batch_mode and not args.legacy_sequential and not args.dry_run
    )
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    if use_batched_executor:
        print(
            f"Batched workflow v2: selected={len(targets)} "
            "(shared DINO calibration and batched candidate training)",
            flush=True,
        )
        results, failures = advance_components_batch(
            args,
            production,
            release_root,
            targets=targets,
        )
    else:
        executor_reason = (
            "dry-run safety"
            if args.dry_run and batch_mode and not args.legacy_sequential
            else "legacy sequential executor"
        )
        if batch_mode:
            print(f"Workflow v2 using {executor_reason}.", flush=True)
        for index, (product, component) in enumerate(targets, start=1):
            if batch_mode:
                print(
                    f"[{index}/{len(targets)}] workflow: {product}/{component}",
                    flush=True,
                )
            try:
                results.append(
                    advance_component(
                        args,
                        production,
                        release_root,
                        product=product,
                        component=component,
                    )
                )
            except Exception as error:
                if not batch_mode or args.stop_on_error:
                    raise
                failure = {
                    "product": product,
                    "component": component,
                    "error": f"{type(error).__name__}: {error}",
                }
                failures.append(failure)
                print(
                    json.dumps({"workflow_error": failure}, ensure_ascii=False),
                    flush=True,
                )

    if batch_mode:
        actions: dict[str, int] = {}
        for result in results:
            action = str(result.get("action") or "UNKNOWN")
            actions[action] = actions.get(action, 0) + 1
        summary = {
            "status": "BATCH_COMPLETE"
            if not failures
            else "BATCH_COMPLETE_WITH_ERRORS",
            "selected": len(targets),
            "completed": len(results),
            "failed": len(failures),
            "actions": actions,
            "failures": failures,
            "dry_run": bool(args.dry_run),
            "executor": "batched_v2"
            if use_batched_executor
            else "legacy_sequential",
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if failures:
            raise SystemExit(1)

    # Standalone v8 ends after the unchanged AutoTraining workflow.


if __name__ == "__main__":
    main()
