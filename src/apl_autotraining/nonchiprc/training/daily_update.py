"""Import available confirmed queue reviews and invoke the unchanged adaptation gates.

Independent of today's production input and of OPEN/WATCH monitor events. One
writer per model registry; a failed run keeps its lock for explicit inspection.
The confirmed CSV is a trusted RS/HUMAN adapter output, not an OCR prediction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from time import perf_counter

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.inference.production_config import (
    load_production_config,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def import_confirmed_reviews(
    production, labels_path, review_date, *, dry_run=False
):
    """Keep original sampling provenance; import only time-available exact matches."""
    date.fromisoformat(review_date)
    labels = {}
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    excluded = excluded_keys(production)
    for row in read_csv(labels_path):
        key = tuple(
            row[k].strip()
            for k in ("product", "component", "production_date", "sha256")
        )
        if (key[0], key[1], key[3]) in excluded:
            continue
        date.fromisoformat(key[2])
        date.fromisoformat(row["review_date"])
        label = row["ground_truth"].strip().upper()
        if (
            label not in {"OK", "NG"}
            or row.get("label_source") not in {"RS", "HUMAN"}
            or not row.get("reference_id")
        ):
            raise ValueError(
                "confirmed labels require OK/NG, RS/HUMAN and reference_id"
            )
        if row["review_date"] < key[2]:
            raise ValueError("review cannot precede production date")
        if key in labels and any(
            labels[key][k] != row[k] for k in ("ground_truth", "review_date")
        ):
            raise ValueError("conflicting confirmed labels")
        labels[key] = row
    released, pending, unmatched = [], 0, 0
    queue_root = production.review_queue_root.resolve()
    review_root = production.review_root.resolve()
    for manifest in sorted((queue_root / "_manifests").glob("*.csv")):
        for row in read_csv(manifest):
            key = tuple(
                row[k]
                for k in (
                    "product",
                    "component",
                    "production_date",
                    "image_sha256",
                )
            )
            truth = labels.get(key)
            if truth is None:
                unmatched += 1
                continue
            if truth["review_date"] > review_date:
                pending += 1
                continue
            source = Path(row["queue_path"]).resolve()
            label = truth["ground_truth"].strip().upper()
            target = (
                Path(
                    row["review_ok_dir"]
                    if label == "OK"
                    else row["review_ng_dir"]
                )
                / source.name
            ).resolve()
            opposite = (
                Path(
                    row["review_ng_dir"]
                    if label == "OK"
                    else row["review_ok_dir"]
                )
                / source.name
            ).resolve()
            if (
                not source.is_relative_to(queue_root)
                or not target.is_relative_to(review_root)
                or not opposite.is_relative_to(review_root)
            ):
                raise ValueError("review path escapes the configured runtime")
            if opposite.exists():
                raise ValueError("conflicting previously imported review")
            if target.exists() and sha(target) != key[-1]:
                raise ValueError("review destination hash mismatch")
            if not source.is_file():
                # A prior import or candidate carry has already consumed this queue file.
                continue
            if sha(source) != key[-1]:
                raise ValueError("queue source hash mismatch")
            released.append(
                dict(
                    product=key[0],
                    component=key[1],
                    production_date=key[2],
                    image_sha256=key[3],
                    label=label,
                    reference_id=truth["reference_id"],
                    label_source=truth["label_source"],
                    destination=str(target),
                )
            )
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    source.unlink()  # Exact duplicate verified above; never overwrite another label.
                else:
                    os.replace(source, target)
    return dict(
        released=released, pending=pending, unmatched=unmatched, dry_run=dry_run
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--confirmed-labels", type=Path, required=True)
    parser.add_argument("--review-date", required=True)
    parser.add_argument("--product")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    production = load_production_config(args.config)
    from apl_autotraining.nonchiprc.review.fixed_holdout import (
        training_images_allowed,
    )

    training_images_allowed(production)
    root = production.model_root
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".daily_update.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), review_date=args.review_date), stream)
    report = (
        root.parent
        / "daily_updates"
        / (args.review_date + ("_dry_run" if args.dry_run else "") + ".json")
    )
    started = perf_counter()
    try:
        result = import_confirmed_reviews(
            production,
            args.confirmed_labels,
            args.review_date,
            dry_run=args.dry_run,
        )
        from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
            enabled,
            finalize_known_ng,
            remember_expected_ng,
        )

        if enabled(production) and not args.dry_run:
            remember_expected_ng(
                production,
                args.confirmed_labels,
                args.review_date,
                args.product,
            )
        import_seconds = perf_counter() - started
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        command = [
            sys.executable,
            "-B",
            "-m",
            "apl_autotraining.nonchiprc.training.retrain_workflow_v2",
            "--config",
            str(args.config.resolve()),
            "--stop-on-error",
            "--review-date",
            args.review_date,
            "--confirmed-labels",
            str(args.confirmed_labels.resolve()),
        ]
        if args.product:
            command += ["--product", args.product]
        if args.dry_run:
            command += ["--dry-run"]
        workflow_started = perf_counter()
        try:
            if enabled(production) and not args.dry_run:
                from apl_autotraining.nonchiprc.inference.sample_waiting import (
                    capture_baseline,
                )

                capture_baseline(production, args.review_date)
            subprocess.run(
                command, cwd=layout.engine_root() / "autotraining", check=True
            )
            result["workflow_completed"] = True
            if enabled(production) and not args.dry_run:
                from apl_autotraining.nonchiprc.inference.runtime_progress import (
                    emit_progress,
                )

                emit_progress(
                    "驗證已知NG",
                    detail="以最終現役版本補齊延後回饋、重新評分與校準",
                )
                validation = finalize_known_ng(
                    production,
                    args.config,
                    args.confirmed_labels,
                    args.review_date,
                    args.product,
                )
                result["known_ng_validation"] = dict(
                    status=validation["status"],
                    known_ng_count=validation["known_ng_count"],
                    caught_ng=validation["caught_ng"],
                    missed_ng=validation["missed_ng"],
                    waiting_components=validation.get("waiting_components", []),
                    report=str(
                        production.calibration_root / "known_ng_validation.json"
                    ),
                )
        finally:
            result["timing"] = dict(
                confirmed_review_import_seconds=import_seconds,
                workflow_seconds=perf_counter() - workflow_started,
                elapsed_seconds=perf_counter() - started,
                scope="confirmed review import plus workflow; excludes production inference",
            )
            report.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except BaseException:
        # Prevent a scheduled retry from overlapping a partially executed candidate update.
        raise
    else:
        lock.unlink()
    print(
        json.dumps(
            dict(
                report=str(report),
                released=len(result["released"]),
                dry_run=args.dry_run,
            )
        )
    )


if __name__ == "__main__":
    main()
