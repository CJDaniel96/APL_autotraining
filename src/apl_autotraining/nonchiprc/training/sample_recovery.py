"""Resume only completed, insufficient-sample failures; never rerun their training."""

import csv
import json
import re
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    Context,
    atomic,
    inside,
    now,
    read,
    sha,
)
from apl_autotraining.storage.storage_io import text


def stage_context(context, job):
    folder = inside(context.root, job['directory'])
    stage = Context.__new__(Context)
    # Older jobs used runtime; new jobs use r to leave room for nested queue paths.
    stage.root = context.root
    stage.runtime = folder / ('r' if (folder / 'r').is_dir() else 'runtime')
    stage.state = stage.runtime / 'state'
    stage.product = context.product
    stage.config = folder / 'production.json'
    stage.settings = dict(context.settings, multi_product=False)
    production = stage.production()
    for path in [
        production.model_root,
        production.review_root,
        production.calibration_root,
    ]:
        Path(path).resolve().relative_to(stage.runtime.resolve())
    return stage


def completed_checkpoint(context, job):
    """Legacy evidence is accepted only after the full workflow's success receipt."""
    from apl_autotraining.nonchiprc.training.background_updates import (
        registry_checksum,
    )

    if len(job.get('feedback_dates', [])) != 1:
        return False
    if sha(context.config) != job.get(
        'base_config_sha256'
    ) or registry_checksum(context) != job.get('base_registry_sha256'):
        return False
    frozen = inside(context.root, job['frozen_rows_path'])
    if sha(frozen) != job.get('frozen_rows_sha256'):
        return False
    stage = stage_context(context, job)
    production = stage.production()
    report = read(production.calibration_root / 'known_ng_validation.json', {})
    issues = report.get('issues', [])
    if (
        not issues
        and report.get('status') == 'WAITING_SAMPLES'
        and job.get('validation_only_resume')
    ):
        from apl_autotraining.nonchiprc.inference.sample_waiting import (
            valid_waiting,
        )

        waits = valid_waiting(production)
        if waits:
            issues = [
                dict(
                    r,
                    backend=r['preserved']['backend'],
                    status='KNOWN_NG_MISSED',
                )
                for r in waits
            ]
    if not issues or any(r['status'] != 'KNOWN_NG_MISSED' for r in issues):
        return False
    from apl_autotraining.nonchiprc.inference.sample_waiting import (
        evidence,
        load_pool,
    )
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
    )

    registry = load_registry(production.registry_path)
    pool = load_pool(production)
    for issue in issues:
        unit = next(
            (
                u
                for u in registry['models'].values()
                if u['identity']['product'] == issue['product']
                and u['identity']['component'] == issue['component']
                and u['backend'] == issue['backend']
            ),
            None,
        )
        if unit is None:
            return False
        state = evidence(production, unit, pool)
        if not (state['complete'] and state['insufficient']):
            return False
    logs = sorted(
        (stage.runtime / 'logs').glob('update_*.log'),
        key=lambda p: p.stat().st_mtime,
    )
    if not logs:
        return False
    value = text(logs[-1], errors='replace')
    if '"phase": "驗證已知NG"' not in value:
        return False
    matches = list(re.finditer(r'\{\s*"status":\s*"BATCH_COMPLETE"', value))
    if not matches:
        return False
    checkpoint = json.JSONDecoder().raw_decode(value[matches[-1].start() :])[0]
    return (
        checkpoint.get('failed') == 0
        and checkpoint.get('selected') == checkpoint.get('completed')
        and checkpoint.get('selected', 0) > 0
    )


def resume_completed(context, job):
    from apl_autotraining.nonchiprc.inference.sample_waiting import (
        capture_baseline,
    )
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        finalize_known_ng,
    )
    from apl_autotraining.nonchiprc.training.background_updates import rewrite

    if not completed_checkpoint(context, job):
        raise ValueError(
            'Completed update checkpoint or sample shortage no longer matches'
        )
    stage = stage_context(context, job)
    production = stage.production()
    previous = context.production()
    old_registry = read(previous.registry_path)
    mappings = [
        (getattr(previous, key), getattr(production, key))
        for key in [
            'model_root',
            'train_root',
            'review_root',
            'calibration_root',
            'review_queue_root',
        ]
    ]
    capture_baseline(
        production, job['review_date'], registry=rewrite(old_registry, mappings)
    )
    old = read(stage.update_state_path, {})
    labels = stage.runtime / 'labels' / (old['fingerprint'] + '.csv')
    # Match the original trusted frozen CSV, including per-day release cutoffs.
    frozen = read(job['frozen_rows_path'])
    selected = {}
    for row in sorted(frozen['labels'], key=lambda r: r['available_at']):
        if (
            max(
                row['review_date'],
                row.get('gate_review_date') or row['review_date'],
            )
            > job['review_date']
        ):
            continue
        key = tuple(
            row[k]
            for k in ['product', 'component', 'production_date', 'sha256']
        )
        selected.setdefault(key, row)
        if row.get('gate_review_date') and row['gate_review_date'] > (
            selected[key].get('gate_review_date')
            or selected[key]['review_date']
        ):
            selected[key] = row
    with labels.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        actual = list(reader)
    expected = [
        {key: str(r.get(key, '')) for key in fields} for r in selected.values()
    ]
    if actual != expected:
        raise ValueError(
            'Completed update CSV differs from its frozen feedback'
        )
    validation = finalize_known_ng(
        production, stage.config, labels, job['review_date'], context.product
    )
    result = dict(
        status='COMPLETED',
        completed_at=now(),
        fingerprint=old['fingerprint'],
        labels=len(
            [
                r
                for r in frozen['labels']
                if max(
                    r['review_date'],
                    r.get('gate_review_date') or r['review_date'],
                )
                <= job['review_date']
            ]
        ),
        supplemented_ng=0,
        pending_rs=len(frozen['pending']),
        review_date=job['review_date'],
        review_date_source=stage.settings['review_date_source'],
        pending_future_labels=0,
        waiting_components=validation.get('waiting_components', []),
        resumed_validation_only=True,
        feedback_dates=job['feedback_dates'],
        feedback_rows=len(frozen['feedback_plan']['items']),
        late_feedback_rows=frozen['feedback_plan']['late_rows'],
    )
    lock = production.model_root / '.daily_update.lock'
    if lock.exists():
        if read(lock, {}).get('review_date') != job['review_date']:
            raise ValueError('Interrupted update lock belongs to another day')
        lock.unlink()
    atomic(stage.update_state_path, result)
    daily = stage.runtime / 'daily_updates' / (job['review_date'] + '.json')
    record = read(daily, {})
    record.update(
        resumed_validation_only=True,
        known_ng_validation={
            k: validation.get(k)
            for k in [
                'status',
                'known_ng_count',
                'caught_ng',
                'missed_ng',
                'waiting_components',
            ]
        },
    )
    atomic(daily, record)
    return stage, result


def offer_resume(manager):
    """On updater restart, inspect old failures once, oldest first, one writer."""
    if getattr(manager, '_sample_resume_checked', False):
        return []
    from apl_autotraining.nonchiprc.training.update_job_index import for_manager

    index = for_manager(manager.context, manager)
    if manager.processes or index.jobs(active_only=True):
        return []
    jobs = index.jobs(status=['FAILED'])
    manager._sample_resume_checked = True
    for path, job in sorted(
        jobs, key=lambda pair: pair[1].get('queued_unix', 0)
    ):
        if (
            job.get('status') != 'FAILED'
            or job.get('kind') != 'rs_feedback'
            or job.get('validation_resume_attempts')
        ):
            continue
        try:
            context = manager.context.for_product(job['product'])
            from apl_autotraining.nonchiprc.registry.candidate_control import (
                for_job,
            )

            context = for_job(context, job)
            if not completed_checkpoint(context, job):
                continue
            history = job.get('validation_resume_history', []) + [
                dict(status=job['status'], error=job.get('error'), at=now())
            ]
            job.update(
                status='PREPARING',
                recoverable=False,
                validation_only_resume=True,
                validation_resume_attempts=1,
                validation_resume_history=history,
                deadline=None,
            )
            job.pop('error', None)
            atomic(path, job)
            manager._launch(context, path, None)
            return [
                dict(
                    status='UPDATE_RECOVERY_VALIDATION_ONLY',
                    product=job['product'],
                    job=str(path),
                )
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # An ineligible legacy failure stays failed; ordinary recovery gates remain authoritative.
            if (
                job.get('validation_only_resume')
                and read(path, {}).get('status') == 'PREPARING'
            ):
                job.update(
                    status='INTERRUPTED',
                    recoverable=True,
                    error=f'Validation resume startup failed: {exc}',
                )
                atomic(path, job)
                return [
                    dict(
                        status='UPDATE_RECOVERY_VALIDATION_RETRY',
                        product=job['product'],
                        error=str(exc),
                    )
                ]
            continue
    return []
