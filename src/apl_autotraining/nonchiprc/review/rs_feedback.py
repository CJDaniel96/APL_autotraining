"""Record-level RS catch-up, without rolling a published generation backwards.

Acquisition dates and original prediction provenance are immutable. gate_review_date
only chooses when newly arrived historical feedback may enter the existing gates.
Consumption is committed by the publisher, never by the receiver or a private job.
"""

import math
import time
from datetime import date, datetime
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    inside,
    now,
    read,
    sha,
)


def options(settings):
    value = settings.get('background_update', {}).get('rs_feedback', {})
    if not isinstance(value, dict):
        raise ValueError('background_update.rs_feedback must be an object')
    if type(value.get('enabled', False)) is not bool:
        raise ValueError('rs_feedback.enabled must be true or false')
    result = dict(
        enabled=False,
        poll_seconds=10,
        settle_seconds=30,
        failure_retry_seconds=300,
        max_failed_jobs=3,
    )
    result.update(value)
    for key in ('poll_seconds', 'settle_seconds', 'failure_retry_seconds'):
        number = float(result[key])
        if (
            not math.isfinite(number)
            or number < 0
            or (key != 'settle_seconds' and number == 0)
        ):
            raise ValueError('rs_feedback.' + key + ' is invalid')
        result[key] = number
    if (
        type(result['max_failed_jobs']) is not int
        or result['max_failed_jobs'] < 1
    ):
        raise ValueError('rs_feedback.max_failed_jobs must be positive')
    # The legacy single-process adapter may read the same deployment template.
    # Automatic catch-up belongs only to the resident multi-product service.
    result['enabled'] = result['enabled'] and bool(
        settings.get('multi_product')
    )
    return result


def item_id(row):
    prediction = row['prediction']
    # Neither a filename, a line number, nor a resend arrival time is an identity.
    return digest(
        dict(
            product=row['product'],
            component=row['component'],
            production_date=row['production_date'],
            sha256=row['sha256'],
            ground_truth=row['ground_truth'],
            rs_timestamp=row.get('rs_timestamp', ''),
            backend=prediction['backend'],
            model_version=prediction['model_version'],
            review_cycle=prediction['review_cycle'],
        )
    )


class FeedbackLedger:

    def __init__(self, context):
        self.context = context
        self.db = context.queue.connect()
        with self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS feedback_consumed(
                    product TEXT NOT NULL, item_id TEXT NOT NULL,
                    review_date TEXT NOT NULL, applied_date TEXT NOT NULL,
                    job_id TEXT NOT NULL, consumed_at TEXT NOT NULL,
                    PRIMARY KEY(product,item_id));
                CREATE TABLE IF NOT EXISTS feedback_publications(
                    job_id TEXT PRIMARY KEY, product TEXT NOT NULL, at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS feedback_deferred(
                    product TEXT NOT NULL, item_id TEXT NOT NULL, component TEXT NOT NULL,
                    review_date TEXT NOT NULL, applied_date TEXT NOT NULL,
                    job_id TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY(product,item_id));
            """)

    def consumed(self, product):
        return {
            key: dict(review_date=review, applied_date=applied, job_id=job)
            for key, review, applied, job in self.db.execute(
                'SELECT item_id,review_date,applied_date,job_id FROM feedback_consumed WHERE product=?',
                (product,),
            )
        }

    def deferred(self, product):
        return {
            key: dict(
                component=component,
                review_date=review,
                applied_date=applied,
                job_id=job,
            )
            for key, component, review, applied, job in self.db.execute(
                'SELECT item_id,component,review_date,applied_date,job_id FROM feedback_deferred WHERE product=?',
                (product,),
            )
        }

    def commit(self, job_id, product, items, *, waiting=()):
        with self.db:
            self.db.executemany(
                'INSERT OR IGNORE INTO feedback_consumed VALUES(?,?,?,?,?,?)',
                [
                    (
                        product,
                        item['item_id'],
                        item['review_date'],
                        item['applied_date'],
                        job_id,
                        now(),
                    )
                    for item in items
                ],
            )
            self.db.executemany(
                'DELETE FROM feedback_deferred WHERE product=? AND item_id=?',
                [(product, item['item_id']) for item in items],
            )
            self.db.executemany(
                'INSERT OR IGNORE INTO feedback_deferred VALUES(?,?,?,?,?,?,?)',
                [
                    (
                        product,
                        item['item_id'],
                        item['component'],
                        item['review_date'],
                        item['applied_date'],
                        job_id,
                        now(),
                    )
                    for item in waiting
                ],
            )
            self.db.execute(
                'INSERT OR IGNORE INTO feedback_publications VALUES(?,?,?)',
                (job_id, product, now()),
            )


def build_plan(
    product, labels, pending, consumed, *, cutoff=None, deferred=None
):
    """Keep existing history; route only unconsumed evidence to ordered new steps."""
    labels = [dict(row) for row in labels if row['product'] == product]
    for row in labels:
        date.fromisoformat(row['review_date'])
        if row['review_date'] > now()[:10]:
            raise ValueError('RS feedback date is in the future')
    unique = {item_id(row): row for row in labels}
    acknowledged = dict(deferred or {}, **consumed)
    fresh = {key: row for key, row in unique.items() if key not in acknowledged}
    if not fresh:
        return None
    watermark = max(
        (row['applied_date'] for row in acknowledged.values()), default=''
    )
    forward = sorted(
        {
            row['review_date']
            for row in fresh.values()
            if row['review_date'] > watermark
        }
    )
    # Late older feedback joins the first forward step, or supplements the latest
    # published day if there is no forward day. Never restore an earlier model.
    anchor = forward[0] if forward else watermark
    items, history = [], []
    for key, row in sorted(unique.items()):
        if key in acknowledged:
            applied = acknowledged[key]['applied_date']
        else:
            applied = (
                row['review_date'] if row['review_date'] > watermark else anchor
            )
            items.append(
                dict(
                    item_id=key,
                    review_date=row['review_date'],
                    applied_date=applied,
                )
            )
        row['gate_review_date'] = applied
        history.append(row)
    dates = sorted({item['applied_date'] for item in items})
    return dict(
        product=product,
        cutoff=cutoff or now(),
        labels=history,
        pending=list(pending),
        dates=dates,
        items=items,
        watermark=watermark or None,
        late_rows=sum(
            item['review_date'] < item['applied_date'] for item in items
        ),
        fingerprint=digest(dict(product=product, items=items)),
    )


def commit_publication(context, job, *, publishing=False):
    """Idempotent across an exit after config switch but before PUBLISHED receipt."""
    if job.get('kind') in {'bootstrap', 'activation'}:
        return
    if job.get('status') not in {'PUBLISHED', 'CANDIDATE_READY'}:
        if not publishing or read(context.config) != job.get('publish_config'):
            raise ValueError('Cannot consume RS before generation publication')
    frozen_path = job.get('frozen_rows_path')
    if not frozen_path:  # Old test/legacy jobs with no recoverable RS evidence.
        return
    frozen_path = inside(context.root, frozen_path)
    if sha(frozen_path) != job['frozen_rows_sha256']:
        raise ValueError('Published RS evidence checksum changed')
    frozen = read(frozen_path)
    if 'feedback_plan' in frozen:
        items = frozen['feedback_plan']['items']
    else:
        selected = job.get('result', {}).get('review_date') or job.get(
            'review_date'
        )
        if not selected:
            return
        items = [
            dict(
                item_id=item_id(row),
                review_date=row['review_date'],
                applied_date=row['review_date'],
            )
            for row in frozen['labels']
            if row['review_date'] <= selected
        ]
    ledger = FeedbackLedger(context)
    waiting_components = {
        r['component']
        for r in job.get('validation', {})
        .get('known_ng', {})
        .get('waiting_components', [])
    }
    component_by_id = {item_id(r): r['component'] for r in frozen['labels']}
    prepared = {
        r['item_id']: dict(r, component=component_by_id[r['item_id']])
        for r in items
    }
    # Previously deferred evidence remains available in labels/history. Resolve
    # it only when that component no longer has a validated sample shortage.
    for key, row in ledger.deferred(job['product']).items():
        if key in component_by_id and key not in prepared:
            prepared[key] = dict(item_id=key, **row)
            if row['component'] not in waiting_components:
                prepared[key]['applied_date'] = max(
                    job.get('feedback_dates') or [job['review_date']]
                )
    waiting = [
        r for r in prepared.values() if r['component'] in waiting_components
    ]
    completed = [
        r for r in prepared.values() if r['component'] not in waiting_components
    ]
    ledger.commit(job['id'], job['product'], completed, waiting=waiting)
    consumed = ledger.consumed(job['product'])
    atomic(
        context.state / 'rs_feedback' / (job['product'] + '.json'),
        dict(
            status='RS_FEEDBACK_WAITING_SAMPLES'
            if waiting
            else 'RS_FEEDBACK_COMPLETED',
            product=job['product'],
            job=job['id'],
            at=now(),
            dates=job.get('feedback_dates')
            or [
                job.get('result', {}).get('review_date')
                or job.get('review_date')
            ],
            rows=len(completed),
            waiting_feedback=len(waiting),
            waiting_components=sorted(waiting_components),
            watermark=max(
                (
                    row['applied_date']
                    for row in list(consumed.values())
                    + list(ledger.deferred(job['product']).values())
                ),
                default=None,
            ),
        ),
    )


def run_chain(stage, job, frozen):
    from apl_autotraining.nonchiprc.inference.runtime_progress import (
        emit_progress,
    )
    from apl_autotraining.nonchiprc.inference.worker import update_once

    plan = frozen['feedback_plan']
    results = []
    for index, day in enumerate(plan['dates'], 1):
        emit_progress(
            'RS逐日更新',
            scope=day,
            completed=index - 1,
            total=len(plan['dates']),
            unit='天',
            detail=f'處理{day}；沿用上一個步驟的模型，保留原始分數版本',
        )
        result = update_once(
            stage,
            review_date=day,
            frozen_rows=(frozen['labels'], frozen['pending']),
        )
        if result['status'] not in {'COMPLETED', 'NO_NEW_LABELS'}:
            raise ValueError(
                'RS daily step did not complete: ' + result['status']
            )
        results.append(dict(review_date=day, result=result))
        # These are private progress receipts, not consumption/publication receipts.
        atomic(
            Path(job['directory']) / 'feedback_steps.json',
            dict(
                status='PRIVATE_PROGRESS',
                completed=results,
                dates=plan['dates'],
                at=now(),
            ),
        )
    return dict(
        results[-1]['result'],
        status='COMPLETED',
        review_date=plan['dates'][-1],
        feedback_dates=plan['dates'],
        feedback_rows=len(plan['items']),
        late_feedback_rows=plan['late_rows'],
        steps=results,
    )


class FeedbackScheduler:

    def __init__(self, context):
        self.context = context
        self.next_poll = 0
        self.observed = {}
        self.inputs = {}
        self.registries = {}

    def schedule(self, manager, *, clock=None):
        clock = time.time() if clock is None else clock
        settings = options(self.context.settings)
        if not settings['enabled'] or not self.context.settings.get(
            'background_update', {}
        ).get('enabled', True):
            return []
        # Drain a bounded slice each updater cycle, even while a private update
        # is running. Admission still obeys the existing ten-second RS poll.
        from apl_autotraining.nonchiprc.review.feedback_index import for_context

        evidence = for_context(self.context)
        indexed = evidence.sync(limit=256, budget=0.1)
        if not indexed or clock < self.next_poll:
            return []
        self.next_poll = clock + settings['poll_seconds']
        from apl_autotraining.nonchiprc.training.update_job_index import (
            for_manager,
        )

        jobs_index = for_manager(self.context, manager)
        ledger = FeedbackLedger(self.context)
        for path, job in jobs_index.jobs(pending_feedback=True):
            commit_publication(self.context.for_product(job['product']), job)
            jobs_index.feedback_checked(path)
        if manager.processes or jobs_index.jobs(active_only=True):
            return []
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            already_scheduled,
            daily_day,
            mark_daily,
        )
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            options as candidate_options,
        )

        mode = candidate_options(self.context.settings)['mode']
        if mode == 'disabled':
            return []
        day = daily_day(self.context, clock) if mode == 'daily' else None
        if mode == 'daily' and day is None:
            return []
        products = (
            set(self.context.settings.get('products', {}))
            | set(evidence.products())
            | {self.context.product}
        )
        outcomes = []
        for product in sorted(products):
            try:
                context = self.context.for_product(product)
                if day and already_scheduled(context, day, jobs_index):
                    continue
                registry = context.production().registry_path
                try:
                    info = registry.stat()
                    stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
                except FileNotFoundError:
                    stamp = None
                signature = (str(registry), stamp)
                cached = self.registries.get(product)
                if cached is None or cached[0] != signature:
                    cached = (signature, bool(read(registry, {}).get('models')))
                    self.registries[product] = cached
                if not cached[1]:
                    continue
                if read(context.state / 'receiver.json', {}).get('rs_issues'):
                    raise ValueError(
                        'RS parser has unresolved malformed records; updates remain pending'
                    )
                plan = evidence.preview(context)
                if plan is None:
                    self.observed.pop(product, None)
                    if day:
                        mark_daily(context, day, 'NO_NEW_FEEDBACK')
                    continue
                signature = plan['fingerprint']
                previous, since = self.observed.get(product, (None, clock))
                if previous != signature:
                    since = clock
                    self.observed[product] = (signature, since)
                report = dict(
                    status='RS_FEEDBACK_PENDING',
                    product=product,
                    dates=plan['dates'],
                    rows=len(plan['items']),
                    late_rows=plan['late_rows'],
                    at=now(),
                )
                # Avoid snapshotting half of an already queued historical day's inference.
                last_stamp = plan['dates'][-1].replace('-', '') + '235959'
                unfinished = (
                    context.queue.connect()
                    .execute(
                        'SELECT count(*) FROM batches WHERE product=? AND acquired<=? AND '
                        "status IN ('QUEUED','RUNNING','WAITING_MODELS')",
                        (product, last_stamp),
                    )
                    .fetchone()[0]
                )
                report['unfinished_inference'] = unfinished
                failures = [
                    job
                    for path, job in jobs_index.jobs(
                        fingerprint=signature,
                        status=[
                            'FAILED',
                            'INTERRUPTED',
                            'EXPIRED',
                            'PUBLICATION_REJECTED',
                        ],
                    )
                ]
                if len(failures) >= settings['max_failed_jobs']:
                    report.update(
                        status='RS_FEEDBACK_BLOCKED',
                        error='Repeated update failures; feedback remains pending',
                    )
                elif (
                    failures
                    and clock
                    < max(
                        datetime.fromisoformat(job['finished_at']).timestamp()
                        if job.get('finished_at')
                        else job.get('queued_unix', 0)
                        for job in failures
                    )
                    + settings['failure_retry_seconds']
                ):
                    report['waiting'] = 'FAILURE_BACKOFF'
                elif (
                    unfinished and mode != 'daily'
                ) or clock - since < settings['settle_seconds']:
                    report['waiting'] = 'INFERENCE_OR_RS_SETTLING'
                else:
                    # No inherited 23/60-minute kill deadline for automatic catch-up.
                    labels, pending = evidence.snapshot(context)
                    frozen = build_plan(
                        product,
                        labels,
                        pending,
                        ledger.consumed(product),
                        cutoff=evidence.cutoff,
                        deferred=ledger.deferred(product),
                    )
                    if not frozen or frozen['fingerprint'] != signature:
                        raise ValueError(
                            'Indexed RS preview differs from the frozen history; update not started'
                        )
                    result = manager.start(
                        product,
                        review_date=frozen['dates'][-1],
                        window=(
                            'daily:' + day
                            if day
                            else 'rs-feedback:' + signature
                        ),
                        feedback_plan=frozen,
                    )
                    report.update(result)
                    if result['status'] == 'STARTED':
                        if day:
                            mark_daily(context, day, 'STARTED')
                        report['status'] = 'RS_FEEDBACK_STARTED'
                atomic(
                    context.state / 'rs_feedback' / (product + '.json'), report
                )
                outcomes.append(report)
                if report['status'] == 'RS_FEEDBACK_STARTED':
                    return outcomes
            except Exception as exc:
                from apl_autotraining.storage.database_retry import retryable

                if retryable(exc):
                    raise
                outcomes.append(
                    dict(
                        status='RS_FEEDBACK_REJECTED',
                        product=product,
                        error=str(exc),
                    )
                )
        return outcomes
