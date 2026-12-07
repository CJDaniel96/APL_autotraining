"""Persist explicit update requests; the resident worker remains the GPU owner."""

import re
import time
import uuid
from datetime import date, datetime
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    atomic,
    component_name,
    file_access_busy,
    inside,
    now,
    read,
    singleton,
)

TERMINAL = {
    'COMPLETED',
    'SKIPPED',
    'FAILED',
    'EXPIRED',
    'INTERRUPTED',
    'PUBLICATION_REJECTED',
}


def defer_file_access(
    context, path, exc, clock, event, outcomes, *, product=None
):
    """Keep the last durable request; an IO collision is not a failed training job."""
    waits = getattr(context, '_request_io_retry', None)
    if waits is None:
        waits = context._request_io_retry = {}
    waits[str(path)] = clock + 2
    outcomes.append(
        dict(
            status=event + 'IO_RETRY',
            request_id=path.stem,
            product=product,
            error=str(exc),
            retry_seconds=2,
            receipt_preserved=True,
        )
    )


def enqueue(
    context,
    *,
    review_date,
    product=None,
    request_id=None,
    window_minutes=None,
    dry_run=False,
):
    arguments = dict(
        review_date=review_date,
        product=product,
        request_id=request_id,
        window_minutes=window_minutes,
        dry_run=dry_run,
    )
    if dry_run:
        return _enqueue(context, **arguments)
    with singleton(context.state / 'update_request_enqueue.lock'):
        return _enqueue(context, **arguments)


def _enqueue(
    context,
    *,
    review_date,
    product=None,
    request_id=None,
    window_minutes=None,
    dry_run=False,
):
    if not context.settings.get('multi_product'):
        raise ValueError('Resident update requests require multi_product=true')
    review_date = date.fromisoformat(review_date).isoformat()
    if review_date > datetime.now(TAIPEI).date().isoformat():
        raise ValueError('review_date cannot be in the future')
    product = component_name(product or context.product)
    identifier = request_id or uuid.uuid4().hex
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', identifier):
        raise ValueError('Invalid update request ID')
    minutes = int(
        context.settings.get('update_window_minutes', 60)
        if window_minutes is None
        else window_minutes
    )
    if minutes <= 0:
        raise ValueError('Request window must be positive')
    path = context.state / 'update_requests' / (identifier + '.json')
    existing = read(path)
    if existing:
        if (
            existing.get('product'),
            existing.get('review_date'),
            existing.get('window_minutes'),
        ) != (product, review_date, minutes):
            raise ValueError('Request ID already belongs to a different update')
        return dict(existing, request=str(path))
    clock = time.time()
    request = dict(
        request_id=identifier,
        product=product,
        review_date=review_date,
        status='QUEUED',
        created_at=now(),
        queued_unix=clock,
        expires_unix=clock + minutes * 60,
        window_minutes=minutes,
    )
    if not dry_run:
        atomic(path, request)
    return dict(request, request=str(path), dry_run=dry_run)


def process_requests(
    context, manager, *, clock=None, bootstrap=False, request_id=None
):
    """Run only at XML boundaries; waiting requests never block foreground inference."""
    clock = time.time() if clock is None else clock
    outcomes = []
    directory = 'bootstrap_requests' if bootstrap else 'update_requests'
    event = 'BOOTSTRAP_REQUEST_' if bootstrap else 'UPDATE_REQUEST_'
    window_prefix = 'bootstrap-request:' if bootstrap else 'request:'
    from apl_autotraining.nonchiprc.training.update_job_index import (
        for_manager,
        request_index,
    )

    paths = [
        path
        for path, row in request_index(context, context.state / directory).jobs(
            active_only=True
        )
    ]
    if request_id is not None:
        paths = [p for p in paths if p.stem == request_id]
    requests = []
    for path in paths:
        waits = getattr(context, '_request_io_retry', {})
        if clock < waits.get(str(path), 0):
            continue
        try:
            request = read(path)
            waits.pop(str(path), None)
            if not isinstance(request, dict):
                raise ValueError('Update request must be a JSON object')
            if request.get('status') in TERMINAL:
                continue
            if request.get('request_id') != path.stem:
                raise ValueError('Update request identity mismatch')
            component_name(request['product'])
            if not bootstrap:
                target_date = date.fromisoformat(request['review_date'])
                if target_date > datetime.now(TAIPEI).date():
                    raise ValueError('review_date cannot be in the future')
            elif not request.get('expected_components') or request.get(
                'policy'
            ) not in {'whole_folder_confirmed', 'filename_ok'}:
                raise ValueError('Incomplete initial training request')
            if request.get('status') not in {'QUEUED', 'STARTED'}:
                raise ValueError('Invalid update request status')
            requests.append((float(request['queued_unix']), path, request))
        except Exception as exc:
            if file_access_busy(exc):
                defer_file_access(context, path, exc, clock, event, outcomes)
                continue
            from apl_autotraining.storage.storage_io import text as shared_text

            try:
                atomic(
                    path,
                    dict(
                        status='FAILED',
                        request_id=path.stem,
                        at=now(),
                        error=str(exc),
                        invalid_content=shared_text(path, errors='replace')[
                            :20000
                        ],
                    ),
                )
            except OSError as save_exc:
                if not file_access_busy(save_exc):
                    raise
                defer_file_access(
                    context, path, save_exc, clock, event, outcomes
                )
                continue
            outcomes.append(
                dict(
                    status=event + 'FAILED',
                    request_id=path.stem,
                    error=str(exc),
                )
            )
    for _, path, request in sorted(requests):
        try:
            if request['status'] == 'STARTED':
                job_path = inside(
                    context.runtime / 'background_updates', Path(request['job'])
                )
                job = read(job_path)
                if not job or job.get('product') != request['product']:
                    raise ValueError(
                        'Missing or mismatched background update receipt'
                    )
                status = job['status']
                if status in {'PREPARING', 'RUNNING', 'READY', 'PUBLISHING'}:
                    continue
                if status in {'INTERRUPTED', 'FAILED'} and job.get(
                    'recoverable'
                ):
                    continue
                request.update(
                    status='COMPLETED'
                    if status in {'PUBLISHED', 'CANDIDATE_READY'}
                    else status,
                    finished_at=now(),
                    result=job.get('result'),
                    error=job.get('error'),
                    candidate_ready=(status == 'CANDIDATE_READY'),
                )
                if request['status'] not in TERMINAL:
                    raise ValueError(
                        'Unexpected background update status: ' + status
                    )
                atomic(path, request)
                outcomes.append(
                    dict(
                        status=event + request['status'],
                        request_id=request['request_id'],
                        product=request['product'],
                    )
                )
                continue
            # Recover a worker exit between starting the job and saving its link.
            existing = [
                job_path
                for job_path, job in for_manager(context, manager).jobs(
                    window=window_prefix + request['request_id']
                )
            ]
            if existing:
                if len(existing) != 1:
                    raise ValueError(
                        'Multiple jobs belong to one update request; inspect before recovery'
                    )
                job = read(existing[0])
                if (
                    job.get('product') != request['product']
                    or (
                        not bootstrap
                        and job.get('review_date') != request['review_date']
                    )
                    or (bootstrap and job.get('kind') != 'bootstrap')
                ):
                    raise ValueError('Recovered update job identity mismatch')
                request.update(
                    status='STARTED', job=str(existing[0]), recovered_at=now()
                )
                atomic(path, request)
                continue
            if clock >= float(request.get('expires_unix', float('inf'))):
                request.update(
                    status='EXPIRED',
                    finished_at=now(),
                    error='Request window expired before update started',
                )
                atomic(path, request)
                outcomes.append(
                    dict(
                        status=event + 'EXPIRED',
                        request_id=request['request_id'],
                    )
                )
                continue
            if clock < float(request.get('retry_at', 0)):
                continue
            # Historical replay must never advance using only later-day RS.
            if bootstrap:
                result = manager.start_bootstrap(request)
            else:
                from apl_autotraining.nonchiprc.inference.worker import (
                    confirmed_rows,
                )

                labels, _pending = confirmed_rows(
                    context.for_product(request['product']), cutoff=now()
                )
                if not any(
                    row['review_date'] == request['review_date']
                    for row in labels
                ):
                    request.update(
                        waiting='NO_CONFIRMED_LABELS', retry_at=clock + 30
                    )
                    atomic(path, request)
                    from apl_autotraining.nonchiprc.deployment.runtime_console import (
                        notify,
                    )

                    notify(context, 'request_waiting', request)
                    continue
                result = manager.start(
                    request['product'],
                    review_date=request['review_date'],
                    window='request:' + request['request_id'],
                    deadline=float(request['expires_unix']),
                )
            if result['status'] in {
                'BACKGROUND_BUSY',
                'ALREADY_RUNNING',
                'DEFERRED_MEMORY',
                'NO_CONFIRMED_LABELS',
            }:
                delay = (
                    1
                    if bootstrap and result['status'] == 'BACKGROUND_BUSY'
                    else 30
                )
                request.update(waiting=result['status'], retry_at=clock + delay)
                from apl_autotraining.nonchiprc.deployment.runtime_console import (
                    notify,
                )

                notify(context, 'request_waiting', request)
            elif result['status'] == 'STARTED':
                request.update(
                    status='STARTED', job=result['job'], started_at=now()
                )
                request.pop('waiting', None)
                outcomes.append(
                    dict(
                        status=event + 'STARTED',
                        request_id=request['request_id'],
                        product=request['product'],
                        job=result['job'],
                    )
                )
            elif bootstrap and result['status'] == 'NO_NEW_COMPONENTS':
                request.update(
                    status='SKIPPED', finished_at=now(), result=result
                )
                request.pop('waiting', None)
                outcomes.append(
                    dict(
                        status=event + 'SKIPPED',
                        request_id=request['request_id'],
                        product=request['product'],
                    )
                )
            else:
                request.update(
                    status='FAILED',
                    finished_at=now(),
                    error='Update not started: ' + result['status'],
                )
            atomic(path, request)
        except Exception as exc:
            if file_access_busy(exc):
                defer_file_access(
                    context,
                    path,
                    exc,
                    clock,
                    event,
                    outcomes,
                    product=request['product'],
                )
                continue
            from apl_autotraining.storage.database_retry import retryable

            if retryable(exc):
                raise
            request.update(status='FAILED', finished_at=now(), error=str(exc))
            try:
                atomic(path, request)
            except OSError as save_exc:
                if not file_access_busy(save_exc):
                    raise
                defer_file_access(
                    context,
                    path,
                    save_exc,
                    clock,
                    event,
                    outcomes,
                    product=request['product'],
                )
                continue
            outcomes.append(
                dict(
                    status=event + 'FAILED',
                    request_id=request['request_id'],
                    error=str(exc),
                )
            )
    return outcomes
