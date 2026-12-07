"""Resume only journaled, unchanged acquisitions; never guess a failed job's state."""

import time
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    inside,
    now,
    read,
    sha,
)

MAX_RECOVERIES = 3


def interrupted(exc):
    if isinstance(exc, (KeyboardInterrupt, SystemExit, MemoryError, OSError)):
        return True
    message = str(exc).lower()
    return any(
        value in message
        for value in (
            'session exited',
            'session response',
            'outofmemoryerror:',
            'out of memory',
            'brokenpipeerror:',
            'permissionerror:',
            'blockingioerror:',
            'timeouterror:',
            'disk i/o error',
            'database is locked',
            'database is busy',
        )
    )


def execution(context, manifest, manifest_path, command):
    path = (
        context.state / 'inference_context' / (manifest['batch_id'] + '.json')
    )
    saved = read(path)
    if saved:
        validate_execution(context, saved)
        return saved
    config = (
        context.root
        / 'config/inference_recovery'
        / (manifest['batch_id'] + '.json')
    )
    from apl_autotraining.nonchiprc.inference.production_config import (
        _resolve_path,
    )

    production = context.production()
    raw = production.raw
    # Queued acquisitions retain their original lights even after an operator
    # changes deployment.json for future receipts.
    raw['capture_channels'] = {
        context.product: sorted(
            {r['component'].rsplit('__', 1)[-1] for r in manifest['images']}
        )
    }
    for key in raw['paths']:
        raw['paths'][key] = str(
            _resolve_path(context.config, raw['paths'][key], key)
        )
    if raw.get('experiment_root'):
        raw['experiment_root'] = str(
            _resolve_path(
                context.config, raw['experiment_root'], 'experiment_root'
            )
        )
    monitor = raw.get('ng_monitor', {})
    if monitor.get('output_root'):
        monitor['output_root'] = str(
            _resolve_path(
                context.config, monitor['output_root'], 'ng_monitor.output_root'
            )
        )
    ingestion = raw.get('ingestion', {})
    if ingestion.get('cad_files'):
        ingestion['cad_files'] = [
            str(_resolve_path(context.config, value, 'cad_files'))
            for value in ingestion['cad_files']
        ]
    atomic(config, raw)
    command = list(command)
    command[command.index('--config') + 1] = str(config)
    command.extend(['--recovery-key', manifest['batch_id']])
    saved = dict(
        schema_version=1,
        batch_id=manifest['batch_id'],
        product=context.product,
        config=str(config),
        config_sha256=sha(config),
        registry=str(context.production().registry_path),
        registry_sha256=sha(context.production().registry_path),
        command=command,
        manifest_sha256=sha(manifest_path),
        created_at=now(),
        engine={
            name: sha(
                layout.manifest_path(context.root, f'autotraining/{name}')
            )
            for name in (
                'inference.py',
                'inference_multimodel.py',
                'production_runner.py',
                'review_sampler.py',
                'inference_recovery.py',
            )
        },
    )
    atomic(path, saved)
    return saved


def validate_execution(context, saved):
    for key in ('config', 'registry'):
        path = inside(context.root, saved[key])
        if not path.is_file() or sha(path) != saved[key + '_sha256']:
            raise ValueError(
                'Recovery '
                + key
                + ' changed; original model/configuration required'
            )
    for name, expected in saved.get('engine', {}).items():
        artifact = layout.manifest_path(context.root, f'autotraining/{name}')
        if not artifact.is_file() or sha(artifact) != expected:
            raise ValueError('Recovery inference code changed: ' + name)


def reconcile(context):
    """Called before update publication; completed receipts beat stale queue flags."""
    outcomes, blocked = [], {}
    initial = not getattr(context, '_recovery_checked', False)
    context._recovery_checked = True
    with context.queue.connect() as db:
        query = 'SELECT batch_id,product,manifest,status,exported FROM batches'
        watched = list(getattr(context, '_recovering_inference', {}).values())
        watched += list(getattr(context, '_xml_retry', {}))
        parameters = []
        if initial:
            query += " WHERE status!='COMPLETED' OR exported=0"
        else:
            query += " WHERE status IN ('RUNNING','FAILED')"
            if watched:
                query += (
                    ' OR batch_id IN (' + ','.join('?' for _ in watched) + ')'
                )
                parameters = watched
        rows = db.execute(
            query + ' ORDER BY acquired,batch_id', parameters
        ).fetchall()
    for (
        batch_id,
        product,
        manifest_name,
        indexed_status,
        indexed_exported,
    ) in rows:
        product_context = context.for_product(product)
        job_path = context.state / 'jobs' / (batch_id + '.json')
        job = read(job_path, {})
        status = job.get('status')
        if status == 'COMPLETED':
            from apl_autotraining.nonchiprc.receiving.line_adapter import (
                load as line_adapter,
            )

            if indexed_status != 'COMPLETED':
                context.queue.update_batch_status(batch_id, 'COMPLETED')
            if not hasattr(context, '_xml_retry'):
                context._xml_retry = {}
            retry_due = time.time() >= context._xml_retry.get(
                batch_id, float('inf')
            )
            missing_output = not indexed_exported or not line_adapter(
                product_context
            ).output_complete(product_context, batch_id)
            if (initial or retry_due) and missing_output:
                try:
                    from apl_autotraining.nonchiprc.review.result_export import (
                        publish_completed,
                    )

                    outcomes.append(
                        publish_completed(product_context, Path(manifest_name))
                    )
                    context._xml_retry.pop(batch_id, None)
                except Exception as exc:
                    context._xml_retry[batch_id] = time.time() + 30
                    outcomes.append(
                        dict(
                            status='OUTPUT_RECOVERY_FAILED',
                            batch_id=batch_id,
                            error=str(exc),
                        )
                    )
            continue
        candidate = status == 'RUNNING' or (
            status == 'FAILED' and job.get('recoverable')
        )
        if not candidate:
            if status == 'RECOVERY_QUEUED':
                blocked.setdefault(product, batch_id)
            continue
        if not initial and time.time() < job.get('retry_at', 0):
            blocked.setdefault(product, batch_id)
            continue
        try:
            from apl_autotraining.nonchiprc.inference.worker import (
                finish_inference,
            )

            receipt = product_context.root / 'results' / (batch_id + '.json')
            if receipt.is_file():
                finish_inference(
                    product_context, Path(manifest_name), receipt_only=True
                )
                outcomes.append(
                    dict(
                        status='INFERENCE_RECEIPT_RECOVERED', batch_id=batch_id
                    )
                )
                continue
            saved = read(
                context.state / 'inference_context' / (batch_id + '.json')
            )
            if not saved:
                raise ValueError(
                    'No frozen inference context; legacy partial output needs inspection'
                )
            validate_execution(product_context, saved)
            if saved['manifest_sha256'] != sha(manifest_name):
                raise ValueError('Recovery acquisition manifest changed')
            count = int(job.get('recoveries', 0))
            if count >= MAX_RECOVERIES:
                raise ValueError('Automatic inference recovery limit reached')
            job.update(
                status='RECOVERY_QUEUED',
                recoveries=count + 1,
                recovered_at=now(),
                previous_error=job.get('error'),
            )
            atomic(job_path, job)
            context.queue.update_batch_status(batch_id, 'QUEUED')
            blocked.setdefault(product, batch_id)
            outcomes.append(
                dict(
                    status='INFERENCE_RECOVERY_QUEUED',
                    batch_id=batch_id,
                    attempt=count + 1,
                )
            )
        except Exception as exc:
            from apl_autotraining.storage.database_retry import retryable

            if retryable(exc):
                raise
            job.update(
                status='FAILED', recoverable=False, recovery_error=str(exc)
            )
            atomic(job_path, job)
            context.queue.update_batch_status(batch_id, 'FAILED', str(exc))
            outcomes.append(
                dict(
                    status='INFERENCE_RECOVERY_BLOCKED',
                    batch_id=batch_id,
                    error=str(exc),
                )
            )
    context._recovering_inference = blocked
    if outcomes:
        atomic(
            context.state / 'recovery_latest.json',
            dict(at=now(), outcomes=outcomes),
        )
        if not getattr(context, '_status_console', None):
            for outcome in outcomes:
                print('Recovery:', outcome, flush=True)
    return outcomes
