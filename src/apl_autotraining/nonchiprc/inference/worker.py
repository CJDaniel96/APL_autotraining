"""Serialize inference and confirmed-review updates through the copied v9 engine."""

from __future__ import annotations

import csv
import json
import shutil
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    atomic,
    component_name,
    digest,
    inside,
    now,
    read,
    sha,
)


def batches(context):
    if context.settings.get('multi_product'):
        return context.queue.manifests()
    paths = list((context.runtime / 'batches').glob('*/manifest.json'))
    return sorted(paths, key=lambda p: (read(p)['timestamp'], p.parent.name))


def job_path(context, batch_id):
    return context.state / 'jobs' / (batch_id + '.json')


def finish_inference(
    context, manifest_path, *, receipt_only=False, production=None
):
    manifest = read(manifest_path)
    batch_id = manifest['batch_id']
    receipt_path = context.root / 'results' / (batch_id + '.json')
    receipt = read(receipt_path)
    if receipt is None:
        if receipt_only:
            raise ValueError('Missing inference receipt')
        production = production or context.production()
        output = context.runtime / 'product_runs' / batch_id
        summaries = list(output.rglob('product_run_summary.json'))
        if len(summaries) != 1:
            raise RuntimeError(
                'Expected exactly one product summary for an immutable batch'
            )
        summary = read(summaries[0])
        if (
            summary.get('failures')
            or summary.get('ng_monitor', {}).get('status') == 'ERROR'
        ):
            raise RuntimeError('Inference/monitor summary reports failure')
        from apl_autotraining.nonchiprc.registry.production_registry import (
            review_cycle_lookup,
        )
        from apl_autotraining.nonchiprc.review.review_sampler import (
            load_predictions,
            prediction_csvs,
            resolve_review_cycle,
        )

        rows, warnings = load_predictions(prediction_csvs([output]))
        if warnings or not rows:
            raise RuntimeError(
                f'Cannot preserve complete prediction provenance: {warnings}'
            )
        lookup = review_cycle_lookup(production.registry_path)
        for row in rows:
            row['review_cycle'] = resolve_review_cycle(row, lookup)
        receipt = dict(
            batch_id=batch_id,
            completed_at=now(),
            summary=str(summaries[0]),
            predictions=rows,
            manifest=str(manifest_path),
        )
        if manifest.get('skipped_images'):
            receipt.update(
                skipped_images=manifest['skipped_images'],
                coverage='PARTIAL_NO_MODEL',
            )
    from apl_autotraining.nonchiprc.review.xml_export import _predictions

    _predictions(
        manifest, receipt
    )  # Require every exact image, finite score and real model version.
    for row in manifest['images']:
        if (
            sha(
                inside(
                    context.root,
                    manifest_path.parent / row['snapshot_relative'],
                )
            )
            != row['sha256']
        ):
            raise ValueError('Immutable prediction image changed')
    if not receipt_path.exists():
        atomic(receipt_path, receipt)
    atomic(
        job_path(context, batch_id),
        dict(
            status='COMPLETED',
            batch_id=batch_id,
            completed_at=receipt['completed_at'],
            receipt=str(receipt_path),
        ),
    )
    if context.settings.get('multi_product'):
        context.queue.update_batch_status(batch_id, 'COMPLETED')
    from apl_autotraining.nonchiprc.review.result_export import (
        publish_completed,
    )

    publish_completed(context, manifest_path)


def infer_batch(context, manifest_path, dry_run=False):
    if dry_run:
        return _infer_batch(context, manifest_path, dry_run)
    from apl_autotraining.nonchiprc.deployment.common import LockBusy, singleton
    from apl_autotraining.nonchiprc.registry.generation_boundary import (
        publication_waiting,
    )

    guard = singleton(context.state / 'generation_boundary.lock')
    try:
        guard.__enter__()
    except LockBusy:
        return 'WAITING_PUBLICATION'
    try:
        if publication_waiting(context):
            from apl_autotraining.nonchiprc.deployment.runtime_console import (
                notify,
            )

            notify(context, 'publication_wait')
            return 'WAITING_PUBLICATION'
        return _infer_batch(context, manifest_path, dry_run)
    finally:
        guard.__exit__(None, None, None)


def _infer_batch(context, manifest_path, dry_run=False):
    display_started = time.perf_counter()
    manifest = read(manifest_path)
    if context.settings.get('multi_product'):
        context = context.for_product(manifest['product'])
    batch_id = manifest['batch_id']
    status_path = job_path(context, batch_id)
    previous = read(status_path, {})
    if previous.get('status') == 'COMPLETED':
        if context.settings.get('multi_product'):
            context.queue.update_batch_status(batch_id, 'COMPLETED')
        from apl_autotraining.nonchiprc.review.result_export import (
            publish_completed,
        )

        publish_completed(context, manifest_path, dry_run=dry_run)
        return 'SKIPPED'
    if previous.get('status') in {'RUNNING', 'FAILED'}:
        raise RuntimeError(
            f'Batch {batch_id} needs recovery; inspect {status_path}. No automatic replay.'
        )
    production = context.production()
    registry = read(production.registry_path, {})
    known = {
        unit.get('identity', {}).get('component')
        for unit in registry.get('models', {}).values()
        if unit.get('identity', {}).get('product') == context.product
        and unit.get('active_version')
    }
    required = {r['component'] for r in manifest['images']}
    missing = sorted(required - known)
    if missing:
        from apl_autotraining.nonchiprc.registry.model_admission import policy

        if policy(context) == 'skip_at_receive':
            raise ValueError(
                'Previously admitted model is unavailable; restore publication, not a 30-second no-model retry: '
                + str(missing)
            )
        if not dry_run:
            atomic(
                status_path,
                dict(status='WAITING_MODELS', missing=missing, at=now()),
            )
            if context.settings.get('multi_product'):
                context.queue.update_batch_status(
                    batch_id, 'WAITING_MODELS', missing, retry_seconds=30
                )
            from apl_autotraining.nonchiprc.deployment.runtime_console import (
                notify,
            )

            notify(context, 'waiting_models', context.product, missing)
        return 'WAITING_MODELS'
    for row in manifest['images']:
        source = inside(
            context.root, manifest_path.parent / row['snapshot_relative']
        )
        if sha(source) != row['sha256']:
            raise ValueError(f'Snapshot changed: {source}')
    output = context.runtime / 'product_runs' / batch_id
    command = context.command(
        'production_runner.py',
        '--input',
        manifest_path.parent / 'input',
        '--output',
        output,
        '--product',
        context.product,
        '--production-date',
        manifest['production_date'],
        '--batch-size',
        context.settings['batch_size'],
        '--device',
        context.settings['device'],
        '--stop-on-error',
    )
    if dry_run:
        print(json.dumps(command, ensure_ascii=False))
        return 'PLANNED'
    from apl_autotraining.nonchiprc.deployment.recovery import (
        execution,
        interrupted,
    )

    saved = execution(context, manifest, manifest_path, command)
    if saved['manifest_sha256'] != sha(manifest_path):
        raise ValueError('Inference acquisition manifest changed')
    command = saved['command']
    from apl_autotraining.nonchiprc.inference.production_config import (
        load_production_config,
    )

    production = load_production_config(
        Path(saved['config']), workspace_root=context.root
    )
    atomic(
        status_path,
        dict(
            status='RUNNING',
            batch_id=batch_id,
            started_at=now(),
            recoveries=previous.get('recoveries', 0),
            registry_sha256=saved['registry_sha256'],
        ),
    )
    if context.settings.get('multi_product'):
        context.queue.update_batch_status(batch_id, 'RUNNING')
    from apl_autotraining.nonchiprc.deployment.runtime_console import notify

    notify(context, 'inference_begin', manifest)
    try:
        context.execute(command, 'infer_' + batch_id)
        finish_inference(context, manifest_path, production=production)
    except BaseException as exc:
        if read(status_path, {}).get('status') == 'COMPLETED':
            owner = getattr(context, '_owner', context)
            if not hasattr(owner, '_xml_retry'):
                owner._xml_retry = {}
            owner._xml_retry[batch_id] = time.time() + 30
            raise  # Result delivery retries from the committed receipt, without inference.
        atomic(
            status_path,
            dict(
                status='FAILED',
                batch_id=batch_id,
                at=now(),
                error=str(exc),
                recoveries=previous.get('recoveries', 0),
                recoverable=interrupted(exc),
                retry_at=time.time() + 30,
                note='Journaled transient interruptions retry; invalid evidence remains blocked.',
            ),
        )
        if context.settings.get('multi_product'):
            context.queue.update_batch_status(batch_id, 'FAILED', str(exc))
        raise
    notify(
        context,
        'inference_complete',
        manifest,
        time.perf_counter() - display_started,
    )
    return 'COMPLETED'


def _confirmed_rows_reference(context, cutoff=None):
    """Join late RS to immutable acquisition metadata, retaining actual arrival time."""
    date_source = context.settings.get('review_date_source', 'received_at')
    records = (
        context.queue.rs_records(context.product, cutoff)
        if context.settings.get('multi_product')
        else read(context.state / 'rs_records.json', {})
    )
    lookup = {}
    for record in records.values():
        if record['product'] != context.product:
            continue
        if cutoff and datetime.fromisoformat(
            record['received_at']
        ) > datetime.fromisoformat(cutoff):
            continue
        if datetime.fromisoformat(record['received_at']) > datetime.now(TAIPEI):
            continue
        key = (record['product'], record['station'], record['timestamp'])
        lookup.setdefault(key, []).append(record)
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    excluded = excluded_keys(context.production())
    from apl_autotraining.nonchiprc.inference.light_policy import selected

    lights = selected(context.settings)
    labels, pending, used = [], [], {}
    for manifest_path in batches(context):
        meta = read(manifest_path)
        if meta['product'] != context.product:
            continue
        status = read(job_path(context, meta['batch_id']), {})
        if status.get('status') != 'COMPLETED':
            continue
        if cutoff and datetime.fromisoformat(
            status['completed_at']
        ) > datetime.fromisoformat(cutoff):
            continue
        key = (meta['product'], meta['rs_station'], meta['timestamp'])
        from apl_autotraining.nonchiprc.receiving.rs_evidence import (
            accepted,
            truth,
        )

        matches = accepted(
            meta, lookup.get(key, []), manifest_path.parent / 'source.xml'
        )
        if not matches:
            pending.append(meta['batch_id'])
            continue
        if len(matches) != 1:
            raise ValueError(
                f'Conflicting RS evidence for {key}; update blocked'
            )
        evidence = matches[0]
        review_date = (
            datetime.strptime(evidence['timestamp'], '%Y%m%d%H%M%S')
            .date()
            .isoformat()
            if date_source == 'rs_timestamp'
            else evidence['received_at'][:10]
        )
        receipt = read(context.root / 'results' / (meta['batch_id'] + '.json'))
        prediction_lookup = {
            (r['component'], r['image_sha256']): r
            for r in receipt['predictions']
        }
        for image in meta['images']:
            if image['component'].rsplit('__', 1)[-1] not in lights:
                continue
            if (
                meta['product'],
                image['component'],
                image['sha256'],
            ) in excluded:
                continue
            label = truth(
                evidence,
                image['physical_component'],
                image['board'],
                meta=dict(meta, _review_image=image),
            )
            if label is None:
                continue
            if (
                label == 'OK'
                and not context.settings['rs_unlisted_components_are_ok']
                and evidence.get('label_mode') != 'explicit'
            ):
                continue
            prediction = prediction_lookup.get(
                (image['component'], image['sha256'])
            )
            if prediction is None:
                raise ValueError(
                    'Confirmed image is missing original inference evidence'
                )
            content_key = (meta['product'], image['component'], image['sha256'])
            if content_key in used and used[content_key] != label:
                raise ValueError(
                    'Same component/image content has conflicting confirmed labels'
                )
            used[content_key] = label
            row = dict(
                product=meta['product'],
                component=image['component'],
                production_date=meta['production_date'],
                sha256=image['sha256'],
                ground_truth=label,
                label_source=evidence.get('label_source', 'RS'),
                reference_id=evidence['reference_id'],
                available_at=evidence['received_at'],
                review_date=review_date,
                review_date_source=date_source,
                rs_timestamp=evidence['timestamp'],
                prediction=prediction,
            )
            if evidence.get('label_mode') == 'explicit':
                row['explicit_label'] = True
            labels.append(row)
    # Preserve per-version prediction provenance even when identical content recurs.
    unique = {}
    for row in labels:
        key = tuple(
            row[k]
            for k in ('product', 'component', 'production_date', 'sha256')
        ) + (row['prediction']['backend'], row['prediction']['model_version'])
        if (
            key not in unique
            or row['available_at'] < unique[key]['available_at']
        ):
            unique[key] = row
    return list(unique.values()), pending


def confirmed_rows(context, cutoff=None):
    if context.settings.get('multi_product'):
        from apl_autotraining.nonchiprc.review.feedback_index import for_context

        return for_context(context).confirmed(context, cutoff)
    return _confirmed_rows_reference(context, cutoff)


def supplement_ng(context, production, labels):
    """Enrol unsampled confirmed NG with real stored predictions, never synthetic provenance."""
    from apl_autotraining.nonchiprc.review.review_sampler import (
        append_csv,
        identity_key,
        load_sampled_keys,
        safe_part,
        write_manifest,
    )

    history = production.review_queue_root / 'sampling_history.csv'
    known = load_sampled_keys(history)
    additions = []
    for label in labels:
        if label['ground_truth'] != 'NG':
            continue
        row = dict(label['prediction'])
        key = identity_key(row)
        if key in known:
            continue
        run_id = 'rs_' + digest(list(key))[:24]
        source = inside(context.root, row['source_image_path'])
        if sha(source) != row['image_sha256']:
            raise ValueError('Original NG prediction image changed')
        queue = (
            production.review_queue_root
            / row['product']
            / row['component']
            / row['review_cycle']
            / row['production_date']
            / 'confirmed_RS'
        )
        destination = queue / (
            row['image_sha256'][:12] + '__' + safe_part(source.name, 'image')
        )
        base = (
            production.review_root
            / row['product']
            / row['component']
            / row['review_cycle']
        )
        row.update(
            sampling_run_id=run_id,
            sampled_at_utc=now(),
            sampling_bucket='confirmed_RS',
            queue_path=str(destination),
            review_ok_dir=str(base / 'OK' / row['production_date']),
            review_ng_dir=str(base / 'NG' / row['production_date']),
        )
        inside(context.root, destination).parent.mkdir(
            parents=True, exist_ok=True
        )
        if destination.exists() and sha(destination) != row['image_sha256']:
            raise ValueError('Conflicting supplemental queue file')
        if not destination.exists():
            from apl_autotraining.storage.immutable_image_storage import (
                enabled as share_enabled,
            )
            from apl_autotraining.storage.immutable_image_storage import (
                store as store_image,
            )

            if share_enabled(production, source):
                store_image(source, destination, row['image_sha256'])
            else:
                shutil.copy2(source, destination)
        write_manifest(
            production.review_queue_root / '_manifests' / (run_id + '.csv'),
            [row],
        )
        additions.append(row)
        known.add(key)
    if additions:
        append_csv(history, additions)
    return len(additions)


def update_once(context, dry_run=False, *, review_date=None, frozen_rows=None):
    production = context.production()
    explicit_date = review_date is not None
    date_source = context.settings.get('review_date_source', 'received_at')
    if read(context.state / 'receiver.json', {}).get('rs_issues'):
        raise ValueError(
            'RS parser has unresolved malformed records; inspect receiver.json before updating'
        )
    status_path = context.update_state_path
    old = read(status_path, {})
    if old.get('status') in {'RUNNING', 'FAILED'}:
        raise RuntimeError(f'Previous update needs inspection: {status_path}')
    if (production.model_root / '.daily_update.lock').exists():
        raise RuntimeError(
            'Core daily_update lock exists; inspect the interrupted update'
        )
    labels, pending = (
        confirmed_rows(context) if frozen_rows is None else frozen_rows
    )
    if review_date is None:
        # Replay follows the latest day actually received AND inferred, not the
        # current wall-clock date or unreceived files still in the source tree.
        review_date = (
            max(row['review_date'] for row in labels)
            if date_source == 'rs_timestamp' and labels
            else (
                datetime.now(TAIPEI).date()
                - timedelta(
                    days=context.settings.get('update_review_days_ago', 0)
                )
            ).isoformat()
        )
    date.fromisoformat(review_date)
    if review_date > datetime.now(TAIPEI).date().isoformat():
        raise ValueError('review_date cannot be in the future')
    # A next-morning update may explicitly target yesterday's confirmed reviews.
    future_labels = sum(
        max(
            row['review_date'],
            row.get('gate_review_date') or row['review_date'],
        )
        > review_date
        for row in labels
    )
    labels = [
        row
        for row in labels
        if max(
            row['review_date'],
            row.get('gate_review_date') or row['review_date'],
        )
        <= review_date
    ]
    if not labels:
        return dict(status='NO_CONFIRMED_LABELS', pending_rs=len(pending))
    fingerprint = digest(
        dict(
            labels=[
                dict(
                    **{k: v for k, v in row.items() if k != 'prediction'},
                    prediction_version=row['prediction']['model_version'],
                    prediction_backend=row['prediction']['backend'],
                    review_cycle=row['prediction']['review_cycle'],
                )
                for row in labels
            ],
            threshold_policy=production.raw.get('threshold', {}),
            retraining_policy=production.raw.get('retraining', {}),
            review_days_ago=context.settings.get('update_review_days_ago', 0),
            review_date_source=date_source,
        )
    )
    if (
        old.get('fingerprint') == fingerprint
        and old.get('status') == 'COMPLETED'
        and (not explicit_date or old.get('review_date') == review_date)
    ):
        return dict(status='NO_NEW_LABELS', pending_rs=len(pending))
    csv_path = context.runtime / 'labels' / (fingerprint + '.csv')
    command = context.command(
        'daily_update.py',
        '--confirmed-labels',
        csv_path,
        '--review-date',
        review_date,
        '--product',
        context.product,
    )
    if dry_run:
        return dict(
            status='PLANNED',
            labels=len(labels),
            pending_rs=len(pending),
            review_date=review_date,
            review_date_source=date_source,
            pending_future_labels=future_labels,
            command=command,
        )
    atomic(
        status_path,
        dict(status='RUNNING', started_at=now(), fingerprint=fingerprint),
    )
    try:
        from apl_autotraining.nonchiprc.inference.runtime_progress import (
            emit_progress,
        )

        emit_progress(
            '更新資料確認',
            detail=f'更新日{review_date}；已配對{len(labels)}筆影像標籤；{len(pending)}份XML尚無RS',
        )
        supplemented = supplement_ng(context, production, labels)
        fields = [
            'product',
            'component',
            'production_date',
            'sha256',
            'ground_truth',
            'label_source',
            'reference_id',
            'review_date',
            'available_at',
            'review_date_source',
            'rs_timestamp',
            'gate_review_date',
        ]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fields, extrasaction='ignore'
            )
            writer.writeheader()
            # Core CSV identity has no model-version column. The manifests retain it.
            csv_labels = {}
            for row in sorted(labels, key=lambda r: r['available_at']):
                key = tuple(
                    row[k]
                    for k in (
                        'product',
                        'component',
                        'production_date',
                        'sha256',
                    )
                )
                csv_labels.setdefault(key, row)
                if row.get('gate_review_date') and row['gate_review_date'] > (
                    csv_labels[key].get('gate_review_date')
                    or csv_labels[key]['review_date']
                ):
                    csv_labels[key] = row
            writer.writerows(csv_labels.values())
        context.execute(
            command, 'update_' + datetime.now(TAIPEI).strftime('%Y%m%d_%H%M%S')
        )
        result = dict(
            status='COMPLETED',
            completed_at=now(),
            fingerprint=fingerprint,
            labels=len(labels),
            supplemented_ng=supplemented,
            pending_rs=len(pending),
            review_date=review_date,
            review_date_source=date_source,
            pending_future_labels=future_labels,
        )
        result['waiting_components'] = read(
            production.calibration_root / 'known_ng_validation.json', {}
        ).get('waiting_components', [])
        atomic(status_path, result)
        return result
    except BaseException as exc:
        atomic(
            status_path,
            dict(
                status='FAILED',
                at=now(),
                fingerprint=fingerprint,
                error=str(exc),
            ),
        )
        raise


def bootstrap(context, dry_run=False, *, components=None):
    production = context.production()
    from apl_autotraining.nonchiprc.review.fixed_holdout import (
        training_images_allowed,
    )

    training_images_allowed(production)
    existing = read(production.registry_path, {}).get('models', {})
    if existing and components is None:
        raise RuntimeError(
            'Initial models already exist; bootstrap is not a daily retraining command'
        )
    if components is not None:
        components = sorted({component_name(value) for value in components})
        registered = {
            unit['identity']['component'] for unit in existing.values()
        }
        if not components or registered.intersection(components):
            raise ValueError(
                'Initial training may only add unregistered components'
            )
    roots = (
        [
            production.train_root / context.product / component / 'OK'
            for component in components
        ]
        if components is not None
        else [production.train_root]
    )
    images = [
        p
        for root in roots
        for p in root.rglob('*')
        if p.is_file()
        and p.suffix.lower()
        in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    ]
    if not images:
        raise RuntimeError(
            f'Place confirmed initial OK in {production.train_root}/PRODUCT/COMPONENT__LIGHT/OK/ for the configured view'
        )
    for image in images:
        inside(context.root, image)
    state_path = (
        context.state / 'bootstrap.json'
        if context.product == context.settings['product']
        else context.state / 'bootstrap' / (context.product + '.json')
    )
    old = read(state_path, {})
    if old.get('status') in {'RUNNING', 'FAILED'}:
        raise RuntimeError('Inspect interrupted bootstrap before resuming')
    command = context.command(
        'auto_train_multimodel_fast.py',
        '--batch-size',
        context.settings['batch_size'],
    )
    for component in components or []:
        command.extend(['--component', component])
    if dry_run:
        return dict(status='PLANNED', images=len(images), command=command)
    atomic(state_path, dict(status='RUNNING', started_at=now()))
    try:
        context.execute(
            command,
            'bootstrap_' + datetime.now(TAIPEI).strftime('%Y%m%d_%H%M%S'),
        )
        atomic(state_path, dict(status='COMPLETED', completed_at=now()))
        return dict(status='COMPLETED')
    except BaseException as exc:
        atomic(state_path, dict(status='FAILED', at=now(), error=str(exc)))
        raise


def update_due(context, clock=None):
    scheduled = context.settings.get('update_time')
    if not scheduled:
        return False
    clock = clock or datetime.now(TAIPEI)
    hour, minute = map(int, scheduled.split(':'))
    elapsed = (clock.hour * 60 + clock.minute - hour * 60 - minute) % (24 * 60)
    return elapsed < int(context.settings['update_window_minutes'])


def work_once(context, dry_run=False, *, inference_only=False):
    outcome = []
    if context.settings.get('multi_product'):
        if not dry_run:
            from apl_autotraining.nonchiprc.deployment.recovery import reconcile

            outcome.extend(reconcile(context))
        if not inference_only:
            from apl_autotraining.nonchiprc.training.background_updates import (
                UpdateManager,
            )

            if getattr(context, '_updates', None) is None:
                context._updates = UpdateManager(context)
            outcome.extend(context._updates.poll(publish=not dry_run))
        if not dry_run and not inference_only:
            from apl_autotraining.nonchiprc.training.bootstrap_requests import (
                process_requests as process_bootstrap_requests,
            )

            outcome.extend(
                process_bootstrap_requests(context, context._updates)
            )
            from apl_autotraining.nonchiprc.training.update_requests import (
                process_requests,
            )

            outcome.extend(process_requests(context, context._updates))
        if (
            not inference_only
            and update_due(context)
            and not dry_run
            and time.time() >= getattr(context, '_update_retry_after', 0)
        ):
            try:
                outcome.extend(context._updates.schedule())
            except Exception as exc:
                context._update_retry_after = time.time() + 30
                outcome.append(dict(status='UPDATE_REJECTED', error=str(exc)))
        for manifest in context.queue.manifests(pending=True):
            product = read(manifest)['product']
            recovering = getattr(context, '_recovering_inference', {}).get(
                product
            )
            if (
                not inference_only
                and product in context._updates.blocked_products
            ) or (recovering and recovering != manifest.parent.name):
                continue
            try:
                status = infer_batch(context, manifest, dry_run=dry_run)
            except Exception as exc:
                from apl_autotraining.storage.database_retry import retryable

                if retryable(exc):
                    raise
                # A failed immutable job remains visible; other products keep running.
                previous = read(job_path(context, manifest.parent.name), {})
                if previous.get('status') not in {'COMPLETED', 'FAILED'}:
                    atomic(
                        job_path(context, manifest.parent.name),
                        dict(status='FAILED', at=now(), error=str(exc)),
                    )
                    context.queue.update_batch_status(
                        manifest.parent.name, 'FAILED', str(exc)
                    )
                if previous.get('recoverable') and not dry_run:
                    context._recovering_inference[product] = (
                        manifest.parent.name
                    )
                from apl_autotraining.nonchiprc.deployment.runtime_console import (
                    notify,
                )

                notify(
                    context,
                    'inference_error',
                    product,
                    manifest.parent.name,
                    str(exc),
                )
                outcome.append(
                    dict(
                        batch_id=manifest.parent.name,
                        status='FAILED',
                        error=str(exc),
                    )
                )
                continue
            if status not in {'SKIPPED', 'WAITING_MODELS'}:
                outcome.append(
                    dict(batch_id=manifest.parent.name, status=status)
                )
                break
        counts = context.queue.counts()
        atomic(
            context.state / 'worker_heartbeat.json',
            dict(
                at=now(),
                outcome=outcome,
                jobs=counts,
                automatic_update_time=context.settings.get('update_time'),
            ),
        )
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        notify(context, 'cycle', outcome, counts)
        return outcome
    # Finish due updates at a batch boundary before claiming the next batch.
    if not inference_only and update_due(context):
        outcome.append(update_once(context, dry_run=dry_run))
    for manifest in batches(context):
        status = infer_batch(context, manifest, dry_run=dry_run)
        if status not in {'SKIPPED', 'WAITING_MODELS'}:
            outcome.append(dict(batch_id=manifest.parent.name, status=status))
            break
    atomic(
        context.state / 'worker_heartbeat.json',
        dict(
            at=now(),
            outcome=outcome,
            automatic_update_time=context.settings.get('update_time'),
        ),
    )
    return outcome
