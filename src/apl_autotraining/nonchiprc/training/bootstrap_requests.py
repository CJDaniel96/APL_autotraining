"""Initial training requests, isolated model construction and standalone compatibility."""

import copy
import re
import time
import uuid
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    Context,
    LockBusy,
    atomic,
    digest,
    now,
    read,
    singleton,
)


def source_signature(rows, policy):
    return digest(
        [
            policy,
            [
                (row['source'], row['relative'], row['bytes'], row['mtime_ns'])
                for row in rows
            ],
        ]
    )


def preserve_existing(before, after):
    """Ignore only an empty optional-field initialization; preserve exact old units."""
    restored = False
    for key, unit in before.items():
        actual = copy.deepcopy(after.get(key))
        if not isinstance(actual, dict):
            raise ValueError('Initial addition removed an existing model')
        old_versions = {v['version_id']: v for v in unit.get('versions', [])}
        for version in actual.get('versions', []):
            old = old_versions.get(version['version_id'], {})
            if (
                old.get('retraining') is None
                and version.get('retraining') == {}
            ):
                if 'retraining' in old:
                    version['retraining'] = old['retraining']
                else:
                    version.pop('retraining', None)
        if actual != unit:
            raise ValueError(
                'Initial addition changed an existing model or threshold; refusing publication'
            )
        if after[key] != unit:
            after[key] = unit
            restored = True
    return restored


def missing_components(context, components):
    from apl_autotraining.nonchiprc.registry.model_admission import available

    requested = set(components)
    known = available(context, context.product)
    from apl_autotraining.nonchiprc.registry.candidate_control import working

    draft = working(context, create=False)
    if draft is not context:
        known = known | available(draft, context.product)
    registered = {
        unit['identity']['component']
        for unit in read(context.production().registry_path, {})
        .get('models', {})
        .values()
    }
    incomplete = (requested - known) & registered
    if incomplete:
        raise ValueError(
            'Registered components have no active model; inspect/recover instead of replacing: '
            + ', '.join(sorted(incomplete))
        )
    return sorted(requested - known)


def enqueue(
    context,
    *,
    source=None,
    policy=None,
    initial_ok_source=None,
    request_id=None,
    dry_run=False,
):
    if not context.settings.get('multi_product'):
        raise ValueError(
            'Resident initial training requires multi_product=true'
        )
    from apl_autotraining.nonchiprc.receiving.prepare_source import (
        inspect_initial,
    )
    from apl_autotraining.nonchiprc.training.initial_setup import (
        register_product,
        resolve_initial_folder,
    )

    if source is not None and initial_ok_source is not None:
        raise ValueError('Choose --source or --initial-ok-source, not both')
    if source is None:
        folder = resolve_initial_folder(context, initial_ok_source)
        context._initial_ok_override = folder
        context.settings = dict(
            context.settings,
            source_mode='explicit_paths',
            initial_ok_source=folder,
        )
        context._sources_resolved = False
    policy = policy or context.settings.get('initial_ok_policy', 'filename_ok')
    source = context._source_path(source) if source is not None else None
    plan, rows = inspect_initial(context, source, policy)
    identifier = request_id or uuid.uuid4().hex
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', identifier):
        raise ValueError('Invalid initial training request ID')
    directory = context.state / 'bootstrap_requests'
    path = directory / (identifier + '.json')
    old = read(path)
    if old:
        old_rows = [
            row
            for row in rows
            if row['component'] in old.get('expected_components', [])
        ]
        if (old.get('product'), old.get('source_signature')) != (
            context.product,
            source_signature(old_rows, policy),
        ):
            raise ValueError('Initial request ID belongs to another source')
        return dict(old, request=str(path))
    all_components = {row['component'] for row in rows}
    missing = missing_components(context, all_components)
    skipped = sorted(all_components - set(missing))
    rows = [row for row in rows if row['component'] in missing]
    signature = source_signature(rows, policy)
    request = dict(
        request_id=identifier,
        product=context.product,
        status='QUEUED',
        created_at=now(),
        queued_unix=time.time(),
        policy=policy,
        initial_ok_source=plan['ok_source'],
        source_signature=signature,
        source_images=len(rows),
        expected_components=missing,
        skipped_components=skipped,
    )
    request.update(
        selected_views=plan.get('selected_views', ['side']),
        missing_views=plan.get('missing_views', []),
    )
    if not missing:
        if not dry_run:
            register_product(
                context, initial_ok_source=plan['ok_source'], policy=policy
            )
        return dict(
            request,
            status='SKIPPED',
            reason='NO_NEW_COMPONENTS',
            dry_run=dry_run,
            note='全部元件已有正式模型，無須建模。',
        )
    if dry_run:
        return dict(request, request=str(path), dry_run=True)
    with singleton(context.state / 'bootstrap_request_enqueue.lock'):
        existing = read(path)
        if existing:
            if (existing.get('product'), existing.get('source_signature')) != (
                context.product,
                signature,
            ):
                raise ValueError('Initial request ID belongs to another source')
            return dict(existing, request=str(path))
        for other in directory.glob('*.json'):
            old = read(other)
            if old.get('product') == context.product and old.get('status') in {
                'QUEUED',
                'STARTED',
            }:
                if old.get('source_signature') != signature:
                    raise ValueError(
                        'Another initial training request already targets this product'
                    )
                return dict(old, request=str(other))
        register_product(
            context, initial_ok_source=plan['ok_source'], policy=policy
        )
        atomic(path, request)
    return dict(request, request=str(path), dry_run=False)


def process_requests(context, manager, *, clock=None, request_id=None):
    from apl_autotraining.nonchiprc.training.update_requests import (
        process_requests as process,
    )

    return process(
        context, manager, clock=clock, bootstrap=True, request_id=request_id
    )


def run_initial_job(context, job):
    """Train absent components privately; existing model units never enter training."""
    request = job['initial_request']
    targets = job.get('training_components', request['expected_components'])
    incremental = bool(
        read(context.production().registry_path, {}).get('models')
    )
    if incremental:
        from apl_autotraining.nonchiprc.training.background_updates import (
            snapshot,
        )

        stage = snapshot(context, job)
    else:
        stage = fresh_stage(context, job)
    stage.settings.update(
        source_mode='explicit_paths',
        initial_ok_source=request['initial_ok_source'],
        initial_ok_policy=request['policy'],
        aoi_source=str(context.source('aoi_source')),
        rs_source=str(context.source('rs_source')),
    )
    stage._sources_resolved = True
    from apl_autotraining.nonchiprc.receiving.prepare_source import (
        inspect_initial,
        prepare,
        prepare_components,
    )

    _, rows = inspect_initial(stage, None, request['policy'])
    rows = [
        row
        for row in rows
        if row['component'] in request['expected_components']
    ]
    if source_signature(rows, request['policy']) != request['source_signature']:
        raise ValueError(
            'Initial OK source changed after the request was queued'
        )
    before = read(stage.production().registry_path, {}).get('models', {})
    if incremental:
        preparation = prepare_components(stage, request['policy'], targets)
    else:
        preparation = prepare(
            stage,
            None,
            request['policy'],
            persist_settings=False,
            components=targets,
        )
    prepared = read(Path(preparation['manifest']))['records']
    expected = [row for row in rows if row['component'] in targets]
    if source_signature(prepared, request['policy']) != source_signature(
        expected, request['policy']
    ):
        raise ValueError('Initial OK set changed during private preparation')
    from apl_autotraining.nonchiprc.inference.worker import bootstrap

    result = (
        bootstrap(stage, components=targets)
        if incremental
        else bootstrap(stage)
    )
    updated = read(stage.production().registry_path)
    after = updated['models']
    if preserve_existing(before, after):
        atomic(stage.production().registry_path, updated)
    added = {
        unit['identity']['component']
        for key, unit in after.items()
        if key not in before and unit.get('active_version')
    }
    if added != set(targets) or any(
        unit['identity']['component'] not in targets
        for key, unit in after.items()
        if key not in before
    ):
        raise ValueError(
            'Initial training did not produce the complete expected component set'
        )
    if not incremental:
        atomic(Path(job['directory']) / 'queue_baseline.json', {})
    return stage, dict(
        result,
        model_groups=len(added),
        total_model_groups=len(after),
        skipped_model_groups=len(before),
        source_images=len(prepared),
    )


def fresh_stage(context, job):
    request = job['initial_request']
    private = Path(job['directory']) / 'r'
    raw = context.production().raw
    folders = dict(
        train_root='train',
        production_input_root='batches',
        normalized_input_root='normalized',
        ingestion_quarantine_root='quarantine',
        product_runs_root='product_runs',
        review_root='review',
        review_queue_root='q',
        model_root='models',
        calibration_root='calibration',
        inference_history_root='history',
    )
    for key, folder in folders.items():
        raw['paths'][key] = str(private / folder)
        (private / folder).mkdir(parents=True, exist_ok=True)
    raw['experiment_root'] = str(Path(job['directory']))
    raw['ng_monitor']['output_root'] = str(private / 'ng_monitor')
    raw['initialization'] = dict(
        kind='fresh_bootstrap',
        request_id=request['request_id'],
        initial_ok_source=request['initial_ok_source'],
        policy=request['policy'],
    )
    config = Path(job['directory']) / 'production.json'
    atomic(config, raw)
    stage = Context.__new__(Context)
    stage.root, stage.runtime, stage.state = (
        context.root,
        private,
        private / 'state',
    )
    stage.product, stage.config = context.product, config
    stage.settings = dict(
        context.settings,
        multi_product=False,
        source_mode='explicit_paths',
        initial_ok_source=request['initial_ok_source'],
        initial_ok_policy=request['policy'],
        aoi_source=str(context.source('aoi_source')),
        rs_source=str(context.source('rs_source')),
    )
    stage._sources_resolved = True
    return stage


def submit_or_run(context, **options):
    request = enqueue(context, **options)
    if options.get('dry_run') or request['status'] == 'SKIPPED':
        return request
    result = run_requests(context, [request])[0]
    from apl_autotraining.nonchiprc.training.update_requests import TERMINAL

    if result['status'] in TERMINAL - {'COMPLETED', 'SKIPPED'}:
        raise RuntimeError(
            'Initial training '
            + result['status']
            + ': '
            + str(result.get('error') or result['request'])
        )
    return result


def submit_all(context, selections, *, policy=None, dry_run=False):
    """Queue every selected product first, then optionally act as standalone owner."""
    requests = []
    for product, folder in selections:
        try:
            request = enqueue(
                context.for_product(product),
                initial_ok_source=folder,
                policy=policy,
                dry_run=dry_run,
            )
            print(
                f"{product}：補建 {len(request['expected_components'])} 個元件；"
                f"略過 {len(request.get('skipped_components',[]))} 個已有模型元件",
                flush=True,
            )
            requests.append(request)
        except Exception as exc:
            requests.append(
                dict(
                    product=product,
                    status='FAILED',
                    error=f'{type(exc).__name__}: {exc}',
                )
            )
    return requests if dry_run else run_requests(context, requests)


def run_requests(context, requests):
    from apl_autotraining.nonchiprc.training.update_requests import TERMINAL

    pending = [
        request
        for request in requests
        if request.get('request') and request['status'] not in TERMINAL
    ]
    if not pending:
        return requests
    # Only acquisition failure means a resident owner should handle this request.
    guard = singleton(context.state / 'update.process.lock')
    try:
        guard.__enter__()
    except LockBusy:
        return requests
    manager = None
    try:
        from apl_autotraining.nonchiprc.training.background_updates import (
            UpdateManager,
        )

        manager = UpdateManager(context)
        previous = {}
        while True:
            manager.poll()
            complete = True
            for request in pending:
                path = Path(request['request'])
                process_requests(
                    context, manager, request_id=request['request_id']
                )
                saved = read(path)
                status = (saved['status'], saved.get('waiting'))
                if status != previous.get(str(path)):
                    print(
                        request['product'],
                        'Initial training:',
                        saved['status'],
                        saved.get('waiting') or '',
                        '; receipt:',
                        path,
                        flush=True,
                    )
                    if saved.get('job'):
                        print(
                            'Training log:',
                            Path(saved['job']).parent / 'update.log',
                            flush=True,
                        )
                    previous[str(path)] = status
                request.update(saved)
                complete = complete and saved['status'] in TERMINAL
            if complete:
                return requests
            time.sleep(0.25)
    except BaseException:
        for request in pending:
            saved = read(Path(request['request']))
            if saved.get('status') not in TERMINAL:
                saved.update(
                    status='INTERRUPTED',
                    finished_at=now(),
                    error='Initial training operator stopped',
                )
                atomic(Path(request['request']), saved)
        raise
    finally:
        if manager is not None:
            manager.close()
        guard.__exit__(None, None, None)
