"""Frozen per-product updates and recoverable, batch-boundary generation publication."""

import copy
import csv
import math
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    Context,
    atomic,
    component_name,
    gpu_policy,
    inside,
    now,
    read,
    sha,
)
from apl_autotraining.nonchiprc.deployment.managed_process import ManagedProcess
from apl_autotraining.nonchiprc.registry.generation_boundary import (
    PublicationBusy,
)
from apl_autotraining.storage.snapshot_storage import (
    SnapshotCopier,
    private_copy,
    transient,
)


def registry_checksum(context):
    path = context.production().registry_path
    return sha(path) if path.is_file() else None


def rewrite(value, mappings):
    # Compile once per document, retaining the original longest-prefix order.
    pairs = [
        (
            str(source),
            str(target),
            Path(source).as_posix(),
            Path(target).as_posix(),
        )
        for source, target in sorted(
            mappings, key=lambda pair: len(str(pair[0])), reverse=True
        )
    ]

    def visit(item):
        if isinstance(item, str):
            for source, target, posix_source, posix_target in pairs:
                item = item.replace(source, target).replace(
                    posix_source, posix_target
                )
            return item
        if isinstance(item, list):
            return [visit(x) for x in item]
        if isinstance(item, dict):
            return {visit(k): visit(v) for k, v in item.items()}
        return item

    return visit(value)


def stable_copy(source, target):
    return private_copy(source, target)


def copy_tree(
    source, target, catalog=None, baseline=None, *, copier=None, role=None
):
    if not source.is_dir():
        return
    if catalog is not None:
        for relative, checksum in catalog.items():
            path = (baseline / relative).resolve()
            path.relative_to(baseline.resolve())
            if not path.is_relative_to(source.resolve()):
                continue
            if transient(path):
                continue
            if sha(path) != checksum:
                raise ValueError(
                    f'Read-only baseline changed since copy: {path}'
                )
            if copier:
                copier.transfer(path, target / path.relative_to(source), role)
            else:
                stable_copy(path, target / path.relative_to(source))
        return
    # Capture names before copying; new live inference files belong to a later cycle.
    paths = [p for p in source.rglob('*') if p.is_file() and not transient(p)]
    for path in paths:
        if copier:
            copier.transfer(path, target / path.relative_to(source), role)
        else:
            stable_copy(path, target / path.relative_to(source))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.review-' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction='ignore'
        )
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def snapshot(context, job):
    """All mutable update paths are private; live input images are read-only evidence."""
    directory = Path(job['directory'])
    original = context.production()
    raw = copy.deepcopy(original.raw)
    private = directory / 'r'
    fields = [
        'train_root',
        'review_root',
        'review_queue_root',
        'model_root',
        'calibration_root',
        'inference_history_root',
        'normalized_input_root',
        'ingestion_quarantine_root',
        'product_runs_root',
    ]
    folders = dict(
        train_root='train',
        review_root='review',
        review_queue_root='q',
        model_root='models',
        calibration_root='calibration',
        inference_history_root='inference_history',
        normalized_input_root='normalized_input',
        ingestion_quarantine_root='quarantine',
        product_runs_root='product_runs',
    )
    baseline_folders = dict(folders, review_queue_root='review_queue')
    mappings = []
    copier = SnapshotCopier(
        context.settings.get('background_update', {}).get(
            'snapshot_storage', 'copy'
        )
    )
    baseline = Path(
        context.settings.get('background_update', {}).get(
            'baseline_runtime_read_only'
        )
        or ''
    )
    can_use_baseline = (
        context.product == context.settings['product']
        and baseline.is_absolute()
        and raw.get('initialization', {}).get('kind') != 'fresh_bootstrap'
    )
    copied = {}
    for key in fields:
        active = getattr(original, key)
        target = private / folders[key]
        mappings.append((active, target))
        source = active
        if (
            key in {'train_root', 'review_root', 'calibration_root'}
            and can_use_baseline
        ):
            baseline_path = baseline / baseline_folders[key]
            mappings.append((baseline_path, target))
            if not active.exists() or not any(
                p.is_file() for p in active.rglob('*')
            ):
                source = baseline_path
        if key in {
            'train_root',
            'review_root',
            'review_queue_root',
            'model_root',
            'calibration_root',
        }:
            if source != active:
                catalog_path = (
                    context.root / 'reports/BASELINE_DATA_CATALOG.json'
                )
                if not catalog_path.is_file():
                    raise ValueError(
                        'Imported training/review baseline has no frozen data catalog'
                    )
                copy_tree(
                    source,
                    target,
                    read(catalog_path)['files'],
                    baseline,
                    copier=copier,
                    role=key,
                )
            else:
                copy_tree(source, target, copier=copier, role=key)
        target.mkdir(parents=True, exist_ok=True)
        raw['paths'][key] = str(target)
        copied[key] = target
    copy_finished = time.perf_counter()
    # Copied provenance may reference a different imported baseline root.
    if can_use_baseline:
        mappings.extend(
            (baseline / baseline_folders[k], private / folders[k])
            for k in fields
        )
    for root in copied.values():
        for path in root.rglob('*'):
            if not path.is_file():
                continue
            if path.suffix.lower() == '.json':
                atomic(path, rewrite(read(path), mappings))
            elif path.suffix.lower() in {'.csv', '.jsonl'}:
                value = path.read_text(encoding='utf-8-sig')
                path.write_text(
                    rewrite(value, mappings),
                    encoding='utf-8-sig'
                    if path.suffix.lower() == '.csv'
                    else 'utf-8',
                )
    rewrite_finished = time.perf_counter()
    raw['experiment_root'] = str(directory)
    raw['paths']['production_input_root'] = str(private / 'batches')
    (private / 'batches').mkdir(parents=True, exist_ok=True)
    raw['ng_monitor']['output_root'] = str(private / 'ng_monitor')
    config = directory / 'production.json'
    atomic(config, raw)
    # Queue manifests keep acquisition identity, but destinations always use THIS generation.
    for path in copied['review_queue_root'].rglob('*.csv'):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            columns = reader.fieldnames
        if not rows or 'review_ok_dir' not in columns:
            continue
        for row in rows:
            base = (
                copied['review_root']
                / component_name(row['product'])
                / component_name(row['component'])
                / component_name(row['review_cycle'])
            )
            row['review_ok_dir'] = str(base / 'OK' / row['production_date'])
            row['review_ng_dir'] = str(base / 'NG' / row['production_date'])
        write_csv(path, rows, columns)
    queue_baseline = {}
    for path in copied['review_queue_root'].rglob('*'):
        if path.is_file() and path.suffix.lower() not in {
            '.csv',
            '.json',
            '.jsonl',
        }:
            queue_baseline[
                path.relative_to(copied['review_queue_root']).as_posix()
            ] = sha(path)
    atomic(directory / 'queue_baseline.json', queue_baseline)
    previous = read(context.update_state_path)
    stage = Context.__new__(Context)
    stage.root, stage.runtime, stage.state = (
        context.root,
        private,
        private / 'state',
    )
    stage.product, stage.config = context.product, config
    stage.settings = dict(context.settings, multi_product=False)
    stage.state.mkdir(parents=True, exist_ok=True)
    if previous and previous.get('status') == 'COMPLETED':
        atomic(stage.update_state_path, previous)
    metrics = copier.report()
    metrics['phases_seconds'] = dict(
        copy=copy_finished - copier.started,
        rewrite_metadata=rewrite_finished - copy_finished,
        finalize_queue=time.perf_counter() - rewrite_finished,
    )
    atomic(directory / 'snapshot_metrics.json', metrics)
    from apl_autotraining.nonchiprc.registry.model_retention import (
        catalog_root,
        options,
    )

    if options(context)['enabled']:
        try:
            catalog_root(context.root, original.model_root)
            catalog_root(context.root, stage.production().model_root)
        except Exception as exc:
            atomic(
                directory / 'retention_catalog_error.json',
                dict(error=str(exc), at=now()),
            )
    return stage


def run_job(root, job_path):
    job = read(job_path)
    context = Context(root).for_product(job['product'])
    from apl_autotraining.nonchiprc.registry.candidate_control import for_job

    context = for_job(context, job)
    if job.get('selected_views'):
        context.settings = dict(context.settings, view=job['selected_views'])
    from apl_autotraining.nonchiprc.training.calibration_cleanup import (
        register,
        sweep,
    )

    cache_receipt = None
    try:
        try:
            cache_receipt = register(context, job)
        except OSError:
            # Without a durable cleanup receipt, do not leave a token cache.
            context.settings = dict(
                context.settings,
                calibration_runtime=dict(
                    context.settings.get('calibration_runtime') or {},
                    feature_cache_mb=0,
                ),
            )
        if (
            sha(context.config) != job['base_config_sha256']
            or registry_checksum(context) != job['base_registry_sha256']
        ):
            raise RuntimeError('Active generation changed before snapshot')
        from apl_autotraining.nonchiprc.inference.runtime_progress import (
            emit_progress,
        )

        if job.get('validation_only_resume'):
            emit_progress(
                '接續更新驗證',
                detail='沿用已完成的訓練與校準結果，只接續最後驗證與發布',
            )
        else:
            emit_progress(
                '準備更新資料', detail='建立私人工作副本，固定本輪RS與模型版本'
            )
        if job.get('validation_only_resume'):
            from apl_autotraining.nonchiprc.training.sample_recovery import (
                resume_completed,
            )

            stage, result = resume_completed(context, job)
        elif job.get('kind') == 'bootstrap':
            from apl_autotraining.nonchiprc.training.bootstrap_requests import (
                run_initial_job,
            )

            stage, result = run_initial_job(context, job)
        else:
            stage = snapshot(context, job)
            frozen_path = Path(
                job.get(
                    'frozen_rows_path',
                    str(Path(job['directory']) / 'frozen_rows.json'),
                )
            )
            if (
                job.get('frozen_rows_sha256')
                and sha(frozen_path) != job['frozen_rows_sha256']
            ):
                raise ValueError('Frozen update RS evidence changed')
            frozen = read(frozen_path)
            from apl_autotraining.nonchiprc.inference.worker import update_once

            if job.get('kind') == 'rs_feedback':
                from apl_autotraining.nonchiprc.review.rs_feedback import (
                    run_chain,
                )

                result = run_chain(stage, job, frozen)
            else:
                result = update_once(
                    stage,
                    review_date=job.get('review_date'),
                    frozen_rows=(frozen['labels'], frozen['pending']),
                )
        if result['status'] in {'NO_NEW_LABELS', 'NO_CONFIRMED_LABELS'}:
            job.update(status='SKIPPED', result=result, finished_at=now())
        else:
            emit_progress('驗證模型與Threshold', detail='完成後才允許發布')
            validation = validate_generation(stage.production(), job['product'])
            from apl_autotraining.nonchiprc.registry.model_retention import (
                catalog_root,
                options,
            )

            if options(context)['enabled']:
                try:
                    catalog_root(context.root, stage.production().model_root)
                except Exception as exc:
                    job['retention_catalog_error'] = str(exc)
            if job.get('deadline') and time.time() >= job['deadline']:
                raise RuntimeError(
                    'Update validation finished after the configured window'
                )
            job.update(
                status='READY',
                result=result,
                stage_config=str(stage.config),
                validation=validation,
                finished_at=now(),
                finished_unix=time.time(),
            )
        atomic(job_path, job)
    except BaseException as exc:
        from apl_autotraining.nonchiprc.deployment.recovery import interrupted

        job.update(
            status='FAILED',
            error=f'{type(exc).__name__}: {exc}',
            finished_at=now(),
            recoverable=bool(job.get('recovery_schema') and interrupted(exc)),
        )
        atomic(job_path, job)
        raise
    finally:
        if cache_receipt:
            sweep(context, only=cache_receipt)


def validate_generation(production, product):
    from apl_autotraining.nonchiprc.registry.production_registry import (
        load_registry,
        read_bicov_manifest,
    )

    registry = load_registry(production.registry_path)
    found = 0
    artifacts = {}
    for unit in registry['models'].values():
        if unit['identity']['product'] != product:
            raise ValueError('Candidate registry contains another product')
        active = next(
            (
                v
                for v in unit.get('versions', [])
                if v['version_id'] == unit.get('active_version')
            ),
            None,
        )
        if active is None:
            raise ValueError('Candidate lost an active model')
        threshold = active.get('deployment_threshold')
        if threshold is not None and not math.isfinite(float(threshold)):
            raise ValueError('Nonfinite deployment threshold')
        path = (production.model_root / active['model_path']).resolve()
        path.relative_to(production.model_root.resolve())
        if unit['backend'] != 'patchcore':
            read_bicov_manifest(path)
        elif not path.is_file():
            raise FileNotFoundError(path)
        if active.get('model_sha256') and sha(path) != active['model_sha256']:
            raise ValueError(
                'Published artifact checksum differs from registry'
            )
        stat = path.stat()
        artifacts[str(path)] = dict(
            size=stat.st_size, mtime_ns=stat.st_mtime_ns
        )
        found += 1
    if not found:
        raise ValueError('Empty candidate registry')
    validation = dict(
        registry_sha256=sha(production.registry_path), artifacts=artifacts
    )
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        audit_active_known_ng,
        enabled,
        require_known_ng_pass,
    )

    if enabled(production):
        evidence = audit_active_known_ng(production, product, save=True)
        require_known_ng_pass(evidence)
        validation['known_ng'] = evidence
    return validation


def verify_validation_receipt(production, validation):
    if sha(production.registry_path) != validation['registry_sha256']:
        raise ValueError('Validated registry changed before publication')
    for name, record in validation['artifacts'].items():
        path = Path(name).resolve()
        path.relative_to(production.model_root.resolve())
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            record['size'],
            record['mtime_ns'],
        ):
            raise ValueError('Validated model changed before publication')
    from apl_autotraining.nonchiprc.review.confirmed_ng_feedback import (
        audit_active_known_ng,
        enabled,
        require_known_ng_pass,
    )

    if enabled(production):
        current = audit_active_known_ng(production, production.product)
        require_known_ng_pass(current)
        if 'known_ng' in validation and current != validation['known_ng']:
            raise ValueError(
                'Known NG evidence changed after generation validation'
            )


def merge_queue(context, job, stage_raw):
    from apl_autotraining.nonchiprc.review.review_sampler import (
        append_csv,
        identity_key,
    )

    active = context.production()
    staged = Path(stage_raw['paths']['review_queue_root'])
    live = active.review_queue_root
    live.mkdir(parents=True, exist_ok=True)
    mappings = [(staged, live)]
    for path in staged.rglob('*.csv'):
        destination = live / path.relative_to(staged)
        if path.name == 'sampling_history.csv':

            def rows(p):
                if not p.exists():
                    return []
                with p.open(encoding='utf-8-sig', newline='') as stream:
                    return list(csv.DictReader(stream))

            known = {identity_key(row) for row in rows(destination)}
            additions = []
            for row in rows(path):
                row = rewrite(row, mappings)
                if identity_key(row) not in known:
                    known.add(identity_key(row))
                    additions.append(row)
            append_csv(destination, additions)
        elif not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                rewrite(path.read_text(encoding='utf-8-sig'), mappings),
                encoding='utf-8-sig',
            )
    baseline = read(Path(job['directory']) / 'queue_baseline.json', {})
    for relative, checksum in baseline.items():
        if (staged / relative).exists():
            continue
        source = (live / relative).resolve()
        source.relative_to(live.resolve())
        if source.exists():
            if sha(source) != checksum:
                raise ValueError('Live queue changed since update snapshot')
            target = inside(
                context.root,
                Path(job['directory']) / 'consumed_queue' / relative,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)


def publish(context, job_path):
    from apl_autotraining.nonchiprc.registry.generation_boundary import (
        publishing,
    )

    if read(job_path)['status'] not in {'READY', 'PUBLISHING'}:
        return read(job_path)
    from apl_autotraining.nonchiprc.registry.candidate_control import for_job

    context = for_job(context, read(job_path))
    with publishing(context, job_path):
        return _publish(context, job_path)


def _publish(context, job_path):
    job = read(job_path)
    if job['status'] not in {'READY', 'PUBLISHING'}:
        return job
    stage_raw = read(Path(job['stage_config']))
    if 'publish_config' not in job:
        if (
            sha(context.config) != job['base_config_sha256']
            or registry_checksum(context) != job['base_registry_sha256']
        ):
            raise RuntimeError(
                'Publication conflict: active generation changed during update'
            )
        from apl_autotraining.nonchiprc.inference.production_config import (
            load_production_config,
        )

        candidate = load_production_config(Path(job['stage_config']))
        if job.get('validation'):
            verify_validation_receipt(candidate, job['validation'])
        else:
            validate_generation(candidate, context.product)
        published = read(context.config)
        # Fast generation switch: persistent inference input/queue/monitor locations stay live.
        for key in [
            'model_root',
            'train_root',
            'review_root',
            'calibration_root',
        ]:
            published['paths'][key] = stage_raw['paths'][key]
        if job.get('kind') == 'bootstrap' and 'initialization' in stage_raw:
            published['initialization'] = stage_raw['initialization']
        job.update(status='PUBLISHING', publish_config=published)
        atomic(job_path, job)
    current = read(context.config)
    if current != job['publish_config']:
        if sha(context.config) != job['base_config_sha256']:
            raise RuntimeError(
                'Publication recovery conflicts with an external configuration change'
            )
        atomic(context.config, job['publish_config'])
    if job.get('kind') != 'activation':
        merge_queue(context, job, stage_raw)
    result = dict(
        job['result'],
        status='COMPLETED',
        cutoff=job['cutoff'],
        job=str(job_path),
        published_at=now(),
    )
    state_path = context.update_state_path
    if job.get('kind') == 'bootstrap':
        state_path = (
            context.state / 'bootstrap.json'
            if context.product == context.settings['product']
            else context.state / 'bootstrap' / (context.product + '.json')
        )
    if job.get('kind') != 'activation':
        atomic(state_path, result)
    if job.get('frozen_rows_path') and job.get('kind') != 'bootstrap':
        from apl_autotraining.nonchiprc.review.rs_feedback import (
            commit_publication,
        )

        commit_publication(context, job, publishing=True)
    if context.settings.get('multi_product'):
        context.queue.wake_waiting_models(context.product)
    if job.get('candidate_mode'):
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            completed,
        )

        completed(context, job)
        job.update(
            status='CANDIDATE_READY',
            candidate_ready_at=now(),
            published_at=now(),
        )
    else:
        job.update(status='PUBLISHED', published_at=now())
    atomic(job_path, job)
    return job


class UpdateManager:

    def __init__(self, context):
        self.context = context
        self.processes = {}
        self.timers = {}
        self.retry_after = {}
        self.blocked_products = set()
        self.root = context.runtime / 'background_updates'
        self.root.mkdir(parents=True, exist_ok=True)
        from apl_autotraining.nonchiprc.training.update_job_index import (
            UpdateJobIndex,
        )

        self.index = UpdateJobIndex(context, self.root)
        getattr(context, '_owner', context)._update_job_index = self.index

    def start(
        self,
        product,
        *,
        review_date=None,
        window=None,
        deadline=None,
        feedback_plan=None,
    ):
        context = self.context.for_product(product)
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            working,
        )

        context = working(context)
        if not context.settings.get('background_update', {}).get(
            'enabled', True
        ):
            return dict(status='UPDATES_DISABLED', product=product)
        for path, old in self.index.jobs(active_only=True):
            if self._active(old):
                return dict(
                    status='ALREADY_RUNNING'
                    if old['product'] == product
                    else 'BACKGROUND_BUSY',
                    product=product,
                    job=str(path),
                )
        from apl_autotraining.nonchiprc.inference.worker import confirmed_rows

        cutoff = feedback_plan['cutoff'] if feedback_plan else now()
        labels, pending = (
            (feedback_plan['labels'], feedback_plan['pending'])
            if feedback_plan
            else confirmed_rows(context, cutoff=cutoff)
        )
        memory_limit = int(
            context.settings.get('background_memory_limit_mb', 8192)
        )
        if labels and memory_limit:
            from apl_autotraining.nonchiprc.inference.memory_budget import (
                available_bytes,
            )

            reserve = int(
                context.settings.get('system_memory_reserve_mb', 4096)
            )
            if available_bytes() < (memory_limit + reserve) * 1024 * 1024:
                self.retry_after[product] = time.time() + 30
                admission = dict(
                    status='DEFERRED_MEMORY',
                    product=product,
                    at=now(),
                    required_available_mb=memory_limit + reserve,
                    available_mb=int(available_bytes() / 1024**2),
                )
                atomic(
                    context.state
                    / 'update_admission'
                    / (component_name(product) + '.json'),
                    admission,
                )
                return admission
        identifier = uuid.uuid4().hex
        directory = self.root / identifier
        directory.mkdir()
        job = dict(
            id=identifier,
            directory=str(directory),
            product=product,
            status='PREPARING',
            cutoff=cutoff,
            review_date=review_date,
            window=window,
            deadline=deadline,
            recovery_schema=1,
            recovery_attempts=0,
            queued_unix=time.time(),
            base_config_sha256=sha(context.config),
            base_registry_sha256=sha(context.production().registry_path)
            if context.production().registry_path.exists()
            else None,
        )
        from apl_autotraining.nonchiprc.inference.light_policy import selected

        job['selected_views'] = list(selected(context.settings))
        path = directory / 'job.json'
        frozen = dict(labels=labels, pending=pending)
        if feedback_plan:
            if (
                feedback_plan['product'] != product
                or review_date != feedback_plan['dates'][-1]
            ):
                raise ValueError('RS feedback plan identity mismatch')
            frozen['feedback_plan'] = {
                key: value
                for key, value in feedback_plan.items()
                if key not in {'labels', 'pending'}
            }
            job.update(
                kind='rs_feedback',
                feedback_dates=feedback_plan['dates'],
                feedback_fingerprint=feedback_plan['fingerprint'],
            )
        if feedback_plan:
            from apl_autotraining.nonchiprc.review.rs_feedback import item_id

            fresh = {row['item_id'] for row in feedback_plan['items']}
            job['feedback_components'] = sorted(
                {row['component'] for row in labels if item_id(row) in fresh}
            )
        else:
            from apl_autotraining.nonchiprc.registry.model_retention import (
                options as retention_options,
            )

            if retention_options(context)['enabled']:
                from apl_autotraining.nonchiprc.review.rs_feedback import (
                    FeedbackLedger,
                    item_id,
                )

                consumed = FeedbackLedger(context).consumed(product)
                job['feedback_components'] = sorted(
                    {
                        row['component']
                        for row in labels
                        if item_id(row) not in consumed
                        and (
                            not review_date or row['review_date'] <= review_date
                        )
                    }
                )
            else:
                job['feedback_components'] = []
        job.update(
            candidate_mode=True,
            base_config_path=str(context.config),
            job_path=str(path),
        )
        job['base_model_root'] = str(context.production().model_root)
        atomic(directory / 'frozen_rows.json', frozen)
        job.update(
            frozen_rows_path=str(directory / 'frozen_rows.json'),
            frozen_rows_sha256=sha(directory / 'frozen_rows.json'),
        )
        if not labels or not job['base_registry_sha256']:
            job.update(
                status='SKIPPED', result=dict(status='NO_CONFIRMED_LABELS')
            )
            atomic(path, job)
            return dict(
                status='NO_CONFIRMED_LABELS', product=product, job=str(path)
            )
        atomic(path, job)
        return self._launch(context, path, deadline)

    def start_bootstrap(self, request):
        context = self.context.for_product(request['product'])
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            working,
        )

        if read(context.production().registry_path, {}).get('models'):
            context = working(context)
        for path, old in self.index.jobs(active_only=True):
            if self._active(old):
                return dict(
                    status='BACKGROUND_BUSY',
                    product=context.product,
                    job=str(path),
                )
        from apl_autotraining.nonchiprc.training.bootstrap_requests import (
            missing_components,
        )

        components = missing_components(context, request['expected_components'])
        if not components:
            return dict(status='NO_NEW_COMPONENTS', product=context.product)
        memory_limit = int(
            context.settings.get('background_memory_limit_mb', 8192)
        )
        reserve = int(context.settings.get('system_memory_reserve_mb', 4096))
        if memory_limit:
            from apl_autotraining.nonchiprc.inference.memory_budget import (
                available_bytes,
            )

            if available_bytes() < (memory_limit + reserve) * 1024 * 1024:
                return dict(
                    status='DEFERRED_MEMORY',
                    product=context.product,
                    required_available_mb=memory_limit + reserve,
                    available_mb=int(available_bytes() / 1024**2),
                )
        identifier = uuid.uuid4().hex
        directory = self.root / identifier
        directory.mkdir()
        job = dict(
            id=identifier,
            directory=str(directory),
            kind='bootstrap',
            product=context.product,
            status='PREPARING',
            cutoff=now(),
            deadline=None,
            recovery_schema=1,
            recovery_attempts=0,
            window='bootstrap-request:' + request['request_id'],
            initial_request=request,
            training_components=components,
            incremental=bool(
                read(context.production().registry_path, {}).get('models')
            ),
            base_config_sha256=sha(context.config),
            base_registry_sha256=registry_checksum(context),
        )
        from apl_autotraining.nonchiprc.inference.light_policy import selected

        job['selected_views'] = request.get(
            'selected_views', list(selected(context.settings))
        )
        path = directory / 'job.json'
        if getattr(context, '_candidate_working', False):
            job.update(
                candidate_mode=True,
                base_config_path=str(context.config),
                job_path=str(path),
            )
        atomic(path, job)
        return self._launch(context, path, None)

    def _launch(self, context, path, deadline):
        job = read(path)
        self.index.refresh(path)
        directory = Path(job['directory'])
        product = context.product
        memory_limit = int(
            context.settings.get('background_memory_limit_mb', 8192)
        )
        env = dict(
            layout.child_environment(self.context.root),
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUTF8='1',
            PYTHONIOENCODING='utf-8',
            KS_GPU_SCHEDULER_DIR=str(self.context.runtime / 'gpu_scheduler'),
            KS_WORKLOAD_ROLE='background',
            KS_GPU_POLICY=gpu_policy(context.settings),
            KS_BACKGROUND_MAX_QUEUE_SECONDS=str(
                context.settings.get('background_max_queue_seconds', 1)
            ),
            KS_UPDATE_DEADLINE=str(deadline or 0),
        )
        try:
            process = ManagedProcess(
                [
                    sys.executable,
                    '-B',
                    '-u',
                    '-X',
                    'utf8',
                    '-m',
                    'apl_autotraining.nonchiprc.training.update_host',
                    '--root',
                    str(self.context.root),
                    '--job',
                    str(path),
                ],
                cwd=self.context.root,
                env=env,
                log=directory / 'update.log',
                memory_limit_mb=memory_limit,
            )
            self.processes[str(path)] = process
            if deadline:
                timer = threading.Timer(
                    max(0, deadline - time.time()),
                    self._expire,
                    args=(path, process),
                )
                timer.daemon = True
                self.timers[str(path)] = timer
                timer.start()
        except BaseException as exc:
            job.update(status='FAILED', error=str(exc))
            atomic(path, job)
            raise
        # Child owns later status changes; parent must not race by overwriting its job.
        atomic(
            context.state
            / 'update_admission'
            / (component_name(product) + '.json'),
            dict(status='STARTED', product=product, at=now(), job=str(path)),
        )
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        notify(self.context, 'update_job', job)
        return dict(status='STARTED', product=product, job=str(path))

    def _expire(self, path, process):
        if process.poll() is not None:
            return
        process.stop()  # Also stop training grandchildren even while main inference is busy.
        job = read(path)
        if (
            job.get('status') == 'READY'
            and job.get('finished_unix', float('inf')) <= job['deadline']
        ):
            return
        job.update(
            status='EXPIRED',
            error='Update deadline reached; prior active version retained',
        )
        atomic(path, job)

    def schedule(self):
        clock = datetime.now(TAIPEI)
        hour, minute = map(int, self.context.settings['update_time'].split(':'))
        start = clock.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if clock < start:
            start -= timedelta(days=1)
        window = start.isoformat()
        deadline = (
            start
            + timedelta(
                minutes=int(self.context.settings['update_window_minutes'])
            )
        ).timestamp()
        products = set(self.context.settings.get('products', {})) | set(
            self.context.queue.products()
        )
        active = {
            job['product'] for p, job in self.index.jobs(active_only=True)
        }
        if active:
            return (
                []
            )  # One background trainer avoids multiple resident training DINOs.
        for product in sorted(products):
            if self.retry_after.get(product, 0) > time.time():
                continue
            if not self.index.has_window(window, product):
                return [self.start(product, window=window, deadline=deadline)]
        return []

    @staticmethod
    def _active(job):
        return job['status'] in {
            'PREPARING',
            'RUNNING',
            'READY',
            'PUBLISHING',
        } or (
            job['status'] in {'INTERRUPTED', 'FAILED'}
            and job.get('recoverable')
        )

    def _recover(self, path, job):
        """Retry a frozen update in a fresh private generation, keeping the request ID."""
        if not job.get('recovery_schema') or not job.get('recoverable'):
            return None
        if self.processes or time.time() < job.get('recovery_retry_at', 0):
            return None
        if any(
            other != path
            and job['status'] in {'PREPARING', 'RUNNING', 'READY', 'PUBLISHING'}
            for other, job in self.index.jobs(active_only=True)
        ):
            return None
        context = self.context.for_product(job['product'])
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            for_job,
        )

        context = for_job(context, job)
        if job.get('deadline') and time.time() >= job['deadline']:
            job.update(
                status='EXPIRED',
                recoverable=False,
                error='Interrupted update exceeded its original window; active model retained',
            )
            atomic(path, job)
            return dict(
                status='UPDATE_RECOVERY_WINDOW_EXPIRED', product=job['product']
            )
        try:
            if int(job.get('recovery_attempts', 0)) >= 3:
                raise ValueError('Automatic update recovery limit reached')
            if (
                sha(context.config) != job['base_config_sha256']
                or registry_checksum(context) != job['base_registry_sha256']
            ):
                raise ValueError(
                    'Active update base changed; automatic recovery blocked'
                )
            if job.get('kind') != 'bootstrap':
                frozen_path = inside(self.context.root, job['frozen_rows_path'])
                if sha(frozen_path) != job['frozen_rows_sha256']:
                    raise ValueError('Frozen update RS evidence changed')
            memory_limit = int(
                context.settings.get('background_memory_limit_mb', 8192)
            )
            if memory_limit:
                from apl_autotraining.nonchiprc.inference.memory_budget import (
                    available_bytes,
                )

                reserve = int(
                    context.settings.get('system_memory_reserve_mb', 4096)
                )
                if available_bytes() < (memory_limit + reserve) * 1024**2:
                    job.update(
                        recovery_retry_at=time.time() + 30,
                        recovery_waiting='DEFERRED_MEMORY',
                    )
                    atomic(path, job)
                    return None
            number = int(job.get('recovery_attempts', 0)) + 1
            history = job.get('recovery_history', []) + [
                dict(
                    directory=job['directory'],
                    status=job['status'],
                    error=job.get('error'),
                    at=now(),
                )
            ]
            directory = (
                inside(context.root, job['directory'])
                if job.get('validation_only_resume')
                else path.parent / ('r' + str(number).zfill(2))
            )
            directory.mkdir(exist_ok=True)
            job.update(
                status='PREPARING',
                directory=str(directory),
                recovery_attempts=number,
                recovery_history=history,
                recoverable=False,
                recovered_at=now(),
            )
            job.pop('error', None)
            atomic(path, job)
            result = self._launch(context, path, job.get('deadline'))
            return dict(
                result, status='UPDATE_RECOVERY_STARTED', attempt=number
            )
        except Exception as exc:
            job.update(
                status='INTERRUPTED', recoverable=False, recovery_error=str(exc)
            )
            atomic(path, job)
            return dict(
                status='UPDATE_RECOVERY_BLOCKED',
                product=job['product'],
                error=str(exc),
            )

    def poll(self, *, publish=True):
        outcomes = []
        from apl_autotraining.nonchiprc.training.calibration_cleanup import (
            sweep,
        )

        active = [
            read(Path(path)).get('directory')
            for path, process in self.processes.items()
            if process.poll() is None
        ]
        sweep(self.context, active=[path for path in active if path])
        if publish:
            from apl_autotraining.nonchiprc.training.sample_recovery import (
                offer_resume,
            )

            outcomes.extend(offer_resume(self))
        self.blocked_products = set()
        jobs = dict(self.index.jobs(active_only=True))
        # A child may have just written a terminal receipt; still reap its
        # process even though it has already left the active SQL index.
        for name in self.processes:
            path = Path(name)
            jobs[path] = read(path)
        for path, job in sorted(jobs.items()):
            from apl_autotraining.nonchiprc.deployment.runtime_console import (
                notify,
            )

            notify(self.context, 'update_job', job)
            process = self.processes.get(str(path))
            if process is not None and process.poll() is None:
                if job.get('deadline') and time.time() >= job['deadline']:
                    self._expire(path, process)
                    job = read(path)
                    outcomes.append(
                        dict(status=job['status'], product=job['product'])
                    )
                else:
                    continue
            if process is not None:
                code = process.poll()
                process.close()
                del self.processes[str(path)]
                timer = self.timers.pop(str(path), None)
                if timer:
                    timer.cancel()
                job = read(path)
                if job['status'] in {'PREPARING', 'RUNNING'}:
                    job.update(
                        status='INTERRUPTED',
                        recoverable=bool(job.get('recovery_schema')),
                        error=f'Update process exited {code} without a completion receipt',
                    )
                    atomic(path, job)
            elif job['status'] in {'PREPARING', 'RUNNING'}:
                job.update(
                    status='INTERRUPTED',
                    recoverable=bool(job.get('recovery_schema')),
                    error='Update owner exited; active generation was not replaced',
                )
                atomic(path, job)
            if (
                publish
                and job['status'] in {'INTERRUPTED', 'FAILED'}
                and job.get('recoverable')
            ):
                recovery = self._recover(path, job)
                if recovery:
                    outcomes.append(recovery)
                continue
            if publish and job['status'] in {'READY', 'PUBLISHING'}:
                try:
                    result = globals()['publish'](
                        self.context.for_product(job['product']), path
                    )
                    notify(self.context, 'update_job', result)
                    outcomes.append(
                        dict(
                            status=result['status'],
                            product=job['product'],
                            job=str(path),
                        )
                    )
                except PublicationBusy:
                    outcomes.append(
                        dict(
                            status='WAITING_BATCH_BOUNDARY',
                            product=job['product'],
                            job=str(path),
                        )
                    )
                except Exception as exc:
                    failed = read(path)
                    if failed['status'] == 'PUBLISHING':
                        self.blocked_products.add(job['product'])
                        failed['publication_error'] = str(exc)
                    else:
                        failed.update(
                            status='PUBLICATION_REJECTED', error=str(exc)
                        )
                    atomic(path, failed)
                    notify(self.context, 'update_job', failed)
                    outcomes.append(
                        dict(
                            status=failed['status'],
                            product=job['product'],
                            error=str(exc),
                        )
                    )
        return outcomes

    def close(self):
        self.index.close()
        for timer in self.timers.values():
            timer.cancel()
        self.timers.clear()
        for path, process in list(self.processes.items()):
            process.stop()
            job = read(Path(path))
            if job['status'] in {'PREPARING', 'RUNNING'}:
                job.update(
                    status='INTERRUPTED',
                    recoverable=bool(job.get('recovery_schema')),
                    error='Update owner stopped; active generation retained',
                )
                atomic(Path(path), job)
        self.processes.clear()
