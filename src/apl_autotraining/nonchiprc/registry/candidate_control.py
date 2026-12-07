"""Daily candidate continuation and operator approval; model acceptance is unchanged."""

import copy
import shutil
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    atomic,
    component_name,
    inside,
    now,
    read,
    sha,
    singleton,
)


def options(settings):
    value = dict(mode='daily', time='00:30', publication='manual')
    value.update(settings.get('candidate_updates', {}))
    if value['mode'] not in {'daily', 'on_rs', 'disabled'}:
        raise ValueError(
            'candidate_updates.mode must be daily, on_rs or disabled'
        )
    if value['publication'] != 'manual':
        raise ValueError('v12 candidate publication requires manual approval')
    datetime.strptime(value['time'], '%H:%M')
    return value


def description(settings):
    value = options(settings)
    return (
        '每天 ' + value['time'] + ' 更新候選'
        if value['mode'] == 'daily'
        else '有新有效RS時更新候選'
        if value['mode'] == 'on_rs'
        else '自動候選更新已停用'
    )


def clone(context, config):
    child = copy.copy(context)
    child.config = Path(config)
    child._candidate_working = True
    child.for_product = (
        lambda product: child
        if product == child.product
        else context.for_product(product)
    )
    return child


def repair_moved_root(context, path):
    """Repair only v12's misplaced relative root; leave valid candidates intact.

    A relative experiment_root copied from the live config changes meaning when
    moved into state/candidate_configs. Model/threshold changes in that candidate
    must survive: never rebuild it from today's live model configuration.
    """
    if getattr(context, '_candidate_working', False):
        return
    path = Path(path)
    expected = (
        context.state
        / 'candidate_configs'
        / (component_name(context.product) + '.json')
    )
    if path.resolve() != expected.resolve() or not path.is_file():
        return
    raw = read(path)
    value = raw.get('experiment_root')
    if not value or Path(value).is_absolute():
        return
    # Loading the live configuration also establishes its normal engine imports.
    live = context.production()
    from apl_autotraining.nonchiprc.inference.production_config import (
        load_production_config,
    )

    try:
        load_production_config(path)
        return  # A valid relative root may belong to an in-flight job: keep its hash.
    except ValueError as exc:
        if not str(exc).startswith('output escapes experiment_root:'):
            raise
        original_error = exc
    if value != live.raw.get('experiment_root'):
        raise original_error  # Do not guess the scope of a custom/corrupt config.
    source = Path(value)
    correct = (
        source if source.is_absolute() else context.config.parent / source
    ).resolve()
    repaired = copy.deepcopy(raw)
    repaired['experiment_root'] = str(correct)
    probe = path.with_name('.rootcheck-' + uuid.uuid4().hex + '.json')
    try:
        atomic(probe, repaired)
        checked = load_production_config(
            probe
        )  # Keep all existing isolation/NG checks.
        if checked.product != context.product:
            raise ValueError('Candidate product changed during root repair')
        backup = context.state / 'candidate_path_backups' / path.name
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        atomic(path, repaired)
        atomic(
            context.state / 'candidate_path_repairs' / path.name,
            dict(
                product=context.product,
                at=now(),
                config=str(path),
                backup=str(backup),
                before=value,
                after=str(correct),
                changed_fields=['experiment_root'],
            ),
        )
    finally:
        probe.unlink(missing_ok=True)
    ui = getattr(getattr(context, '_owner', context), '_status_console', None)
    if ui:
        ui.emit(
            '候選路徑修復',
            f'{context.product}：已接續原候選設定並修正根目錄；模型與Threshold不變',
        )


def working(context, *, create=True):
    if getattr(context, '_candidate_working', False):
        return context
    path = (
        context.state
        / 'candidate_configs'
        / (component_name(context.product) + '.json')
    )
    if not path.exists():
        if not create:
            return context
        raw = copy.deepcopy(context.production().raw)
        # Persist absolute paths: this config is no longer beside config/production_ks.json.
        for key, value in raw['paths'].items():
            source = Path(value)
            raw['paths'][key] = str(
                source
                if source.is_absolute()
                else (context.config.parent / source).resolve()
            )
        if raw.get('experiment_root'):
            source = Path(raw['experiment_root'])
            raw['experiment_root'] = str(
                (
                    source
                    if source.is_absolute()
                    else context.config.parent / source
                ).resolve()
            )
        monitor = raw.get('ng_monitor', {})
        if monitor.get('output_root'):
            source = Path(monitor['output_root'])
            monitor['output_root'] = str(
                source
                if source.is_absolute()
                else (context.config.parent / source).resolve()
            )
        atomic(path, raw)
    else:
        repair_moved_root(context, path)
    return clone(context, path)


def for_job(context, job):
    if job.get('candidate_mode'):
        path = inside(context.root, job['base_config_path'])
        repair_moved_root(context, path)
        return clone(context, path)
    return context


def versions(production):
    result = {}
    for unit in read(production.registry_path, {}).get('models', {}).values():
        version = next(
            (
                v
                for v in unit.get('versions', [])
                if v['version_id'] == unit.get('active_version')
            ),
            None,
        )
        if version is None:
            continue
        result[unit['identity']['component']] = dict(
            backend=unit['backend'],
            version=version['version_id'],
            weight=version.get('model_sha256') or version['version_id'],
            threshold=version.get('deployment_threshold'),
        )
    return result


def differences(live, candidate):
    before, after = versions(live), versions(candidate)
    rows = []
    for component, new in sorted(after.items()):
        old = before.get(component)
        if old == new:
            continue
        weight_change = old is None or any(
            old[k] != new[k] for k in ['backend', 'version', 'weight']
        )
        rows.append(
            dict(
                component=component,
                kind='模型與門檻' if weight_change else '僅門檻',
                before=old,
                after=new,
            )
        )
    return rows


def completed(context, job):
    # Called while holding the generation boundary, after the candidate config/RS ledger commit.
    receipt = dict(
        product=context.product,
        job=job['id'],
        job_path=str(Path(job['directory']).parents[0] / 'job.json'),
        config=job['stage_config'],
        validation=job['validation'],
        ready_at=now(),
    )
    # Recovery stages live under the original job directory; store the canonical path explicitly.
    receipt['job_path'] = job.get('job_path', receipt['job_path'])
    atomic(
        context.state
        / 'candidate_heads'
        / (component_name(context.product) + '.json'),
        receipt,
    )


def list_candidates(context):
    from apl_autotraining.nonchiprc.inference.production_config import (
        load_production_config,
    )

    result = []
    for path in sorted((context.state / 'candidate_heads').glob('*.json')):
        row = read(path)
        product = row['product']
        live = context.for_product(product)
        candidate = load_production_config(inside(context.root, row['config']))
        changes = differences(live.production(), candidate)
        if changes:
            result.append(dict(row, changes=changes))
    return result


def submit(context, selections):
    """Pin exactly the versions shown to the operator, even if tomorrow creates another head."""
    identifiers = []
    with singleton(context.state / 'approval_enqueue.lock'):
        from apl_autotraining.nonchiprc.training.update_job_index import (
            request_index,
        )

        existing = [
            r
            for _, r in request_index(
                context, context.state / 'activation_requests'
            ).jobs(active_only=True)
        ]
        for row in selections:
            config = inside(context.root, row['config'])
            current = read(
                context.state
                / 'candidate_heads'
                / (component_name(row['product']) + '.json'),
                {},
            )
            if current.get('job') != row['job']:
                raise ValueError(
                    '候選已更新，請重新整理清單後再核准：' + row['product']
                )
            duplicate = next(
                (
                    r
                    for r in existing
                    if r.get('status') in {'QUEUED', 'STARTED'}
                    and r['product'] == row['product']
                    and r.get('config') == str(config)
                ),
                None,
            )
            if duplicate:
                identifiers.append(duplicate['id'])
                continue
            identifier = uuid.uuid4().hex
            receipt = dict(
                id=identifier,
                status='QUEUED',
                product=row['product'],
                candidate=row,
                config=str(config),
                validation=row['validation'],
                created_at=now(),
                created_ns=time.time_ns(),
            )
            atomic(
                context.state / 'activation_requests' / (identifier + '.json'),
                receipt,
            )
            existing.append(receipt)
            identifiers.append(identifier)
    return identifiers


def process_approvals(context, manager):
    outcomes = []
    from apl_autotraining.nonchiprc.training.update_job_index import (
        request_index,
    )

    pending = request_index(
        context, context.state / 'activation_requests'
    ).jobs(active_only=True)
    for path, request in sorted(
        pending, key=lambda pair: (pair[1].get('created_ns', 0), pair[0].name)
    ):
        if request['status'] not in {'QUEUED', 'STARTED'}:
            continue
        if request.get('job'):
            job = read(request['job'])
            if job['status'] == 'PUBLISHED':
                request.update(status='COMPLETED', finished_at=now())
                atomic(path, request)
            elif job['status'] in {
                'PUBLICATION_REJECTED',
                'FAILED',
                'INTERRUPTED',
            }:
                request.update(status='FAILED', error=job.get('error'))
                atomic(path, request)
            continue
        # One durable activation at a time; pending trainer computation remains independent.
        if manager.index.jobs(status=['READY', 'PUBLISHING']):
            break
        live = context.for_product(request['product'])
        identifier = 'enable-' + request['id']
        directory = manager.root / identifier
        directory.mkdir(exist_ok=True)
        job = dict(
            id=identifier,
            directory=str(directory),
            kind='activation',
            product=live.product,
            status='READY',
            cutoff=now(),
            result=dict(
                status='COMPLETED', candidate=request['candidate']['job']
            ),
            base_config_sha256=sha(live.config),
            base_registry_sha256=sha(live.production().registry_path),
            stage_config=request['config'],
            validation=request['validation'],
            queued_unix=time.time(),
            approval_request=str(path),
        )
        job_path = directory / 'job.json'
        atomic(job_path, job)
        request.update(status='STARTED', job=str(job_path))
        atomic(path, request)
        outcomes.append(
            dict(
                status='ACTIVATION_QUEUED',
                product=live.product,
                job=str(job_path),
            )
        )
        break
    return outcomes


def daily_day(context, clock=None):
    config = options(context.settings)
    if config['mode'] != 'daily':
        return None
    value = datetime.fromtimestamp(
        time.time() if clock is None else clock, TAIPEI
    )
    state = context.state / 'candidate_schedule.json'
    record = read(state, {})
    if not record:
        record = dict(first_day=value.date().isoformat())
        atomic(state, record)
    hour, minute = map(int, config['time'].split(':'))
    due = value.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if value < due:
        due -= timedelta(days=1)
    day = due.date().isoformat()
    return day if day >= record['first_day'] else None


def already_scheduled(context, day, index):
    receipt = (
        context.state
        / 'candidate_daily'
        / day
        / (component_name(context.product) + '.json')
    )
    return receipt.exists() or index.has_window('daily:' + day, context.product)


def mark_daily(context, day, status):
    atomic(
        context.state
        / 'candidate_daily'
        / day
        / (component_name(context.product) + '.json'),
        dict(status=status, at=now()),
    )
