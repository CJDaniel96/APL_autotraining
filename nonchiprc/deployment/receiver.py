"""KS XML-selected light images -> immutable batches and timestamped RS evidence."""

from __future__ import annotations
from line_adapter import document_source
import csv
import copy
from pathlib import Path
import shutil
import time
import uuid
import xml.etree.ElementTree as ET
from common import atomic, digest, now, read, sha


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


from line_adapter import NoViewReferences, load as line_adapter


def panel(xml, product=None, views=('side',)):
    """Compatibility entry point for the KS parser."""
    return line_adapter({'line_adapter': 'ks'}).parse_panel(xml, product, views)


def rs_line(raw, source, line_number, received_at):
    """Compatibility entry point for the KS review format."""
    return line_adapter({'line_adapter': 'ks'}).parse_review_line(
        raw, source, line_number, received_at
    )


def scan_rs(context, state):
    from rs_adapter import load

    return load(context).scan(context, state)


def scan_rs_ks(context, state):
    if context.settings.get('multi_product'):
        from rs_stream import scan_rs_stream

        return scan_rs_stream(context, state)
    root = context.source('rs_source')
    if not root.is_dir():
        raise FileNotFoundError(f'RS source is unavailable: {root}')
    records = read(context.state / 'rs_records.json', {})
    per_file_issues = state.setdefault('rs_file_issues', {})
    for source in sorted(root.rglob('*.txt')):
        key = str(source.resolve())
        current = stamp(source)
        if state.setdefault('rs_files', {}).get(key) == current:
            continue
        issues = []
        data = source.read_bytes()
        if stamp(source) != current:
            continue
        # Incomplete trailing lines are retried when the file changes.
        lines = data.splitlines(keepends=True)
        for number, raw in enumerate(lines, 1):
            if not raw.endswith((b'\n', b'\r')):
                continue
            try:
                try:
                    text = raw.decode('utf-8-sig')
                except UnicodeDecodeError:
                    text = raw.decode('cp950')
                if not text.strip():
                    continue
                record = rs_line(text.strip(), key, number, now())
                if (
                    record['product'] == context.product
                    or context.settings.get('multi_product')
                    and (
                        context.settings.get('accept_unknown_products', False)
                        or record['product']
                        in context.settings.get('products', {})
                    )
                ):
                    records.setdefault(record['record_id'], record)
            except (ValueError, UnicodeError, csv.Error) as exc:
                issues.append(dict(source=key, line=number, error=str(exc)))
        state['rs_files'][key] = current
        per_file_issues[key] = issues
    atomic(context.state / 'rs_records.json', records)
    return [issue for issues in per_file_issues.values() for issue in issues]


def scan_once(
    context,
    monotonic_time=None,
    candidates=None,
    *,
    fast_receipts=False,
    include_rs=True,
):
    from PIL import Image

    adapter = line_adapter(context)
    context.state.mkdir(parents=True, exist_ok=True)
    state = read(
        context.state / 'receiver.json', {'panels': {}, 'rs_files': {}}
    )
    multi = bool(context.settings.get('multi_product'))
    if multi:
        # Migrate legacy receiver metadata once; do not rewrite all historical XML
        # metadata into one ever-growing JSON document on every new delivery.
        old_parsed = state.pop('parsed_panels', {})
        for key, panel_state in state.pop('panels', {}).items():
            context.queue.put_delivery(
                key, dict(panel=panel_state, parsed=old_parsed.get(key, {}))
            )
        state['panels'] = {}
        state['parsed_panels'] = {}
    clock = time.time() if monotonic_time is None else monotonic_time
    from light_policy import selected, receiver_options

    views = selected(context.settings)
    grouping = context.settings.get('grouping', 'shared')
    options = receiver_options(context.settings)
    problems, created = [], []
    received_batches, received_images = 0, 0
    root = document_source(context)
    if not root.is_dir():
        raise FileNotFoundError(f'AOI source is unavailable: {root}')
    paths = (
        root.rglob(adapter.source_pattern) if candidates is None else candidates
    )
    paths = sorted(set(paths))
    progress_start = progress_last = time.monotonic()
    for checked, xml in enumerate(paths, 1):
        key = str(xml.resolve())
        if context.settings.get('line_adapter') == 'apl' and not xml.is_file():
            from tri_archive import archived_path

            if archived_path(context.settings['data_root'], xml) is not None:
                continue  # Expected retirement must not replace the completed receive receipt.
        cached, stored, receipt, old_receipt = {}, {}, {}, {}
        try:
            if multi:
                stored = context.queue.delivery(key)
                cached = stored.get('parsed', {})
                if stored.get('panel'):
                    state['panels'][key] = stored['panel']
            else:
                cached = state.setdefault('parsed_panels', {}).get(key, {})
                stored = {
                    'receipt': state.setdefault('receipts', {}).get(key, {})
                }
            xml_stamp = stamp(xml)
            identity = [*xml_stamp, xml.stat().st_ino]
            old_receipt = stored.get('receipt', {})
            same = (
                old_receipt.get('xml_identity') == identity
                and old_receipt.get('views') == list(views)
                and old_receipt.get('grouping', 'shared') == grouping
            )
            receipt = (
                dict(old_receipt)
                if same
                else dict(
                    xml_identity=identity,
                    views=list(views),
                    grouping=grouping,
                    first_seen=clock,
                    status='WAITING_XML',
                )
            )
            if same and not old_receipt.get('status', '').startswith(
                'WAITING_'
            ):
                if (
                    fast_receipts
                    and old_receipt.get('status') == 'RECEIVE_ERROR'
                ):
                    # Only an actual event/changed directory schedules a closed
                    # delivery again. It never remains in the polling retry set.
                    receipt.update(first_seen=clock, status='WAITING_FILES')
                elif fast_receipts or old_receipt.get('status') in {
                    'NO_VIEW',
                    'INVALID_XML',
                    'RECEIVE_ERROR',
                    'SOURCE_REMOVED',
                }:
                    continue
            receipt.update(
                status='WAITING_STABLE',
                retry_at=clock
                + float(context.settings.get('receiver_poll_seconds', 0.5)),
            )
            if (
                cached.get('xml_stamp') == xml_stamp
                and cached.get('xml_identity', identity) == identity
                and cached.get('views', ['side']) == list(views)
                and cached.get('grouping', 'shared') == grouping
            ):
                if cached.get('no_views'):
                    raise NoViewReferences(copy.deepcopy(cached['meta']), views)
                meta = copy.deepcopy(cached['meta'])
            else:
                try:
                    meta = adapter.parse_panel(
                        xml,
                        None
                        if context.settings.get('multi_product')
                        else context.product,
                        views,
                        grouping,
                    )
                except NoViewReferences as exc:
                    if exc.meta.get(
                        'initial_excluded_images'
                    ) and adapter.output_enabled(context):
                        adapter.export_skipped(context, exc.meta, xml_stamp)
                    state['parsed_panels'][key] = dict(
                        xml_stamp=xml_stamp,
                        xml_identity=identity,
                        views=list(views),
                        grouping=grouping,
                        meta=copy.deepcopy(exc.meta),
                        no_views=True,
                    )
                    raise
                if meta is not None:
                    state['parsed_panels'][key] = dict(
                        xml_stamp=xml_stamp,
                        xml_identity=identity,
                        views=list(views),
                        grouping=grouping,
                        meta=copy.deepcopy(meta),
                    )
            if meta is None:
                receipt.update(status='IGNORED_PRODUCT', retry_at=0)
                continue
            if (
                meta['product'] != context.product
                and not context.settings.get('accept_unknown_products', False)
                and meta['product'] not in context.settings.get('products', {})
            ):
                receipt.update(status='IGNORED_PRODUCT', retry_at=0)
                continue
            previous = state['panels'].get(key, {})
            admission = None
            from model_admission import policy, route

            if policy(context) == 'skip_at_receive':
                if previous.get('model_admission', {}).get('acquisition') != [
                    meta['product'],
                    meta['station'],
                    meta['timestamp'],
                ]:
                    previous = {}
                admission = route(context, meta, previous, xml_stamp)
                previous['model_admission'] = admission
                state['panels'][key] = previous
                if previous.get('skip_completed'):
                    if adapter.output_enabled(context):
                        adapter.export_skipped(context, meta, xml_stamp)
                    receipt.update(status='SKIPPED_NO_MODEL', retry_at=0)
                    continue
                meta['images'] = [
                    r
                    for r in meta['images']
                    if r['component'] in admission['accepted']
                ]
                if admission['skipped']:
                    meta['skipped_images'] = admission['skipped']
                    meta['model_admission'] = 'skip_at_receive'
                if not meta['images']:
                    # A durable terminal receipt, not a retry queue. Never read/copy skipped image bytes.
                    if adapter.output_enabled(context):
                        for row in admission['skipped']:
                            with Image.open(row['source']) as image:
                                image.verify()
                        adapter.export_skipped(context, meta, xml_stamp)
                    identifier = digest([key, xml_stamp])
                    atomic(
                        context.state
                        / 'receiver_skips'
                        / (identifier + '.json'),
                        dict(
                            status='SKIPPED_NO_MODEL', received_at=now(), **meta
                        ),
                    )
                    previous.update(skip_completed=True, signature=identifier)
                    receipt.update(status='SKIPPED_NO_MODEL', retry_at=0)
                    from runtime_console import notify

                    notify(
                        context,
                        'unmodeled_skipped',
                        meta['product'],
                        len(admission['skipped']),
                    )
                    continue
            signature = digest(
                [[key, *stamp(xml)]]
                + [
                    [r['source'], *stamp(Path(r['source']))]
                    for r in meta['images']
                ]
            )
            ready = xml.with_name(xml.name + '.ready')
            delivered = False
            if ready.exists():
                declaration = read(ready)
                if not isinstance(declaration, dict):
                    raise ValueError(
                        'Delivery ready manifest must be a JSON object'
                    )
                expected_images = {
                    r['original_name']: sha(Path(r['source']))
                    for r in meta['images']
                }
                declared_images = declaration.get('images', {})
                if declaration.get('xml_sha256') != sha(xml) or (
                    any(
                        declared_images.get(k) != v
                        for k, v in expected_images.items()
                    )
                    if admission
                    else declared_images != expected_images
                ):
                    raise ValueError(
                        'Delivery ready manifest hashes do not match XML and all selected images'
                    )
                delivered = True
            if previous.get('signature') != signature:
                state['panels'][key] = dict(signature=signature, since=clock)
                if admission:
                    state['panels'][key]['model_admission'] = admission
                if (
                    not delivered
                    and float(context.settings['stable_seconds']) > 0
                ):
                    continue
                previous = state['panels'][key]
            if previous.get('batch_id'):
                receipt.update(
                    status='RECEIVED', batch_id=previous['batch_id'], retry_at=0
                )
                continue
            if not delivered and clock - previous['since'] < float(
                context.settings['stable_seconds']
            ):
                continue
            for row in meta['images']:
                with Image.open(row['source']) as image:
                    image.verify()
                row['sha256'] = sha(Path(row['source']))
            meta['xml_sha256'] = sha(xml)
            batch_id = digest(
                [
                    meta['product'],
                    meta['station'],
                    meta['timestamp'],
                    meta['xml_sha256'],
                    [
                        (r['base'], r['board'], r['original_name'], r['sha256'])
                        for r in meta['images']
                    ],
                ]
            )
            target = context.runtime / 'batches' / batch_id
            # Changed delivery for the same acquisition is a revision, not a fresh panel.
            if context.settings.get('multi_product'):
                revision = context.queue.has_revision(meta, batch_id)
            else:
                existing = [
                    read(p)
                    for p in (context.runtime / 'batches').glob(
                        '*/manifest.json'
                    )
                ]
                revision = any(
                    m['product'] == meta['product']
                    and m['station'] == meta['station']
                    and m['timestamp'] == meta['timestamp']
                    and m['batch_id'] != batch_id
                    for m in existing
                )
            if revision:
                raise ValueError(
                    'Changed acquisition already staged; inspect revision before replay'
                )
            if not target.exists():
                stage = context.runtime / 'staging' / uuid.uuid4().hex
                stage.mkdir(parents=True)
                shutil.copy2(xml, stage / 'source.xml')
                for index, row in enumerate(meta['images']):
                    relative = (
                        Path('input')
                        / row['component']
                        / (f'{index:04d}__' + row['original_name'])
                    )
                    destination = stage / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(row['source'], destination)
                    if sha(destination) != row['sha256']:
                        raise ValueError(
                            'Image changed while snapshot was copied'
                        )
                    row['snapshot_relative'] = relative.as_posix()
                if sha(stage / 'source.xml') != meta['xml_sha256']:
                    raise ValueError('XML changed while snapshot was copied')
                latest = digest(
                    [[key, *stamp(xml)]]
                    + [
                        [r['source'], *stamp(Path(r['source']))]
                        for r in meta['images']
                    ]
                )
                if latest != signature:
                    raise ValueError('Panel changed during staging')
                meta.update(batch_id=batch_id, received_at=now())
                atomic(stage / 'manifest.json', meta)
                if multi:
                    context.queue.prepare_enqueue(
                        batch_id, target / 'manifest.json'
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(target)
                created.append(batch_id)
                if not multi:
                    received_batches += 1
                    received_images += len(meta['images'])
            if context.settings.get('multi_product'):
                # A previous attempt may have committed the snapshot before its
                # queue write failed. Reuse that manifest and mark delivery only
                # AFTER the idempotent enqueue commits.
                staged_meta = read(target / 'manifest.json')
                if staged_meta.get('batch_id') != batch_id:
                    raise ValueError('Staged acquisition identity mismatch')
                inserted = context.queue.enqueue(
                    staged_meta, target / 'manifest.json'
                )
                if inserted:
                    received_batches += 1
                    received_images += len(staged_meta['images'])
                    if staged_meta.get('missing_views'):
                        from runtime_console import notify

                        notify(context, 'missing_light_refs', staged_meta)
                    if staged_meta.get('skipped_images'):
                        from runtime_console import notify

                        notify(
                            context,
                            'unmodeled_skipped',
                            meta['product'],
                            len(staged_meta['skipped_images']),
                        )
            state['panels'][key]['batch_id'] = batch_id
            receipt.update(status='RECEIVED', batch_id=batch_id, retry_at=0)
        except (OSError, ValueError, ET.ParseError) as exc:
            receipt.setdefault('views', list(views))
            receipt.setdefault('first_seen', clock)
            elapsed = clock - receipt['first_seen']
            # With XML-last delivery, zero fixed settle time must not close a
            # temporarily incomplete XML on its first filesystem notification.
            terminal = isinstance(exc, NoViewReferences) and elapsed >= max(
                2.0, float(context.settings['stable_seconds'])
            )
            expired = elapsed >= options['receiver_incomplete_timeout_seconds']
            removed = isinstance(exc, FileNotFoundError) and not xml.exists()
            status = (
                'NO_VIEW'
                if terminal
                else 'SOURCE_REMOVED'
                if removed
                else 'INVALID_XML'
                if expired and isinstance(exc, (ValueError, ET.ParseError))
                else 'RECEIVE_ERROR'
                if expired
                else 'WAITING_FILES'
            )
            receipt.update(
                status=status,
                error=str(exc),
                retry_at=0 if terminal or expired or removed else clock + 0.5,
            )
            if status.startswith('WAITING_'):
                problems.append(dict(source=key, error=str(exc), status=status))
            elif old_receipt.get('status') != status or old_receipt.get(
                'xml_identity'
            ) != receipt.get('xml_identity'):
                from runtime_console import notify

                notify(context, 'delivery_closed', key, status, str(exc), views)
        finally:
            if (
                receipt.get('status', '').startswith('WAITING_')
                and clock - receipt.get('first_seen', clock)
                >= options['receiver_incomplete_timeout_seconds']
            ):
                receipt.update(
                    status='RECEIVE_ERROR',
                    retry_at=0,
                    error=receipt.get(
                        'error',
                        'Files did not settle before the receive timeout',
                    ),
                )
                problems[:] = [p for p in problems if p['source'] != key]
                from runtime_console import notify

                notify(
                    context,
                    'delivery_closed',
                    key,
                    receipt['status'],
                    receipt['error'],
                    views,
                )
            if multi:
                context.queue.put_delivery(
                    key,
                    dict(
                        panel=state['panels'].pop(key, {}),
                        parsed=state['parsed_panels'].pop(key, cached),
                        receipt=receipt,
                    ),
                )
            elif receipt:
                state.setdefault('receipts', {})[key] = receipt
            progress_now = time.monotonic()
            if progress_now - progress_last >= 10:
                from runtime_console import notify

                notify(
                    context,
                    'receiver_progress',
                    checked,
                    len(paths),
                    received_batches,
                    progress_now - progress_start,
                )
                progress_last = progress_now
    if multi:
        state.pop('parsed_panels', None)
    # Resident 10 delegates RS to a separately owned process. Keep the default
    # synchronous contract for one-shot callers and existing integrations.
    rs_issues = (
        scan_rs(context, state) if include_rs else state.get('rs_issues', [])
    )
    state.update(
        heartbeat=now(),
        created=created,
        pending=problems,
        rs_issues=rs_issues,
        aoi_source=str(root),
        rs_source=(
            str(context.source('rs_source'))
            if include_rs
            else str(context.settings.get('rs_source', ''))
        ),
    )
    atomic(context.state / 'receiver.json', state)
    from runtime_console import notify

    notify(
        context,
        'received',
        received_batches,
        received_images,
        problems,
        rs_issues,
    )
    return dict(
        created=len(created), pending=len(problems), rs_issues=len(rs_issues)
    )
