"""Publish one complete directory of empty KS result markers per AOI acquisition."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import time
import uuid

from common import LockBusy, atomic, digest, inside, now, read, sha, singleton


def settings(context):
    options = context.settings.get('txt_export') or {}
    if (
        not isinstance(options, dict)
        or type(options.get('enabled', False)) is not bool
    ):
        raise ValueError('txt_export must be an object with boolean enabled')
    if not options.get('enabled'):
        return None
    output = options.get('output_root', 'runtime/txt_output')
    if not isinstance(output, str) or not output.strip():
        raise ValueError('txt_export.output_root must be a nonempty path')
    path = Path(output)
    if path.drive and not path.is_absolute():
        raise ValueError('txt_export.output_root must not be drive-relative')
    if not path.is_absolute():
        path = context.root / path
    path = path.resolve()
    if (
        path == Path(path.anchor)
        or path == context.root
        or context.root.is_relative_to(path)
    ):
        raise ValueError('txt_export.output_root must be a dedicated directory')
    sources = [context.source('aoi_source'), context.source('rs_source')]
    if context.settings.get('xml_source'):
        sources.append(context.source('xml_source'))
    for key in ('initial_ok_root', 'initial_ok_source'):
        value = context.settings.get(key)
        if value:
            source = Path(value)
            sources.append(
                source if source.is_absolute() else context.root / source
            )
    for source in sources:
        source = source.resolve()
        if (
            path == source
            or path.is_relative_to(source)
            or source.is_relative_to(path)
        ):
            raise ValueError(
                'txt_export.output_root must not overlap an input source: '
                + str(source)
            )
    return path


def flag_settings(context):
    options = context.settings.get('ai_flag_export') or {}
    if (
        not isinstance(options, dict)
        or type(options.get('enabled', False)) is not bool
    ):
        raise ValueError(
            'ai_flag_export must be an object with boolean enabled'
        )
    if not options.get('enabled'):
        return None
    result_root = settings(context)
    if result_root is None:
        raise ValueError('AI flag requires TXT result export to be enabled')
    output = options.get('output_root')
    if not isinstance(output, str) or not output.strip():
        raise ValueError('ai_flag_export.output_root must be a nonempty path')
    path = Path(output)
    if path.drive and not path.is_absolute():
        raise ValueError(
            'ai_flag_export.output_root must not be drive-relative'
        )
    if not path.is_absolute():
        path = context.root / path
    path = path.resolve()
    if (
        path == Path(path.anchor)
        or path == context.root
        or context.root.is_relative_to(path)
        or path == result_root
        or path.is_relative_to(result_root)
        or result_root.is_relative_to(path)
    ):
        raise ValueError(
            'AI flag folder must be separate from the program and TXT results'
        )
    sources = [context.source('aoi_source'), context.source('rs_source')]
    if context.settings.get('xml_source'):
        sources.append(context.source('xml_source'))
    for key in ('initial_ok_root', 'initial_ok_source'):
        value = context.settings.get(key)
        if value:
            source = Path(value)
            sources.append(
                source if source.is_absolute() else context.root / source
            )
    for source in sources:
        source = source.resolve()
        if (
            path == source
            or path.is_relative_to(source)
            or source.is_relative_to(path)
        ):
            raise ValueError(
                'AI flag folder must not overlap an input source: '
                + str(source)
            )
    return path


def _safe_part(value):
    value = str(value).strip()
    if (
        not value
        or value.endswith('.')
        or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in value)
    ):
        raise ValueError(f'Unsafe KS result filename field: {value!r}')
    return value


def _selected_views(meta):
    views = tuple(meta.get('selected_views') or ['side'])
    if not views or set(views) - {'side', 'top'}:
        raise ValueError('Invalid frozen result light selection')
    return views


def _components(xml_bytes, meta):
    from line_adapter import for_meta

    return for_meta(meta).result_components(xml_bytes, meta)


def _names(xml_bytes, meta, predictions):
    from line_adapter import for_meta

    return for_meta(meta).result_names(xml_bytes, meta, predictions)


def _delivery_id(xml_bytes, meta):
    from line_adapter import for_meta

    return for_meta(meta).result_delivery_id(xml_bytes, meta)


def _destination(output_root, carrier):
    return inside(output_root, output_root / carrier)


def _matches(destination, names):
    if not destination.is_dir():
        return False
    actual = list(destination.iterdir())
    return (
        all(path.is_file() and path.stat().st_size == 0 for path in actual)
        and {path.name.casefold() for path in actual}
        == {name.casefold() for name in names}
        and len(actual) == len(names)
    )


def _publish(context, meta, xml_bytes, predictions, identity, dry_run=False):
    output_root = settings(context)
    if output_root is None:
        return dict(status='DISABLED')
    names = _names(xml_bytes, meta, predictions)
    carrier = _delivery_id(xml_bytes, meta)
    destination = _destination(output_root, carrier)
    flag_root = flag_settings(context)
    flag = (
        inside(flag_root, flag_root / (carrier + '.txt')) if flag_root else None
    )
    fingerprint = digest(
        dict(
            identity=identity,
            xml_sha256=hashlib.sha256(xml_bytes).hexdigest(),
            product=meta['product'],
            carrier=carrier,
            names=names,
            selected_views=_selected_views(meta),
        )
    )
    status_path = context.state / 'txt_exports' / (identity + '.json')
    if dry_run:
        return dict(
            status='PLANNED',
            folder=str(destination),
            flag=str(flag) if flag else None,
            markers=len(names),
        )
    output_root.mkdir(parents=True, exist_ok=True)
    owner_path = (
        context.state / 'txt_carriers' / (digest(carrier.casefold()) + '.json')
    )
    owner = dict(
        carrier=carrier,
        product=meta['product'],
        station=meta['station'],
        timestamp=meta['timestamp'],
        xml_sha256=hashlib.sha256(xml_bytes).hexdigest(),
    )
    for attempt in range(50):
        try:
            with singleton(context.state / 'txt_delivery.lock'):
                committed = read(status_path)
                if committed and committed.get('status') == 'COMPLETED':
                    if (
                        committed.get('fingerprint') != fingerprint
                        or committed.get('folder') != str(destination)
                        or not _matches(destination, names)
                    ):
                        raise ValueError(
                            'Completed Carrier delivery differs from committed result: '
                            + carrier
                        )
                    return dict(
                        status='ALREADY_EXPORTED',
                        folder=str(destination),
                        flag=committed.get('flag'),
                        markers=len(names),
                    )
                previous = read(owner_path)
                if previous and previous != owner:
                    raise ValueError(
                        'Carrier already belongs to another acquisition: '
                        + carrier
                    )
                if not previous:
                    if destination.exists() or (flag and flag.exists()):
                        raise ValueError(
                            'Carrier output already exists without ownership record: '
                            + carrier
                        )
                    atomic(owner_path, owner)
                if destination.exists():
                    if not _matches(destination, names):
                        raise ValueError(
                            'Existing KS TXT result differs: '
                            + str(destination)
                        )
                    status = 'ALREADY_EXPORTED'
                else:
                    # Stage on the output volume; consumers see a complete result folder.
                    staging_root = inside(
                        output_root.parent,
                        output_root.parent
                        / ('.' + output_root.name + '.staging'),
                    )
                    staging_root.mkdir(parents=True, exist_ok=True)
                    stage = staging_root / uuid.uuid4().hex
                    stage.mkdir()
                    try:
                        for name in names:
                            (stage / name).touch(exist_ok=False)
                        try:
                            os.replace(stage, destination)
                        except OSError:
                            if not _matches(destination, names):
                                raise
                        status = 'EXPORTED'
                    finally:
                        if stage.exists():
                            shutil.rmtree(stage)
                if flag:
                    flag_root.mkdir(parents=True, exist_ok=True)
                    if flag.exists():
                        if not flag.is_file() or flag.stat().st_size != 0:
                            raise ValueError(
                                'Existing AI flag is not an empty TXT: '
                                + str(flag)
                            )
                    else:
                        # Zero-byte creation is the final signal after every marker is visible.
                        flag.touch(exist_ok=False)
                atomic(
                    status_path,
                    dict(
                        status='COMPLETED',
                        exported_at=now(),
                        fingerprint=fingerprint,
                        product=meta['product'],
                        carrier=carrier,
                        folder=str(destination),
                        flag=str(flag) if flag else None,
                        markers=names,
                    ),
                )
                return dict(
                    status=status,
                    folder=str(destination),
                    flag=str(flag) if flag else None,
                    markers=len(names),
                )
        except LockBusy:
            if attempt == 49:
                raise ValueError(
                    'AI TXT delivery is busy; retry later'
                ) from None
            time.sleep(0.1)


def export_completed(context, manifest_path, dry_run=False):
    if settings(context) is None:
        return dict(status='DISABLED')
    manifest_path = inside(context.root, manifest_path)
    manifest = read(manifest_path)
    batch_id = manifest_path.parent.name
    if (
        manifest.get('batch_id') != batch_id
        or manifest.get('product') != context.product
    ):
        raise ValueError('TXT export manifest identity mismatch')
    job = read(context.state / 'jobs' / (batch_id + '.json'), {})
    if job.get('status') != 'COMPLETED':
        return dict(status='WAITING_INFERENCE', batch_id=batch_id)
    receipt = read(context.root / 'results' / (batch_id + '.json'))
    if not receipt:
        raise ValueError('Missing inference receipt for TXT export')
    from xml_export import _predictions

    _predictions(manifest, receipt)
    source = inside(context.root, manifest_path.parent / 'source.xml')
    xml_bytes = source.read_bytes()
    if hashlib.sha256(xml_bytes).hexdigest() != manifest['xml_sha256']:
        raise ValueError('Immutable TXT source XML changed')
    indexed = {
        (row['component'], row['image_sha256']): row
        for row in receipt['predictions']
    }
    predictions = []
    for image in manifest['images']:
        snapshot = inside(
            context.root, manifest_path.parent / image['snapshot_relative']
        )
        if sha(snapshot) != image['sha256']:
            raise ValueError('Immutable TXT prediction image changed')
        model = indexed[(image['component'], image['sha256'])]
        predictions.append(
            dict(
                board=image['board'],
                physical_component=image['physical_component'],
                view=image['component'].rsplit('__', 1)[-1],
                decision=model['decision'],
            )
        )
    return _publish(
        context, manifest, xml_bytes, predictions, batch_id, dry_run
    )


def export_skipped(context, meta, xml_stamp):
    """Return NG markers even when every selected light lacks a model."""
    if settings(context) is None:
        return dict(status='DISABLED')
    from receiver import stamp

    source = Path(meta['xml'])
    if stamp(source) != xml_stamp:
        raise ValueError('Skipped acquisition XML changed before TXT export')
    xml_bytes = source.read_bytes()
    if stamp(source) != xml_stamp:
        raise ValueError('Skipped acquisition XML changed during TXT export')
    identity = digest([str(source.resolve()), xml_stamp])
    return _publish(context, meta, xml_bytes, [], identity)
