"""APL task-owned input and full result XML; TRI JSON is merged outside the core."""

import hashlib
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    read,
    sha,
)
from apl_autotraining.nonchiprc.receiving.apl_io import (
    LIGHTS,
    header,
    model_key,
    parse_document,
    time_value,
)

source_pattern = '*.xml'
supported_views = LIGHTS
supported_groupings = ('per_board', 'shared')
collection_schema = 1


def is_acquisition_file(name):
    return str(name).lower().endswith('.xml')


def parse_panel_configured(path, product, views, grouping, settings):
    meta = parse_document(
        path, dict(settings, view=list(views), grouping=grouping)
    )
    if product is not None and meta['product'] != product:
        return None
    if not meta['images']:
        from apl_autotraining.nonchiprc.receiving.line_adapter import (
            NoViewReferences,
        )

        raise NoViewReferences(meta, views)
    return meta


def parse_panel(path, product=None, views=LIGHTS, grouping='per_board'):
    raise ValueError(
        'Use the configured APL boundary for XML/MAP and crop-root settings'
    )


def review_identity(path):
    return header(ET.parse(path).getroot())['rs_identity']


def discover(root, product):
    raise ValueError(
        'APL test package uses explicit independent XML/MAP/RS paths'
    )


def parse_collection(raw, path=None, settings=None):
    if path is None:
        raise ValueError('APL collection requires its exact XML source path')
    meta = parse_document(path, settings)
    if sha(path) != hashlib.sha256(raw).hexdigest():
        raise ValueError('APL XML changed')
    components = {}
    for row in meta['images']:
        key = row['physical_component']
        comp = components.setdefault(
            key,
            dict(
                base=row['base'],
                physical_component=key,
                board=row['board'],
                type=row['type'],
                refs={},
            ),
        )
        comp['refs'][row['light']] = [row['source']]
    return dict(
        product=meta['product'],
        time=time_value(ET.fromstring(raw).attrib['fdate']).isoformat(sep=' '),
        station=meta['station'],
        carrier=meta['delivery_id'],
        capture_token=meta['delivery_id'],
        components=list(components.values()),
    )


def collection_suffix(settings):
    return '.xml'


def collection_filename(item, order, checksum):
    physical = (
        item.get('physical_component') or item['base'] + '_' + item['board']
    )
    return f'{physical}__{item["light"]}__OK-{checksum[:16]}.png'


def inspect_initial(context, source_root, policy):
    if source_root is not None:
        raise ValueError('Use initial_ok_root for the isolated APL package')
    if policy != 'whole_folder_confirmed':
        raise ValueError(
            'APL initial images require explicit confirmed OK provenance'
        )
    context.resolve_sources()
    folder = context.source('initial_ok_source')
    from apl_autotraining.nonchiprc.inference.light_policy import selected

    lights = selected(context.settings)
    pattern = re.compile(
        r'(.+_\d+)__('
        + '|'.join(LIGHTS)
        + r')__OK-([a-f0-9]{16,64})(?:__[A-Za-z0-9-]+)?\.png',
        re.I,
    )
    rows = []
    counts = Counter()
    seen = set()
    for p in sorted(folder.rglob('*.png')):
        match = pattern.fullmatch(p.name)
        if not match:
            raise ValueError(
                'Unrecognized APL confirmed initial filename: ' + str(p)
            )
        physical, light, checksum = match.groups()
        light = light.lower()
        if light not in lights:
            continue
        if not sha(p).startswith(checksum):
            raise ValueError('APL initial content hash mismatch')
        comp = model_key(physical, light, context.settings['grouping'])
        relative = Path(comp) / 'OK' / p.name
        if relative.as_posix().casefold() in seen:
            raise ValueError('Duplicate APL initial source')
        seen.add(relative.as_posix().casefold())
        info = p.stat()
        counts[comp] += 1
        rows.append(
            dict(
                source=str(p.resolve()),
                component=comp,
                board=physical.rsplit('_', 1)[-1],
                relative=relative.as_posix(),
                bytes=info.st_size,
                mtime_ns=info.st_mtime_ns,
                confirmed_label='OK',
                label_source='APL_confirmed_initial_manifest',
            )
        )
    if not rows:
        raise ValueError('No APL confirmed initial crops were prepared')
    plan = dict(
        product=context.product,
        policy=policy,
        ks_source_root=None,
        ok_source=str(folder),
        aoi_source=str(context.source('aoi_source')),
        rs_source=str(context.source('rs_source')),
        side_images=len(rows),
        selected_images=len(rows),
        selected_views=list(lights),
        missing_views=[],
        model_groups=len(counts),
        images_per_group_distribution=dict(Counter(counts.values())),
        excluded_images=0,
        non_OK_filename_count=0,
        total_bytes=sum(r['bytes'] for r in rows),
        target=str(context.production().train_root / context.product),
    )
    return plan, rows


def output_enabled(context):
    return True


def output_complete(context, batch_id):
    value = read(context.runtime / 'apl_output' / f'{batch_id}.json', {})
    path = Path(value.get('result_xml', ''))
    if not path.is_file() and value.get('result_xml'):
        from apl_autotraining.tri.tri_archive import archived_path

        path = archived_path(context.settings['data_root'], path) or path
    return (
        value.get('status') == 'COMPLETED'
        and path.is_file()
        and sha(path) == value.get('result_xml_sha256')
    )


def _save_output(context, meta, identity, predictions, source_xml=None):
    from apl_autotraining.contracts.tri_contract import (
        atomic_xml,
        comp_key,
        result_xml,
        safe_child,
    )

    task = meta.get('tri_task')
    if not task or task.get('owner') != 'nonchiprc':
        raise ValueError(
            'Result XML requires a validated nonchiprc classifier task'
        )
    rows = []
    lookup = {(r['component'], r['image_sha256']): r for r in predictions}
    skipped = {
        r['component']
        for r in meta.get('skipped_images', [])
        if r.get('status') == 'SKIPPED_NO_MODEL'
    }
    for image in [*meta.get('images', []), *meta.get('skipped_images', [])]:
        p = lookup.get((image['component'], image.get('sha256')))
        rows.append(
            dict(
                board=image['board'],
                physical_component=image['physical_component'],
                component=image['component'],
                light=image['component'].rsplit('__', 1)[-1],
                decision=p['decision'] if p else '',
                covered=p is not None,
                status='SCORED'
                if p
                else 'NO_MODEL'
                if image['component'] in skipped
                else 'MISSING_RESULT',
                score=p['score'] if p else None,
                threshold=p['threshold_at_sampling'] if p else None,
                model_version=p['model_version'] if p else None,
            )
        )
    decisions = {}
    details = []
    from apl_autotraining.nonchiprc.inference.apl_result_policy import (
        LEGACY,
        combine,
        validate,
    )

    policy = validate(task.get('nonchiprc_result_policy', LEGACY))
    from apl_autotraining.nonchiprc.inference.light_policy import selected

    active_lights = set(
        meta.get('selected_views') or selected(context.settings)
    )
    for comp in task['components']:
        if comp['owner'] != task['owner'] or comp.get('excluded'):
            continue
        key = comp_key(comp['board'], comp['component'])
        actual = [
            r
            for r in rows
            if comp_key(r['board'], r['physical_component']) == key
        ]
        expected = {
            i['light'] for i in comp['images'] if i['light'] in active_lights
        }
        result = combine(expected, actual, policy)
        decisions[key] = result['decision']
        details.append(dict(board=key[0], component=key[1], **result))
    original = Path(source_xml or meta['xml'])
    if sha(original) != task['xml_sha256']:
        raise ValueError('Original capture XML no longer matches the task')
    payload = result_xml(original.read_bytes(), task, decisions)
    from apl_autotraining.nonchiprc.receiving.apl_io import options

    folder = Path(options(context.settings)['result_xml_root'])
    if not folder.is_absolute():
        folder = Path(context.settings['data_root']) / folder
    folder = folder.resolve()
    xml = safe_child(folder, task['job_id'] + '/' + task['source_name'])
    if xml.exists() and xml.read_bytes() != payload:
        raise ValueError(
            'Published result XML is immutable; conflicting re-export'
        )
    atomic_xml(xml, payload)
    out = context.runtime / 'apl_output' / f'{identity}.json'
    if out.is_file():
        previous = read(out)
        if (
            previous.get('result_xml_sha256') != sha(xml)
            or previous.get('delivery_id') != meta['delivery_id']
        ):
            raise ValueError(
                'Published APL audit record differs from immutable result'
            )
        return dict(status='EXPORTED', path=str(xml), machine_delivery=False)
    atomic(
        out,
        dict(
            status='COMPLETED',
            product=meta['product'],
            timestamp=meta['timestamp'],
            delivery_id=meta['delivery_id'],
            xml_sha256=meta.get('xml_sha256'),
            rows=rows,
            protocol='APL_COMPONENT_RESULT_XML',
            result_xml=str(xml),
            result_xml_sha256=sha(xml),
            result_policy=policy,
            component_results=details,
            incomplete_components=[
                c for (_, c), v in decisions.items() if not v
            ],
            machine_delivery=False,
        ),
    )
    return dict(status='EXPORTED', path=str(xml), machine_delivery=False)


def export_completed(context, manifest_path, dry_run=False):
    meta = read(manifest_path)
    receipt = read(context.root / 'results' / (meta['batch_id'] + '.json'))
    if not receipt:
        return dict(status='WAITING_INFERENCE')
    from apl_autotraining.nonchiprc.review.xml_export import _predictions

    _predictions(meta, receipt)
    return (
        dict(status='EXPORTED')
        if dry_run
        else _save_output(
            context,
            meta,
            meta['batch_id'],
            receipt['predictions'],
            manifest_path.parent / 'source.xml',
        )
    )


def export_skipped(context, meta, stamp):
    return _save_output(
        context, meta, digest([str(Path(meta['xml']).resolve()), stamp]), []
    )


def result_components(raw, meta):
    root = ET.fromstring(raw)
    return [
        (
            str(int(b.attrib['imulti'])),
            c.attrib['CompName'],
            c.attrib['CompName'].rsplit('_', 1)[0],
            c.get('MachineDefect', ''),
        )
        for b in root.findall('./Board')
        for c in b.findall('./Component')
    ]


def result_names(raw, meta, predictions):
    return [meta['tri_task']['source_name']]


def result_delivery_id(raw, meta):
    return meta['delivery_id']


def read_publication(root, identity, meta, expected_names=None, aliases=None):
    path = Path(root) / 'runtime/apl_output' / f'{identity}.json'
    value = read(path)
    if (
        not value
        or value.get('status') != 'COMPLETED'
        or value['product'] != meta['product']
        or value['delivery_id'] != meta['delivery_id']
        or value.get('protocol') != 'APL_COMPONENT_RESULT_XML'
    ):
        raise ValueError('APL result XML publication identity mismatch')
    xml = Path(value['result_xml'])
    if not xml.is_file() or sha(xml) != value['result_xml_sha256']:
        raise ValueError('APL result XML changed')
    markers = defaultdict(dict)
    for row in value['rows']:
        markers[(row['board'], row['physical_component'])][row['light']] = row[
            'decision'
        ]
    return value['delivery_id'], xml.parent, markers
