"""Read published KS TXT markers and immutable receipts without running inference."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from common import digest
from txt_export import _components, _names, _selected_views
from xml_export import _predictions

MARKER = re.compile(
    r'(?P<base>.+)@(?P<board>\d+)_(?P<defect>.+)_(?P<view>side|top)_(?P<decision>OK|NG)\.txt',
    re.I,
)
ERRORS = (
    OSError,
    KeyError,
    TypeError,
    ValueError,
    AttributeError,
    IndexError,
    UnicodeError,
    ET.ParseError,
    json.JSONDecodeError,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def issue(meta, reason, detail='', board='', component='', output=''):
    return dict(
        product=meta.get('product', ''),
        production_date=meta.get('production_date', ''),
        batch_id=meta.get('batch_id', ''),
        board=board,
        component=component,
        reason=reason,
        detail=str(detail),
        xml=meta.get('xml', ''),
        input_format='txt',
        carrier=meta.get('delivery_id', ''),
        output=str(output),
    )


def read_publication(root, identity, meta, expected_names=None, aliases=None):
    from line_adapter import for_meta

    return for_meta(meta).read_publication(
        root, identity, meta, expected_names, aliases
    )


def rows_from_markers(
    conn,
    meta,
    carrier,
    folder,
    markers,
    groups,
    unlisted_ok,
    *,
    all_no_model=False,
):
    from rs_evidence import from_connection, truth as rs_truth

    rs = from_connection(conn, meta)
    selected = set(_selected_views(meta))
    skipped = {
        (str(row.get('board', '')), row.get('physical_component', ''))
        for row in meta.get('skipped_images', [])
        if isinstance(row, dict)
    }
    no_views = {
        (str(row.get('board', '')), row.get('physical_component', ''))
        for row in meta.get('missing_views', [])
        if isinstance(row, dict)
    }
    details, unmatched = [], []
    for (board, component), lights in sorted(markers.items()):
        predictions = groups.get((board, component), [])
        seen_views = {row['view'] for row in predictions}
        if selected <= seen_views:
            coverage, reason = 'MODEL', ''
        else:
            coverage = (
                'PARTIAL'
                if seen_views
                else 'NO_MODEL'
                if all_no_model or (board, component) in skipped
                else 'NO_VIEW'
                if (board, component) in no_views
                else 'NO_PREDICTION'
            )
            reason = 'Missing modeled views: ' + ','.join(
                sorted(selected - seen_views)
            )
        decision = (
            'NG' if any(lights[view] == 'NG' for view in selected) else 'OK'
        )
        if len(selected) == 1 and lights['side'] != lights['top']:
            raise ValueError('Single-light mirrored markers disagree')
        truth = (
            (
                rs_truth(
                    rs[0], component, board, unlisted_ok=unlisted_ok, meta=meta
                )
                or ''
            )
            if len(rs) == 1
            else ''
        )
        comparison = (
            'RS_CONFLICT'
            if len(rs) > 1
            else 'NO_RS'
            if not rs
            else 'RS_UNLISTED_UNKNOWN'
            if not truth
            else 'CORRECT'
            if decision == truth
            else 'OVERKILL'
            if truth == 'OK'
            else 'UNDERKILL'
        )
        details.append(
            dict(
                product=meta['product'],
                production_date=meta['production_date'],
                batch_id=meta['batch_id'],
                station=meta['rs_station'],
                capture_time=meta['timestamp'],
                board=board,
                component=component,
                ai_result=decision,
                rs_result=truth,
                comparison=comparison,
                image_count=len(predictions),
                models='; '.join(
                    sorted({str(p['model_version']) for p in predictions})
                ),
                scores='; '.join(str(p['score']) for p in predictions),
                thresholds='; '.join(
                    str(p['threshold_at_sampling']) for p in predictions
                ),
                xml=meta.get('xml', ''),
                rs_record_id=rs[0].get('record_id', '') if len(rs) == 1 else '',
                input_format='txt',
                carrier=carrier,
                output=str(folder),
                coverage=coverage,
                coverage_reason=reason,
                selected_views=','.join(_selected_views(meta)),
                light_results='; '.join(
                    f'{view}:{lights[view]}' for view in ('side', 'top')
                ),
            )
        )
        if coverage != 'MODEL':
            unmatched.append(
                issue(meta, coverage, reason, board, component, folder)
            )
        if comparison in ('RS_CONFLICT', 'NO_RS', 'RS_UNLISTED_UNKNOWN'):
            unmatched.append(
                issue(
                    meta,
                    comparison,
                    'No unique confirmed RS label',
                    board,
                    component,
                    folder,
                )
            )
    return details, unmatched


def evaluate_batch(root, conn, batch, unlisted_ok):
    basic = dict(
        batch_id=batch['batch_id'],
        product=batch['product'],
        production_date=f"{batch['acquired'][:4]}-{batch['acquired'][4:6]}-{batch['acquired'][6:8]}",
    )
    if batch['status'] != 'COMPLETED':
        return [], [issue(basic, 'INFERENCE_PENDING', batch['status'])]
    try:
        folder = root / 'runtime/batches' / basic['batch_id']
        meta = read_json(folder / 'manifest.json')
        if (
            meta['batch_id'] != basic['batch_id']
            or meta['product'] != basic['product']
        ):
            raise ValueError('Batch/manifest identity mismatch')
        if (
            read_json(
                root / 'runtime/state/jobs' / (basic['batch_id'] + '.json')
            ).get('status')
            != 'COMPLETED'
        ):
            raise ValueError('Inference job is not completed')
        source = (folder / 'source.xml').read_bytes()
        if hashlib.sha256(source).hexdigest() != meta['xml_sha256']:
            raise ValueError('Immutable source XML hash changed')
        inference = read_json(root / 'results' / (basic['batch_id'] + '.json'))
        _predictions(meta, inference)
        indexed = {
            (p['component'], p['image_sha256']): p
            for p in inference['predictions']
        }
        groups, lights = defaultdict(list), []
        for image in meta['images']:
            view = image['component'].rsplit('__', 1)[-1]
            prediction = dict(
                indexed[(image['component'], image['sha256'])], view=view
            )
            groups[(str(image['board']), image['physical_component'])].append(
                prediction
            )
            lights.append(
                dict(
                    board=str(image['board']),
                    physical_component=image['physical_component'],
                    view=view,
                    decision=prediction['decision'],
                )
            )
        aliases = {
            (board, base): physical
            for board, physical, base, _defect in _components(source, meta)
        }
        carrier, output, markers = read_publication(
            root, basic['batch_id'], meta, _names(source, meta, lights), aliases
        )
        return rows_from_markers(
            conn, meta, carrier, output, markers, groups, unlisted_ok
        )
    except ERRORS as error:
        return [], [issue(basic, 'INVALID_OR_UNEXPORTED', error)]


def skipped_deliveries(conn, product, start, end):
    output = []
    columns = {row[1] for row in conn.execute('PRAGMA table_info(deliveries)')}
    query = (
        "SELECT path,payload,status FROM deliveries WHERE status IN ('SKIPPED_NO_MODEL','NO_VIEW')"
        if 'status' in columns
        else 'SELECT path,payload FROM deliveries'
    )
    for saved in conn.execute(query):
        try:
            row = dict(saved)
            payload = json.loads(row['payload'])
            status = row.get('status') or payload.get('receipt', {}).get(
                'status'
            )
            if not status:
                status = (
                    'SKIPPED_NO_MODEL'
                    if payload.get('panel', {}).get('skip_completed')
                    else 'NO_VIEW'
                    if payload.get('parsed', {}).get('no_views')
                    else ''
                )
            if status not in {'SKIPPED_NO_MODEL', 'NO_VIEW'}:
                continue
            row['status'] = status
            meta = payload['parsed']['meta']
            if product and meta.get('product') != product:
                continue
            day = meta.get('production_date', '')
            if start and day < start or end and day > end:
                continue
            output.append((row, payload, meta))
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
    return output


def evaluate_skipped(root, conn, delivery, unlisted_ok):
    row, payload, received = delivery
    meta = dict(received)
    try:
        identity = digest(
            [str(Path(row['path']).resolve()), payload['parsed']['xml_stamp']]
        )
        meta.update(batch_id=identity, xml=row['path'])
        if row['status'] == 'NO_VIEW':
            return [], [
                issue(
                    meta,
                    'NO_VIEW',
                    'Receiver has no selected light; no TXT publication',
                )
            ]
        carrier, output, markers = read_publication(root, identity, meta)
        if any(
            value != 'NG'
            for lights in markers.values()
            for value in lights.values()
        ):
            raise ValueError(
                'Unmodeled panel must only contain conservative NG markers'
            )
        return rows_from_markers(
            conn,
            meta,
            carrier,
            output,
            markers,
            {},
            unlisted_ok,
            all_no_model=True,
        )
    except ERRORS as error:
        return [], [issue(meta, 'INVALID_OR_UNEXPORTED', error)]
