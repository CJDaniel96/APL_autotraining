"""Explicit per-image human labels. No XML ConfirmDefect or AOI defaults."""

from datetime import datetime

from apl_autotraining.nonchiprc.receiving.rs_evidence import prepare_meta

collection_schema = 1


def validate(settings):
    return {}


def input_suffix(settings):
    return '.manual'


def waiting_files(state):
    return False


def collection_suffix(settings):
    return '.manual'


def collection_options(settings):
    return {}


def parse_collection(*args, **kwargs):
    raise ValueError(
        'Use 01/06 to export and 07 to import human-classified images'
    )


def collect_candidates(*args, **kwargs):
    raise ValueError('Use 07 to stage confirmed initial OK, then 02 to train')


def scan(context, state, **kwargs):
    # 07 commits verified records directly to the durable, indexed feedback queue.
    # This adapter never traverses years of manual-review folders on BAT 10's loop.
    state['rs_record_count'] = (
        context.queue.connect()
        .execute('SELECT coalesce(max(rowid),0) FROM rs_records')
        .fetchone()[0]
    )
    return []


def matches(meta, row):
    return row.get('rs_adapter') == 'apl_manual' and (
        meta['product'],
        meta['rs_station'],
        meta['timestamp'],
        meta['rs_identity']['capture_token'],
    ) == (
        row['product'],
        row['station'],
        row['timestamp'],
        row['capture_token'],
    )


def accepted(meta, records, snapshot_xml=None, *, asof=None):
    prepare_meta(meta, snapshot_xml)
    if not meta.get('rs_identity'):
        return []
    rows = [
        r
        for r in records
        if matches(meta, r)
        and (
            asof is None
            or datetime.fromisoformat(r['received_at']).timestamp() <= asof
        )
    ]
    if not rows:
        return []
    labels = {}
    for row in rows:
        for item in row['labels']:
            key = (
                item['physical_component'],
                item['board'],
                item['light'],
                item['image_sha256'],
            )
            if key in labels and labels[key]['label'] != item['label']:
                raise ValueError(
                    'Conflicting manual labels for the same acquisition image'
                )
            labels.setdefault(key, item)
    # A partial return only labels its exact image; other lights remain unknown.
    first = min(rows, key=lambda r: r['received_at'])
    return [
        dict(
            first,
            labels=list(labels.values()),
            received_at=max(r['received_at'] for r in rows),
        )
    ]


def truth(row, physical_component, board, unlisted_ok=False, meta=None):
    image = (meta or {}).get('_review_image')
    candidates = [
        item
        for item in row['labels']
        if (item['physical_component'], item['board'])
        == (physical_component, str(board))
    ]
    if image:
        candidates = [
            item
            for item in candidates
            if item['light'] == image['light']
            and item['image_sha256'] == image['sha256']
            and item['type'] == image['type']
        ]
    else:
        # Reports without an image context may use a component label only if all
        # its expected light images were explicitly reviewed with the same label.
        expected = [
            i
            for i in (meta or {}).get('images', [])
            if i['physical_component'] == physical_component
            and str(i['board']) == str(board)
        ]
        if not expected or {(i['light'], i['sha256']) for i in expected} - {
            (i['light'], i['image_sha256']) for i in candidates
        }:
            return None
    labels = {item['label'] for item in candidates}
    return labels.pop() if len(labels) == 1 else None
