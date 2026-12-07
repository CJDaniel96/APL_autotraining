"""APL human ConfirmDefect/ConfirmTime evidence; never use MachineDefect as truth."""

import hashlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime

from apl_autotraining.nonchiprc.deployment.common import now, sha
from apl_autotraining.nonchiprc.receiving.apl_io import human_record, model_key

collection_schema = 1


def validate(settings):
    return {}


def input_suffix(settings):
    return '.xml'


def waiting_files(state):
    return False


def collection_suffix(settings):
    return '.xml'


def collection_options(settings):
    return {}


def parse_collection(raw, path=None, settings=None):
    value = human_record(raw, str(path), now())
    if not value:
        raise ValueError(
            'APL XML has no available human ConfirmTime/ConfirmDefect'
        )
    value['time'] = datetime.strptime(
        value['timestamp'], '%Y%m%d%H%M%S'
    ).isoformat(sep=' ')
    return value


def scan(context, state, **kwargs):
    root = context.source('rs_source')
    root.mkdir(parents=True, exist_ok=True)
    options = context.settings.get('rs_adapter_options', {}).get('apl', {})
    files = state.setdefault('apl_rs_files', {})
    issues = []
    from apl_autotraining.nonchiprc.deployment.runtime_console import notify

    total = context.queue.rs_count()
    for path in sorted(root.rglob('*.xml')):
        checksum = sha(path)
        if files.get(str(path)) == checksum:
            continue
        try:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError('APL RS changed while reading')
            row = human_record(
                raw,
                str(path),
                now(),
                replay=options.get('replay_confirm_time', False),
            )
            if row is None:
                continue
            if (
                context.settings.get('line_adapter_options', {})
                .get('apl', {})
                .get('selection_mode')
                == 'task'
            ):
                from apl_autotraining.contracts.tri_contract import load_task
                from apl_autotraining.nonchiprc.deployment.common import digest
                from apl_autotraining.nonchiprc.receiving.apl_io import header

                task = load_task(
                    path,
                    header(ET.fromstring(raw)),
                    context.settings,
                    phase='review',
                )
                owned = {
                    c['component']
                    for c in task['components']
                    if c['owner'] == task['owner']
                }
                row['labels'] = [
                    item
                    for item in row['labels']
                    if item['physical_component'] in owned
                ]
                if not row['labels']:
                    continue
                row['record_id'] = digest(
                    [
                        'tri-human-v1',
                        task['job_id'],
                        row['confirmed_at'],
                        row['labels'],
                    ]
                )
                row['review_source'] = 'rs_source'
            cutoff = options.get('holdout_start')
            if (
                cutoff
                and datetime.strptime(row['timestamp'], '%Y%m%d%H%M%S')
                .date()
                .isoformat()
                >= cutoff
            ):
                raise ValueError(
                    'Held-out APL capture cannot enter update feedback'
                )
            if cutoff and row['confirmed_at'][:10] >= cutoff:
                raise ValueError(
                    'APL confirmation arrived after the frozen training/replay period'
                )
            inserted = context.queue.insert_rs([row])
            total += inserted
            # Commit evidence before advancing the cursor or reporting success.
            files[str(path)] = checksum
            notify(
                context,
                'rs_received',
                path.name,
                inserted,
                1 - inserted,
                0,
                False,
                total=total,
            )
        except (ValueError, KeyError, OSError, ET.ParseError) as exc:
            issues.append(dict(source=str(path), error=str(exc)))
            notify(
                context, 'rs_received', path.name, 0, 0, 1, False, total=total
            )
    # Reconcile old saved cursors too: an unchanged file need not be reinserted
    # just to repair the displayed count after upgrading the adapter.
    state['rs_record_count'] = total
    return issues


def matches(meta, row):
    return (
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
    from apl_autotraining.nonchiprc.receiving.rs_evidence import prepare_meta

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
    # Repeated identical captures may have later confirmations, but conflicting
    # human labels require inspection instead of selecting a convenient revision.
    evidence = {}
    for r in rows:
        for item in r['labels']:
            key = item['physical_component']
            if key in evidence and evidence[key] != item:
                raise ValueError('Conflicting APL human labels')
            evidence[key] = item
    result = dict(
        min(rows, key=lambda r: r['received_at']),
        labels=list(evidence.values()),
    )
    return [result]


def truth(row, physical_component, board, unlisted_ok=False, meta=None):
    expected = (
        (meta or {})
        .get('rs_identity', {})
        .get('component_types', {})
        .get(physical_component)
    )
    for item in row['labels']:
        if (item['physical_component'], item['board']) == (
            physical_component,
            str(board),
        ):
            return (
                item['label'] if expected and item['type'] == expected else None
            )
    return None


def collect_candidates(aoi_facts, rs_facts, settings, issues):
    candidates = defaultdict(list)
    counts = Counter(xmls=len(aoi_facts), matched_xml=0, ok_rows=0, ng_rows=0)
    for fact in aoi_facts:
        matches_ = [
            r
            for r in rs_facts
            if r['product'] == fact['product']
            and r['station'] == fact['station']
            and r['time'] == fact['time']
            and r['capture_token'] == fact['capture_token']
        ]
        if matches_:
            counts['matched_xml'] += 1
        for comp in fact['components']:
            eligible = [
                (r, item)
                for r in matches_
                for item in r['labels']
                if item['physical_component'] == comp['physical_component']
                and item['type'] == comp['type']
            ]
            labels = {item['label'] for _, item in eligible}
            if len(labels) != 1:
                if len(labels) > 1:
                    issues.append(
                        dict(
                            kind='APL_LABEL_CONFLICT',
                            component=comp['physical_component'],
                        )
                    )
                continue
            label = next(iter(labels))
            counts['ok_rows' if label == 'OK' else 'ng_rows'] += 1
            rs = eligible[0][0]
            for light, refs in comp['refs'].items():
                if light not in settings['views']:
                    continue
                group = model_key(
                    comp['physical_component'], light, settings['grouping']
                )
                for source in refs:
                    candidates[(fact['product'], group)].append(
                        dict(
                            product=fact['product'],
                            base=comp['base'],
                            physical_component=comp['physical_component'],
                            board=comp['board'],
                            light=light,
                            group=group,
                            label=label,
                            time=fact['time'],
                            carrier=fact['carrier'],
                            source=source,
                            xml=fact['path'],
                            xml_sha256=fact['sha256'],
                            rs=rs['path'],
                            rs_sha256=rs['sha256'],
                        )
                    )
    return candidates, counts
