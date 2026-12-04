"""KS review boundary: Bak/legacy parsing, identity matching and fusion policy.

The generic receiver, collector and evaluators call this module's hooks.
All old semantic record IDs, collection facts and pairing fingerprints remain stable.
"""

from collections import Counter, defaultdict
from datetime import datetime
import csv
import math
from pathlib import Path
import re
from types import SimpleNamespace
import time
from common import atomic, component_name, digest as record_digest, now, read
from adapter_contract import digest, identity, timestamp, decode, file_stamp, read_stable, discovery_type

UUID = re.compile(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
collection_schema = 2


def parse_rs(raw):
    headers, rows, seen = {}, {}, False
    notices = []
    scrap = []
    packs = []
    columns = [
        'ComponentName',
        'ComponentType',
        'ErrCode',
        'ErrCode2',
        'Status1',
        'Status2',
    ]
    for line_number, line in enumerate(decode(raw).splitlines(), 1):
        line = line.strip()
        if not line or set(line) == {'-'}:
            continue
        if line.startswith('ComponentName'):
            if re.split(r'\s+', line) != columns or seen:
                raise ValueError('Unrecognized RS table header')
            seen = True
            continue
        if not seen:
            if line.startswith('[BSN]:'):
                boards = {}
                for item in line[6:].strip().split(';'):
                    if not item.strip():
                        continue
                    number, sn = item.split(':', 1)
                    number = str(int(number))
                    if number in boards:
                        raise ValueError('Duplicate RS BoardSN')
                    if not sn.strip():
                        notices.append('MISSING_BOARD_SN:' + number)
                        continue
                    boards[number] = sn.strip()
                if 'boards' in headers:
                    raise ValueError('Duplicate RS BSN header')
                headers['boards'] = boards
            elif ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                if key in headers:
                    raise ValueError('Duplicate RS header: ' + key)
                headers[key] = value.strip()
            else:
                raise ValueError(
                    f'Unrecognized RS header at line {line_number}'
                )
            continue
        if line.startswith('Pack;'):
            packs.extend(part for part in line.split(';')[1:] if part.strip())
            notices.append('PACK_FOOTER')
            continue
        fields = re.split(r'\s+', line)
        if fields and fields[0].upper().startswith('SCRAP@'):
            scrap.append(line)
            notices.append('SCRAP_NOT_COMPONENT_TRUTH')
            continue
        if len(fields) != 6:
            raise ValueError(f'Malformed RS row at line {line_number}')
        name = re.fullmatch(r'(.+)@(\d+)', fields[0])
        if not name:
            raise ValueError(
                f'Missing RS component/subboard at line {line_number}'
            )
        base, board = identity(name[1].upper()), str(int(name[2]))
        key = base + '@' + board
        if key in rows:
            raise ValueError('Duplicate/conflicting RS component: ' + key)
        rows[key] = dict(
            base=base,
            board=board,
            type=fields[1],
            err1=fields[2],
            err2=fields[3],
            status1=fields[4].upper(),
            status2=fields[5].upper(),
        )
    for name in (
        'Model',
        'Panel Barcode',
        'Inspect DateTime',
        'StationId',
        'boards',
    ):
        if name == 'boards':
            if name not in headers:
                raise ValueError('Missing RS BSN header')
        elif not headers.get(name):
            raise ValueError('Incomplete RS header: ' + name)
    if not seen:
        raise ValueError('Missing RS table')
    if packs and not headers['boards']:
        notices.append('PACK_WITHOUT_BOARD_MAPPING')
    return dict(
        product=identity(headers['Model']),
        time=timestamp(headers['Inspect DateTime']),
        station=headers['StationId'],
        panel_barcode=headers['Panel Barcode'],
        boards=headers['boards'],
        rows=rows,
        notices=notices,
        scrap=scrap,
        cycle_time=headers.get('CycleTime'),
    )


def parse_line(raw, source, line_number, received_at):
    fields = [
        next(csv.reader([part])) for part in raw.split(';') if part.strip()
    ]
    finals = [
        i
        for i, row in enumerate(fields)
        if row
        and row[0].strip().upper()
        in {'GOOD', 'OK', 'PASS', 'NG', 'FAIL', 'BAD'}
    ]
    if not finals:
        raise ValueError('No final RS status')
    last = finals[-1]
    row = fields[last]
    if len(row) < 8 or not re.fullmatch(r'\d{14}', row[4].strip()):
        raise ValueError('Malformed RS final row')
    product, timestamp, station = row[3].strip(), row[4].strip(), row[7].strip()
    if not product or not station:
        raise ValueError('Missing RS product/station')
    ng = set()
    for prefix in fields[:last]:
        if (
            len(prefix) < 11
            or prefix[3].strip() != product
            or prefix[4].strip() != timestamp
        ):
            raise ValueError('Malformed or mismatched RS prefix')
        physical, board = component_name(prefix[0]), component_name(prefix[10])
        identity = re.fullmatch(r'(.+)_(\d+)', physical)
        if (
            not board.isdigit()
            or not identity
            or int(identity.group(2)) != int(board)
        ):
            raise ValueError('KS RS component/board mismatch')
        ng.add((physical, str(int(board))))
    status = row[0].strip().upper()
    if not ng and status not in {'GOOD', 'OK', 'PASS'}:
        raise ValueError('NG panel has no component-level labels')
    semantic = dict(
        product=product,
        timestamp=timestamp,
        station=station,
        status=status,
        ng=sorted(ng),
    )
    return dict(
        **semantic,
        record_id=record_digest(semantic),
        received_at=received_at,
        reference_id=f'{source}:{line_number}',
        raw_sha256=record_digest(raw),
    )


def parser():
    return SimpleNamespace(
        parse_rs=parse_rs,
        file_stamp=file_stamp,
        read_stable=read_stable,
        discovery_type=discovery_type,
    )


def options(settings):
    selected = settings.get('rs_adapter', 'legacy')
    if selected == 'ks':
        value = settings.get('rs_adapter_options', {}).get('ks', {})
        if not isinstance(value, dict):
            raise ValueError('rs_adapter_options.ks must be an object')
        mode = value.get('format', 'bak')
        if mode not in {'bak', 'legacy'}:
            raise ValueError('KS RS format must be bak or legacy')
        inherited = settings.get('rs_adapter_options', {}).get(mode, {})
        if not isinstance(inherited, dict):
            raise ValueError('Invalid inherited KS RS options')
        value = dict(
            inherited, **{k: v for k, v in value.items() if k != 'format'}
        )
    else:
        mode = selected
        value = settings.get('rs_adapter_options', {}).get('bak', {})
    return mode, value


def input_suffix(settings):
    return '_panel.txt' if options(settings)[0] == 'bak' else '.txt'


def waiting_files(state):
    return any(
        not value.get('committed')
        for value in state.get('rs_bak_files', {}).values()
    )


def collection_options(settings):
    mode, value = options(settings)
    if mode != 'bak':
        raise ValueError(
            'KS initial OK collector requires explicit Bak review records'
        )
    return value


def parse_collection(raw, path=None, settings=None):
    collection_options(settings or {'rs_adapter': 'bak'})
    return parse_rs(raw)


def collection_suffix(settings):
    collection_options(settings)
    return '_panel.txt'


def scan_legacy(context, state):
    from rs_stream import scan_rs_stream

    return scan_rs_stream(context, state)


def scan(context, state, **kwargs):
    if options(context.settings)[0] == 'legacy':
        return scan_legacy(context, state)
    return scan_bak(context, state, **kwargs)


def validate(settings):
    mode, value = options(settings)
    if mode == 'legacy':
        return {}
    if not isinstance(value, dict):
        raise ValueError('KS RS options must be an object')
    mapping = value.get('station_map', {})
    if not isinstance(mapping, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v
        for k, v in mapping.items()
    ):
        raise ValueError('bak.station_map must map XML station -> RS station')
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(
            'bak.station_map must be unambiguous: one RS station per XML station'
        )
    delay = float(value.get('stable_seconds', 2))
    if not math.isfinite(delay) or delay < 0:
        raise ValueError('bak.stable_seconds must be finite and nonnegative')
    return value


def normalize(raw, source, received_at, settings):
    parsed = parser().parse_rs(raw)
    options = validate(settings)
    inverse = {v: k for k, v in options.get('station_map', {}).items()}
    station = inverse.get(parsed['station'], parsed['station'])
    labels, unknown = [], []
    for key, row in sorted(parsed['rows'].items()):
        missing_board = row['board'] not in parsed['boards']
        label = (
            'OK'
            if row['status2'] == 'RPASS' and row['err2'] == '00'
            else 'NG'
            if row['status2'] == 'REPAIR' and row['err2'] != '00'
            else None
        )
        item = dict(
            physical_component=row['base'] + '_' + row['board'],
            board=row['board'],
            type=row['type'],
            status2=row['status2'],
            err2=row['err2'],
        )
        if label is None or missing_board:
            unknown.append(item)
        else:
            labels.append(dict(item, label=label))
    semantic = dict(
        product=parsed['product'],
        station=station,
        timestamp=parsed['time']
        .replace('-', '')
        .replace(':', '')
        .replace(' ', ''),
        status='EXPLICIT',
        label_mode='explicit',
        rs_adapter='bak',
        labels=labels,
        identity=dict(
            boards=parsed['boards'], panel_barcode=parsed['panel_barcode']
        ),
        original_station=parsed['station'],
        unrecognized_labels=unknown,
        ng=sorted(
            [
                [r['physical_component'], r['board']]
                for r in labels
                if r['label'] == 'NG'
            ]
        ),
    )
    # Optional corroboration stays outside the original semantic ID. Existing
    # records/deduplication and every ordinary one-to-one identity remain stable.
    return dict(
        semantic,
        record_id=record_digest(semantic),
        received_at=received_at,
        reference_id=str(source),
        raw_sha256=record_digest(raw.hex()),
        cycle_time=parsed.get('cycle_time'),
    )


def scan_bak(context, state, *, clock=None):
    options = validate(context.settings)
    clock = time.time() if clock is None else clock
    root = context.source('rs_source')
    if not root.is_dir():
        raise FileNotFoundError('RS source is unavailable: ' + str(root))
    signature = record_digest(options)
    cache = state.setdefault('rs_bak_files', {})
    per_file = state.setdefault('rs_bak_issues', {})
    legacy_file = context.state / 'rs_records.json'
    if context.settings.get('multi_product'):
        if not state.get('rs_sqlite_migrated'):
            old = read(legacy_file, {})
            if '_storage' not in old:
                context.queue.insert_rs(list(old.values()))
            state['rs_sqlite_migrated'] = True
        records = None
    else:
        records = read(legacy_file, {})
    discovery = parser().discovery_type()(
        context.state / 'rs_discovery',
        [root],
        '_panel.txt',
        context.settings.get('source_scan', {'enabled': False}),
        clock=clock,
    )
    present = set()
    for path in discovery.scan():
        key = str(path.resolve())
        present.add(key)
        try:
            stamp = parser().file_stamp(path)
            old = cache.get(key, {})
            same = old.get('stamp') == stamp and old.get('options') == signature
            if same and old.get('committed'):
                discovery.finish(path)
                continue
            if not same:
                old = dict(stamp=stamp, options=signature, first_seen=clock)
                cache[key] = old
                per_file.pop(key, None)
            if clock - old['first_seen'] < float(
                options.get('stable_seconds', 2)
            ):
                continue
            raw, after = parser().read_stable(path)
            if after != stamp:
                continue
            record = normalize(raw, key, now(), context.settings)
            if not (
                record['product'] == context.product
                or context.settings.get('accept_unknown_products')
                or record['product'] in context.settings.get('products', {})
            ):
                old['committed'] = True
                discovery.finish(path)
                continue
            if records is None:
                inserted = context.queue.insert_rs([record])
                total = context.queue.rs_count()
            else:
                inserted = int(record['record_id'] not in records)
                records.setdefault(record['record_id'], record)
                atomic(legacy_file, records)
                total = len(records)
            # Commit records before advancing the file cursor. Re-reading after
            # a receiver exit is safe because record_id ignores paths/arrival time.
            old['committed'] = True
            discovery.finish(path)
            cache.pop(key, None)
            per_file.pop(key, None)
            from runtime_console import notify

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
        except (OSError, ValueError, KeyError) as exc:
            per_file[key] = [dict(source=key, error=str(exc))]
            if isinstance(exc, OSError):
                discovery.retry(path)
            else:
                discovery.finish(path, str(exc))
    # Bad evidence is quarantined, not silently relabelled and not a global update blocker.
    diagnostics = dict(
        quarantined=discovery.issues(),
        checked_files=discovery.checked_files,
        visited_directories=discovery.visited_directories,
    )
    previous = read(context.state / 'rs_discovery_report.json', {})
    if previous != diagnostics:
        atomic(context.state / 'rs_discovery_report.json', diagnostics)
    discovery.close()
    total = context.queue.rs_count() if records is None else len(records)
    if records is None:
        atomic(
            legacy_file,
            dict(
                _storage='sqlite', database=str(context.queue.path), count=total
            ),
        )
    state['rs_record_count'] = total
    return []


def matches(meta, record):
    if (
        record.get('product'),
        record.get('station'),
        record.get('timestamp'),
    ) != (meta['product'], meta['rs_station'], meta['timestamp']):
        return False
    if record.get('label_mode') != 'explicit':
        return True
    identity = meta.get('rs_identity', {})
    actual = identity.get('boards', {})
    boards = record.get('identity', {}).get('boards', {})
    same = 0
    if not boards or not actual:
        return False
    for board, sn in boards.items():
        observed = actual.get(board, '')
        if sn and sn == observed:
            same += 1
        elif not UUID.fullmatch(observed):
            return False
    return bool(
        same
        or actual.get('101') == record.get('identity', {}).get('panel_barcode')
    )


def _fused(meta, records):
    from rs_pairing import resolve, digest

    identity = meta.get('rs_identity', {})
    components = {}
    try:
        for physical, part in identity.get('component_types', {}).items():
            base, board = physical.rsplit('_', 1)
            board = str(int(board))
            components[base.upper() + '@' + board] = dict(
                base=base.upper(), board=board, type=part
            )
        xml = dict(
            product=meta['product'],
            time=meta['timestamp'],
            station=meta['rs_station'],
            boards=identity.get('boards', {}),
            components=components,
            cycle_time=identity.get('cycle_time'),
        )
        fragments = []
        for record in records:
            rows = {}
            for row in [
                *record.get('labels', []),
                *record.get('unrecognized_labels', []),
            ]:
                base, physical_board = row['physical_component'].rsplit('_', 1)
                board = str(int(row['board']))
                key = base.upper() + '@' + board
                if str(int(physical_board)) != board or key in rows:
                    raise ValueError('Conflicting RS component identity')
                rows[key] = dict(row, base=base.upper(), board=board)
            fragments.append(
                dict(
                    product=record['product'],
                    time=record['timestamp'],
                    station=record['station'],
                    boards=record.get('identity', {}).get('boards', {}),
                    rows=rows,
                    cycle_time=record.get('cycle_time'),
                )
            )
    except (KeyError, TypeError, ValueError):
        meta['_rs_fusion'] = dict(status='INVALID_LAYOUT')
        return None
    resolution = resolve(xml, fragments)
    meta['_rs_fusion'] = resolution
    if resolution['status'] != 'UNIQUE':
        return None
    labels, unknown, boards = [], [], {}
    trace = dict(
        policy=resolution['policy'],
        status='UNIQUE',
        mappings=resolution['mappings'],
        cycle_checked=resolution['cycle_checked'],
        sources=[
            dict(
                record_id=r['record_id'],
                reference_id=r['reference_id'],
                raw_sha256=r.get('raw_sha256'),
                panel_barcode=r.get('identity', {}).get('panel_barcode'),
            )
            for r in records
        ],
    )
    if resolution['policy'] == 'unique-explicit-row-mapping-v1':
        trace.update(
            excluded_rows=resolution['excluded_rows'],
            rejected_records=resolution['rejected_records'],
        )
    meta['_rs_fusion'] = dict(resolution, sources=trace['sources'])
    for item in resolution['mappings']:
        record, fragment = (
            records[item['record_index']],
            fragments[item['record_index']],
        )
        for local, global_board in item['boards'].items():
            boards[global_board] = fragment['boards'][local]
        for key in item.get('row_keys', fragment['rows']):
            row = fragment['rows'][key]
            board = item['boards'][row['board']]
            value = dict(
                row,
                board=board,
                physical_component=row['base'] + '_' + board,
                source_board=row['board'],
                source_physical_component=row['physical_component'],
                source_record_id=record['record_id'],
                source_reference_id=record['reference_id'],
            )
            (labels if value.get('label') in {'OK', 'NG'} else unknown).append(
                value
            )
    fingerprint = dict(
        policy=resolution['policy'],
        product=meta['product'],
        timestamp=meta['timestamp'],
        station=meta['rs_station'],
        xml_identity=identity,
        source_ids=[r['record_id'] for r in records],
        mappings=resolution['mappings'],
    )
    return dict(
        product=meta['product'],
        timestamp=meta['timestamp'],
        station=meta['rs_station'],
        status='EXPLICIT',
        label_mode='explicit',
        rs_adapter='bak',
        labels=labels,
        unrecognized_labels=unknown,
        identity=dict(boards=boards, panel_barcode=''),
        ng=sorted(
            [
                [r['physical_component'], r['board']]
                for r in labels
                if r['label'] == 'NG'
            ]
        ),
        record_id='fused:' + digest(fingerprint),
        reference_id='; '.join(r['reference_id'] for r in records),
        raw_sha256=digest([r.get('raw_sha256') for r in records]),
        received_at=max(
            (r['received_at'] for r in records),
            key=lambda v: datetime.fromisoformat(v).timestamp(),
        ),
        rs_pairing=trace,
        source_records=records,
    )


def accepted(meta, records, snapshot_xml=None, *, asof=None):
    from rs_evidence import original_records, prepare_meta

    records = original_records(records)
    if asof is not None:
        records = [
            r
            for r in records
            if datetime.fromisoformat(r['received_at']).timestamp() <= asof
        ]
    if any(r.get('label_mode') == 'explicit' for r in records):
        prepare_meta(meta, snapshot_xml)
    direct = [record for record in records if matches(meta, record)]
    from rs_pairing import covers_components

    expected = meta.get('rs_identity', {}).get('component_types', {})
    if direct and (
        not expected
        or any(
            r.get('label_mode') != 'explicit'
            or covers_components(
                expected,
                {
                    row['physical_component']: row.get('type')
                    for row in [
                        *r.get('labels', []),
                        *r.get('unrecognized_labels', []),
                    ]
                },
            )
            for r in direct
        )
    ):
        return direct  # Complete ordinary matches/conflicts stay unchanged.
    if meta.get('_rs_fusion_allowed') is False:
        return direct
    fragments = [
        r
        for r in records
        if r.get('rs_adapter') == 'bak'
        and r.get('label_mode') == 'explicit'
        and (r.get('product'), r.get('station'), r.get('timestamp'))
        == (meta['product'], meta['rs_station'], meta['timestamp'])
    ]
    if not fragments:
        return direct
    fragments.sort(
        key=lambda r: r['record_id']
    )  # Deterministic search order, not board assignment.
    merged = _fused(meta, fragments)
    if merged is None:
        attempt = meta.get('_rs_fusion', {}).get('explicit_row_attempt', {})
        ambiguous = {
            fragments[item['record_index']]['record_id']
            for item in attempt.get('rejected_records', [])
            if item['reason'] == 'AMBIGUOUS_SERIAL_BLOCK'
        }
        direct = [r for r in direct if r['record_id'] not in ambiguous]
    if (
        merged is not None
        and len(direct) == 1
        and merged['rs_pairing']['policy'] == 'unique-explicit-row-mapping-v1'
    ):

        def confirmed(record):
            return {
                (r['physical_component'], r['board'], r['type'], r['label'])
                for r in record.get('labels', [])
                if expected.get(r['physical_component']) == r.get('type')
            }

        if confirmed(merged) == confirmed(direct[0]):
            return direct  # No newly confirmed row: preserve original identity/order.
    # Missing/unconfirmed components never acquire an implicit OK label.
    return [merged] if merged is not None else direct


def truth(record, physical_component, board, *, unlisted_ok=True, meta=None):
    key = (str(physical_component), str(board))
    if record.get('label_mode') == 'explicit':
        for row in record.get('labels', []):
            if (row['physical_component'], row['board']) != key:
                continue
            # The new format explicitly identifies the part type. Missing or
            # mismatched XML type is not permission to label a different image.
            expected = (
                (meta or {})
                .get('rs_identity', {})
                .get('component_types', {})
                .get(key[0])
            )
            if not expected or expected != row.get('type'):
                return None
            return row['label'] if row.get('label') in {'OK', 'NG'} else None
        return None  # Never promote an unlisted new-RS component to OK.
    ng = {tuple(map(str, pair)) for pair in record.get('ng', [])}
    return 'NG' if key in ng else 'OK' if unlisted_ok else None


def model_key(row, settings):
    name = row['base']
    if settings['grouping'] == 'per_board':
        name += '@' + row['board']
    return name + '__' + row['light']


def corroborates(xml, rs, settings):
    if (
        settings['station_map'].get(xml['station'], xml['station'])
        != rs['station']
    ):
        return False
    if not rs['boards']:
        return False
    identical = 0
    for board, sn in rs['boards'].items():
        actual = xml['boards'].get(board, '')
        if sn == actual:
            identical += 1
        elif not UUID.fullmatch(actual):
            return False
    return bool(identical or xml['boards'].get('101') == rs['panel_barcode'])


def pairing_module():
    import rs_pairing

    return rs_pairing


def fused_record(xml, records, settings):
    mapped_xml = dict(
        xml, station=settings['station_map'].get(xml['station'], xml['station'])
    )
    result = pairing_module().resolve(mapped_xml, records)
    if result['status'] != 'UNIQUE':
        return None, result
    evidence = [
        dict(
            path=r['path'], sha256=r['sha256'], panel_barcode=r['panel_barcode']
        )
        for r in records
    ]
    trace = dict(
        policy=result['policy'],
        status='UNIQUE',
        sources=evidence,
        mappings=result['mappings'],
        cycle_checked=result['cycle_checked'],
    )
    if result['policy'] == 'unique-explicit-row-mapping-v1':
        trace.update(
            excluded_rows=result['excluded_rows'],
            rejected_records=result['rejected_records'],
        )
    merged = dict(
        product=xml['product'],
        time=xml['time'],
        station=mapped_xml['station'],
        path='fused:' + digest(trace),
        panel_barcode='',
        boards={},
        rows={},
        row_evidence={},
        pairing=trace,
        paired_paths=[r['path'] for r in records],
    )
    for item in result['mappings']:
        r = records[item['record_index']]
        for local, global_board in item['boards'].items():
            merged['boards'][global_board] = r['boards'][local]
        for source_key in item.get('row_keys', r['rows']):
            row = r['rows'][source_key]
            board = item['boards'][row['board']]
            key = row['base'] + '@' + board
            merged['rows'][key] = dict(row, board=board)
            merged['row_evidence'][key] = dict(
                path=r['path'],
                sha256=r['sha256'],
                panel_barcode=r['panel_barcode'],
                original_board=row['board'],
            )
    return merged, result


def collect_candidates(xmls, records, settings, issues):
    by_time = defaultdict(list)
    unique, duplicates = {}, 0
    for rs in records:
        semantic = {
            k: rs[k]
            for k in (
                'product',
                'time',
                'station',
                'panel_barcode',
                'boards',
                'rows',
            )
        }
        key = digest(semantic)
        if key in unique:
            duplicates += 1
            continue
        unique[key] = rs
        by_time[rs['product'], rs['time']].append(rs)
    pairs, reverse, candidates = {}, defaultdict(list), defaultdict(list)
    acquisition_count = Counter(
        (
            x['product'],
            x['time'],
            settings['station_map'].get(x['station'], x['station']),
        )
        for x in xmls
    )
    fusion_counts = Counter()
    for index, xml in enumerate(xmls):
        options = [
            rs
            for rs in by_time.get((xml['product'], xml['time']), [])
            if corroborates(xml, rs, settings)
        ]
        expected = {
            key: comp['type'] for key, comp in xml['components'].items()
        }
        complete = any(
            pairing_module().covers_components(
                expected,
                {key: row.get('type') for key, row in rs['rows'].items()},
            )
            for rs in options
        )
        # Keep complete ordinary matches unchanged. Partial direct evidence
        # may be only the first fragment of a larger physical acquisition.
        if not options or (expected and not complete):
            station = settings['station_map'].get(
                xml['station'], xml['station']
            )
            fragments = [
                r
                for r in by_time.get((xml['product'], xml['time']), [])
                if r['station'] == station
            ]
            if fragments:
                if acquisition_count[xml['product'], xml['time'], station] != 1:
                    resolution = dict(status='AMBIGUOUS_XML_ACQUISITION')
                    merged = None
                else:
                    merged, resolution = fused_record(xml, fragments, settings)
                if len(fragments) > 1:
                    fusion_counts['fusion_' + resolution['status'].lower()] += 1
                if merged is not None:

                    def confirmed(record):
                        return {
                            (key, row['type'], row['status2'], row['err2'])
                            for key, row in record['rows'].items()
                            if expected.get(key) == row.get('type')
                            and (
                                (
                                    row['status2'] == 'RPASS'
                                    and row['err2'] == '00'
                                )
                                or (
                                    row['status2'] == 'REPAIR'
                                    and row['err2'] != '00'
                                )
                            )
                        }

                    same = (
                        len(options) == 1
                        and resolution['policy']
                        == 'unique-explicit-row-mapping-v1'
                        and confirmed(options[0]) == confirmed(merged)
                    )
                    if not same:
                        options = [merged]
                        if len(fragments) == 1:
                            fusion_counts['fusion_unique'] += 1
                elif len(fragments) > 1:
                    issues.append(
                        dict(
                            kind='RS_FUSION_' + resolution['status'],
                            xml=xml['path'],
                            product=xml['product'],
                            time=xml['time'],
                            rs=[r['path'] for r in fragments],
                        )
                    )
                if merged is None:
                    attempt = resolution.get('explicit_row_attempt', {})
                    ambiguous = {
                        fragments[item['record_index']]['path']
                        for item in attempt.get('rejected_records', [])
                        if item['reason'] == 'AMBIGUOUS_SERIAL_BLOCK'
                    }
                    options = [r for r in options if r['path'] not in ambiguous]
        if len(options) != 1:
            issues.append(
                dict(
                    kind='NO_EXACT_RS' if not options else 'AMBIGUOUS_RS',
                    xml=xml['path'],
                    product=xml['product'],
                    time=xml['time'],
                    candidate_count=len(options),
                )
            )
            continue
        rs = options[0]
        pairs[index] = rs
        for path in rs.get('paired_paths', [rs['path']]):
            reverse[path].append(index)
    counts = Counter(
        xmls=len(xmls), rs_records=len(records), duplicate_rs_files=duplicates
    )
    counts.update(fusion_counts)
    for index, rs in pairs.items():
        xml = xmls[index]
        if any(
            len(reverse[path]) != 1
            for path in rs.get('paired_paths', [rs['path']])
        ):
            issues.append(
                dict(kind='AMBIGUOUS_XML', xml=xml['path'], rs=rs['path'])
            )
            continue
        counts['matched_xml'] += 1
        for key, row in rs['rows'].items():
            comp = xml['components'].get(key)
            if row['board'] not in rs['boards']:
                issues.append(
                    dict(kind='MISSING_BOARD_SN', rs=rs['path'], component=key)
                )
                continue
            if not comp or not comp['type'] or comp['type'] != row['type']:
                issues.append(
                    dict(
                        kind='COMPONENT_OR_TYPE_MISMATCH',
                        xml=xml['path'],
                        rs=rs['path'],
                        component=key,
                    )
                )
                continue
            label = (
                'OK'
                if row['status2'] == 'RPASS' and row['err2'] == '00'
                else 'NG'
                if row['status2'] == 'REPAIR' and row['err2'] != '00'
                else None
            )
            if label is None:
                counts['unrecognized_label_rows'] += 1
                issues.append(
                    dict(
                        kind='UNRECOGNIZED_LABEL',
                        rs=rs['path'],
                        component=key,
                        status2=row['status2'],
                        err2=row['err2'],
                    )
                )
                continue
            counts[label.lower() + '_rows'] += 1
            for light in settings['views']:
                names = comp['refs'].get(light, [])
                if len(names) != 1:
                    issues.append(
                        dict(
                            kind='NO_LIGHT_REFERENCE'
                            if not names
                            else 'AMBIGUOUS_LIGHT',
                            xml=xml['path'],
                            component=key,
                            light=light,
                        )
                    )
                    continue
                source = (
                    Path(xml.get('image_root', Path(xml['path']).parent))
                    / names[0]
                ).resolve()
                if (
                    source.parent
                    != Path(
                        xml.get('image_root', Path(xml['path']).parent)
                    ).resolve()
                ):
                    issues.append(
                        dict(kind='IMAGE_OUTSIDE_PANEL', source=str(source))
                    )
                    continue
                source_rs = rs.get('row_evidence', {}).get(key, rs)
                item = dict(
                    product=xml['product'],
                    base=row['base'],
                    board=row['board'],
                    light=light,
                    label=label,
                    time=xml['time'],
                    carrier=xml['carrier'],
                    board_sn=xml['boards'].get(row['board']),
                    type=row['type'],
                    source=str(source),
                    xml=xml['path'],
                    xml_sha256=xml['sha256'],
                    rs=source_rs['path'],
                    rs_sha256=source_rs['sha256'],
                    panel_barcode=source_rs['panel_barcode'],
                    status2=row['status2'],
                    err2=row['err2'],
                )
                if rs.get('pairing'):
                    item['rs_pairing'] = rs['pairing']
                    item['rs_original_board'] = source_rs['original_board']
                    item['rs_board_sn'] = rs['boards'][row['board']]
                item['group'] = model_key(item, settings)
                candidates[item['product'], item['group']].append(item)
                counts[label.lower() + '_image_candidates'] += 1
    counts['unmatched_xml'] = len(xmls) - counts['matched_xml']
    counts['unmatched_rs_records'] = len(unique) - sum(
        len(v) == 1 for v in reverse.values()
    )
    return candidates, counts
