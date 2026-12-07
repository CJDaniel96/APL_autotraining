"""Prepare only the old replay manifest's raw images and capture-only XML."""

import csv
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from apl_autotraining.contracts.tri_contract import (
    light_name,
    map_relative,
    safe_child,
)
from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    atomic,
    digest,
    read,
    sha,
)
from apl_autotraining.nonchiprc.receiving.apl_io import header, time_value


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def prepare(program=None):
    program = program or layout.engine_root()
    settings = read(program / 'config/deployment.json')
    tri = read(program / 'config/tri_integration.json')
    data = Path(settings['data_root'])
    base = program.parent
    source = base / '_finalv15_APL_data/dataset/manifests/replay.csv'
    rows = load_csv(source)
    initial = load_csv(data / 'dataset/baseline_85_55/initial_manifest.csv')
    ready = {}
    initial_events = set()
    initial_hashes = set()
    for r in initial:
        key = (r['product'], r['model_key'])
        ready[key] = max(
            ready.get(key, ''), r['confirm_time'].replace('/', '-')
        )
        initial_events.add(
            (r['product'], r['component'], r['light'], r['capture_time'])
        )
        initial_hashes.add((r['product'], r['model_key'], r['crop_sha256']))
    documents = defaultdict(list)
    events = set()
    for r in rows:
        event = (r['product'], r['component'], r['light'], r['capture_time'])
        if event in events:
            raise ValueError('Duplicate aligned replay event')
        events.add(event)
        if not r['capture_time'] > ready[(r['product'], r['model_key'])]:
            raise ValueError('Replay precedes initial readiness')
        if (
            event in initial_events
            or (r['product'], r['model_key'], r['crop_sha256'])
            in initial_hashes
        ):
            raise ValueError('Training image entered replay')
        if not r['capture_time'][:10] < '2026-09-17':
            raise ValueError('Heldout capture entered replay')
        documents[r['source_xml']].append(r)
    if len(rows) != 9652:
        raise ValueError(
            'Old replay manifest changed; inspect before preparing'
        )
    inputs = data / 'replay_inputs'
    index_root = data / 'dataset/aligned'
    index_root.mkdir(parents=True, exist_ok=True)
    captures = {}
    reviews = defaultdict(list)
    days = defaultdict(Counter)
    withheld = []
    copied = set()
    raw_bytes = 0
    xml_count = 0
    for original, items in sorted(documents.items()):
        xml = Path(original)
        if sha(xml) != items[0]['source_xml_sha256']:
            raise ValueError('Historical source XML changed')
        root = ET.parse(xml).getroot()
        meta = header(root)
        wanted = {(r['component'], r['light']): r for r in items}
        found = set()
        for board in root.findall('./Board'):
            for comp in list(board.findall('./Component')):
                keep_paths = set()
                for refs in comp.findall('./CompImage'):
                    for image in list(refs.findall('./Image')):
                        key = (comp.attrib['CompName'], light_name(image, tri))
                        if key not in wanted:
                            refs.remove(image)
                            continue
                        if key in found:
                            raise ValueError('Repeated selected image light')
                        found.add(key)
                        row = wanted[key]
                        if comp.get('Type', '') != row['type']:
                            raise ValueError('Source Type changed')
                        relative = map_relative(image.attrib['PicPath'])
                        source_image = Path(row['source_image'])
                        if not source_image.is_file():
                            raise FileNotFoundError(source_image)
                        checksum = sha(source_image)
                        if (
                            row.get('raw_sha256')
                            and row['raw_sha256'] != checksum
                        ):
                            raise ValueError('Source raw image changed')
                        row['_raw_sha256'] = checksum
                        destination = safe_child(
                            inputs / meta['production_date'] / 'AOI', relative
                        )
                        if destination not in copied:
                            destination.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            if destination.exists():
                                if sha(destination) != checksum:
                                    raise ValueError(
                                        'Conflicting prepared raw image'
                                    )
                            else:
                                shutil.copy2(source_image, destination)
                            if sha(destination) != checksum:
                                raise ValueError('Raw copy hash mismatch')
                            copied.add(destination)
                            raw_bytes += source_image.stat().st_size
                        keep_paths.add(image.attrib['PicPath'])
                if not comp.findall('./CompImage/Image'):
                    board.remove(comp)
                    continue
                for window in list(comp.findall('./Window')):
                    if window.get('PicPath') not in keep_paths:
                        comp.remove(window)
        if found != set(wanted):
            raise ValueError('Missing selected reference in source XML')
        for node in root.iter():
            for key in (
                'ConfirmTime',
                'ConfirmDefect',
                'Status',
                'AI_result',
                'AI_Version',
            ):
                node.attrib.pop(key, None)
        meta = header(root)
        raw = ET.tostring(root, encoding='utf-8', xml_declaration=True)
        destination = inputs / meta['production_date'] / 'AOI/XML' / xml.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.read_bytes() != raw:
            raise ValueError('Prepared XML changed')
        destination.write_bytes(raw)
        if meta['delivery_id'] in captures:
            raise ValueError('Duplicate prepared capture identity')
        captures[meta['delivery_id']] = dict(
            sha256=sha(destination),
            product=meta['product'],
            timestamp=meta['timestamp'],
            images=len(items),
            file=str(destination),
        )
        days[meta['production_date']]['aoi_images'] += len(items)
        days[meta['production_date']]['aoi_xmls'] += 1
        for row in items:
            confirm = (
                time_value(row['confirm_time'])
                .replace(tzinfo=TAIPEI)
                .isoformat()
            )
            record = dict(
                id=digest(
                    [meta['delivery_id'], row['component'], row['light']]
                ),
                product=meta['product'],
                station=meta['station'],
                timestamp=meta['timestamp'],
                capture_token=meta['delivery_id'],
                capture_xml_sha256=sha(destination),
                physical_component=row['component'],
                board=row['component'].rsplit('_', 1)[-1],
                type=row['type'],
                light=row['light'],
                model_key=row['model_key'],
                label=row['label'],
                confirmed_at=confirm,
                expected_crop_sha256=row['crop_sha256'],
                raw_sha256=row['_raw_sha256'],
            )
            if confirm[:10] >= '2026-09-17':
                withheld.append(record)
                continue
            reviews[confirm[:10]].append(record)
            days[confirm[:10]]['review_images'] += 1
        xml_count += 1
        if xml_count % 500 == 0:
            print(
                f'PREPARE aligned: {xml_count}/{len(documents)} XML, {len(copied)} raw images',
                flush=True,
            )
    atomic(
        index_root / 'guard.json',
        dict(schema=1, captures=captures, source_manifest_sha256=sha(source)),
    )
    review_files = {}
    for day, records in sorted(reviews.items()):
        path = inputs / day / 'REVIEW/reviews.json'
        atomic(
            path,
            dict(
                schema=1,
                day=day,
                records=sorted(
                    records, key=lambda r: (r['confirmed_at'], r['id'])
                ),
            ),
        )
        review_files[day] = dict(
            path=str(path), sha256=sha(path), images=len(records)
        )
    atomic(index_root / 'reviews_index.json', dict(schema=1, days=review_files))
    atomic(index_root / 'withheld_reviews.json', dict(records=withheld))
    days['2026-07-01']  # Explicitly document the old empty first day.
    with (inputs / 'daily_counts.csv').open(
        'w', encoding='utf-8-sig', newline=''
    ) as stream:
        w = csv.DictWriter(
            stream,
            fieldnames=['day', 'aoi_images', 'aoi_xmls', 'review_images'],
        )
        w.writeheader()
        w.writerows(
            dict(
                day=day,
                **{
                    k: counts.get(k, 0)
                    for k in ['aoi_images', 'aoi_xmls', 'review_images']
                },
            )
            for day, counts in sorted(days.items())
        )
    result = dict(
        status='READY',
        source_manifest=str(source),
        source_manifest_sha256=sha(source),
        images=len(rows),
        captures=len(captures),
        raw_files=len(copied),
        raw_bytes=raw_bytes,
        review_images=sum(map(len, reviews.values())),
        withheld_late_reviews=len(withheld),
        initial_images_excluded=True,
        readiness_rule='capture_time > max(initial eight confirm_time)',
        input_root=str(inputs),
        days={day: dict(c) for day, c in sorted(days.items())},
    )
    atomic(index_root / 'ready.json', result)
    tri['aligned_replay'] = dict(
        guard='dataset/aligned/guard.json',
        guard_sha256=sha(index_root / 'guard.json'),
    )
    atomic(program / 'config/tri_integration.json', tri)
    settings['aligned_replay'] = dict(
        reviews_index='dataset/aligned/reviews_index.json',
        reviews_index_sha256=sha(index_root / 'reviews_index.json'),
        holdout_start='2026-09-17',
    )
    atomic(program / 'config/deployment.json', settings)
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    'status',
                    'images',
                    'captures',
                    'raw_files',
                    'review_images',
                    'withheld_late_reviews',
                ]
            },
            indent=2,
        )
    )
    return result


if __name__ == '__main__':
    prepare()
