"""Prepare XML + original MAP images for manual live-style delivery; no model work."""

import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.deployment.data_root_bootstrap import atomic_copy, load
from apl_autotraining.nonchiprc.deployment.common import atomic, sha
from apl_autotraining.nonchiprc.receiving.apl_io import header, image_key


def verified_copy(source, target, expected=None):
    source, target = Path(source), Path(target)
    checksum = sha(source)
    if expected and checksum != expected:
        raise ValueError('Prepared source changed: ' + str(source))
    if target.exists():
        if sha(target) != checksum:
            raise ValueError('Delivery copy changed: ' + str(target))
    else:
        atomic_copy(source, target)
        if sha(target) != checksum:
            raise ValueError('Copied original image differs: ' + str(target))
    return checksum


def prepare():
    settings = load(layout.engine_root() / 'config/deployment.json')
    base = Path(settings['data_root']) / 'dataset'
    prepared = load(base / 'prepared.json')
    if prepared.get('status') != 'READY':
        raise ValueError('Existing selected dataset must be READY')
    output = base / 'live_replay'
    output.mkdir(parents=True, exist_ok=True)
    cutoff = load(layout.engine_root() / 'config/apl_test.json')[
        'holdout_start'
    ]
    schedule = load(base / 'replay/schedule.json')['records']
    with (base / 'manifests/replay.csv').open(
        encoding='utf-8-sig', newline=''
    ) as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        if row['capture_time'][:10] >= cutoff:
            raise ValueError('Heldout image cannot enter a live replay package')
        groups[row['source_xml']].append(row)
    # Identity is preserved by the prepared capture XML, not its location/name.
    captures = {}
    for source, items in groups.items():
        meta = header(ET.parse(source).getroot())
        token = meta['delivery_id']
        if token in captures:
            raise ValueError('Duplicate original capture token')
        captures[token] = items
    days = defaultdict(
        lambda: dict(aoi_xml=0, raw_images=0, raw_bytes=0, rs_xml=0)
    )
    image_manifest = []
    new_schedule = []
    withheld = []
    for index, event in enumerate(schedule, 1):
        if event['capture_time'][:10] >= cutoff:
            raise ValueError('Heldout capture in schedule')
        source = Path(event['aoi'])
        if sha(source) != event['aoi_sha256']:
            raise ValueError('Prepared AOI XML changed: ' + str(source))
        tree = ET.parse(source)
        meta = header(tree.getroot())
        token = meta['delivery_id']
        items = captures[token]
        lookup = {(r['component'], r['light']): r for r in items}
        day = event['capture_time'][:10]
        package = output / 'aoi' / day
        referenced = set()
        for comp in tree.getroot().findall('./Board/Component'):
            for node in comp.findall('./CompImage/Image'):
                relative = image_key(node.attrib['PicPath'])
                light = relative.stem.rsplit('_', 1)[-1].lower()
                key = (comp.attrib['CompName'], light)
                if key not in lookup:
                    raise ValueError(
                        'Unexpected image entered the selected replay scope'
                    )
                row = lookup[key]
                original = Path(row['source_image'])
                if image_key(original) != relative:
                    raise ValueError(
                        'Original image does not match its XML MAP path'
                    )
                target = package / 'MAP' / relative
                checksum = verified_copy(original, target)
                image_manifest.append(
                    dict(
                        product=row['product'],
                        component=row['component'],
                        light=light,
                        capture_time=row['capture_time'],
                        source=str(original),
                        path=str(target),
                        sha256=checksum,
                        frozen_crop=row['prepared_image'],
                    )
                )
                referenced.add(key)
                days[day]['raw_images'] += 1
                days[day]['raw_bytes'] += original.stat().st_size
        if referenced != set(lookup) or len(referenced) != int(event['images']):
            raise ValueError('Selected XML and replay-image manifest disagree')
        # Reviewed source archives contain human fields below Panel as well.
        # No human result is made visible in the AOI-only delivery.
        for node in tree.getroot().iter():
            for key in ('ConfirmTime', 'ConfirmDefect', 'Status'):
                node.attrib.pop(key, None)
        destination = package / 'XML' / (token + '.xml')
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = ET.tostring(
            tree.getroot(), encoding='utf-8', xml_declaration=True
        )
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError('Existing live XML differs; refusing to overwrite')
        if not destination.exists():
            temporary = destination.with_suffix('.xml.tmp')
            temporary.write_bytes(payload)
            temporary.replace(destination)
        days[day]['aoi_xml'] += 1
        review_day = event['confirm_time'][:10]
        review = None
        if review_day < cutoff:
            review = output / 'rs' / review_day / Path(event['rs']).name
            verified_copy(event['rs'], review, event['rs_sha256'])
            days[review_day]['rs_xml'] += 1
        else:
            withheld.append(
                dict(
                    capture=token,
                    confirm_time=event['confirm_time'],
                    reason='CONFIRMED_AFTER_FREEZE',
                )
            )
        new_schedule.append(
            dict(
                event,
                aoi=str(destination),
                aoi_sha256=sha(destination),
                package=str(package),
                rs=str(review) if review else None,
                rs_sha256=sha(review) if review else None,
            )
        )
        if index % 500 == 0 or index == len(schedule):
            print(
                f'LIVE DATA {index}/{len(schedule)} XML; {len(image_manifest)} original images',
                flush=True,
            )
    atomic(output / 'images.json', dict(images=image_manifest))
    atomic(output / 'schedule.json', dict(records=new_schedule))
    result = dict(
        status='READY',
        image_mode='raw',
        source_fingerprint=prepared['fingerprint'],
        original_images=len(image_manifest),
        aoi_xml=len(new_schedule),
        rs_xml=sum(r['rs_xml'] for r in days.values()),
        withheld_reviews=withheld,
        days=dict(sorted(days.items())),
        root=str(output),
        note='Copy original MAP images before capture XML; no training/inference/update was run.',
    )
    atomic(output / 'READY.json', result)
    return result


if __name__ == '__main__':
    result = prepare()
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {'days', 'withheld_reviews'}
            },
            ensure_ascii=False,
            indent=2,
        )
    )
