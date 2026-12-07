"""Copy-only APL initial/resampling, chronological replay, and frozen holdout data.

No training, model inference, calibration, publication, or service startup.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    read,
    sha,
)
from apl_autotraining.nonchiprc.receiving.apl_io import crop, header, time_value


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def grouping(row):
    return row['product'], row['component'] + '__' + row['light']


def event(row):
    return row['product'], row['component'], row['light'], row['capture_time']


def row_identity(row):
    return [
        str(row.get(k, ''))
        for k in (
            'product',
            'component',
            'light',
            'capture_time',
            'source_image',
        )
    ]


class Materializer:

    def __init__(self, settings):
        self.settings = settings
        self.documents = {}

    def document(self, path):
        path = str(Path(path).resolve())
        if path not in self.documents:
            root = ET.parse(path).getroot()
            self.documents[path] = (
                root,
                {
                    c.attrib['CompName']: c
                    for b in root.findall('./Board')
                    for c in b.findall('./Component')
                },
                sha(path),
            )
        return self.documents[path]

    def validate(self, row):
        root, components, checksum = self.document(row['source_xml'])
        meta = header(root)
        comp = components[row['component']]
        if (
            meta['product'] != row['product']
            or comp.get('Type') != row['type']
            or time_value(root.attrib['fdate']).isoformat(sep=' ')
            != row['capture_time']
        ):
            raise ValueError(
                'APL manifest identity disagrees with source XML: '
                + str(row_identity(row))
            )
        if not root.get('ConfirmTime') or time_value(
            root.attrib['ConfirmTime']
        ) < time_value(root.attrib['fdate']):
            raise ValueError('APL manifest has no usable human confirmation')
        label = 'NG' if comp.get('ConfirmDefect', '').strip() else 'OK'
        if 'ConfirmDefect' not in comp.attrib or label != row['label']:
            raise ValueError(
                'APL manifest human label disagrees with original XML'
            )
        return root, comp, checksum

    def image(self, row):
        root, comp, xml_sha = self.validate(row)
        existing = Path(row.get('crop_image', ''))
        if (
            row.get('status') in {'ready', 'ready_uncovered'}
            and existing.is_file()
        ):
            return existing, dict(
                source_xml_sha256=xml_sha, crop_origin='existing_frozen_crop'
            )
        nodes = [
            n
            for n in comp.findall('./CompImage/Image')
            if Path(n.get('PicPath', '').replace('\\', '/'))
            .stem.lower()
            .endswith('_' + row['light'])
        ]
        if len(nodes) != 1:
            raise ValueError('APL initial sample has no unique exact image ROI')
        source, info = crop(
            row['source_xml'],
            nodes[0].attrib['PicPath'],
            comp,
            nodes[0],
            self.settings,
            explicit_source=row['source_image'],
        )
        return source, dict(
            source_xml_sha256=xml_sha,
            crop_origin='v15_exact_xml_crop',
            raw_sha256=info['raw_sha256'],
        )


def copy_verified(source, target):
    source, target = Path(source), Path(target)
    checksum = sha(source)
    if target.exists():
        if sha(target) != checksum:
            raise ValueError('Prepared copy changed: ' + str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != checksum:
            raise ValueError('Source changed while copying')
    return checksum


def finalize_index(package=None):
    """Freeze crop geometry and copy the Type whitelist for self-contained replay."""
    package = package or layout.engine_root()
    package = Path(package).resolve()
    settings = read(package / 'config/deployment.json')
    base = Path(settings['data_root']) / 'dataset'
    prepared = read(base / 'prepared.json')
    if not prepared or prepared.get('status') != 'READY':
        raise ValueError('Data copy is not READY')
    from apl_autotraining.nonchiprc.receiving.apl_io import roi_signature

    materializer = Materializer(settings)
    images = {}
    for name in ('initial.csv', 'test.csv', 'replay.csv'):
        for row in rows(base / 'manifests' / name):
            root, comp, xml_sha = materializer.validate(row)
            nodes = [
                n
                for n in comp.findall('./CompImage/Image')
                if Path(n.get('PicPath', '').replace('\\', '/'))
                .stem.lower()
                .endswith('_' + row['light'])
            ]
            if len(nodes) != 1:
                raise ValueError('Prepared crop has no unique XML optical ROI')
            token = digest(
                [
                    header(root)['delivery_id'],
                    row['component'],
                    row['light'],
                    row['type'],
                ]
            )
            value = dict(
                path=row['prepared_image'],
                sha256=row['crop_sha256'],
                source_xml_sha256=xml_sha,
                roi_signature=roi_signature(comp, nodes[0]),
            )
            if token in images and any(
                images[token][k] != value[k]
                for k in ('sha256', 'roi_signature')
            ):
                raise ValueError(
                    'Conflicting prepared crops for one APL capture/image'
                )
            images[token] = value
    index = base / 'crop_index.json'
    atomic(index, dict(fingerprint=prepared['fingerprint'], images=images))
    opt = settings['line_adapter_options']['apl']
    whitelist = base / 'nonchiprc_types.json'
    copy_verified(opt['nonchiprc_types'], whitelist)
    opt.update(
        prepared_index=str(index),
        prepared_fingerprint=prepared['fingerprint'],
        nonchiprc_types=str(whitelist),
        crop_root=str(Path(settings['data_root']) / 'crop_cache'),
    )
    settings['initial_ok_root'] = str(base / 'initial_ok')
    atomic(package / 'config/deployment.json', settings)
    return dict(
        prepared_crops=len(images),
        index=str(index),
        raw_MAP_required_for_prepared_replay=False,
    )


def prepare(package=None, *, plan_only=False):
    package = package or layout.engine_root()
    package = Path(package).resolve()
    settings = read(package / 'config/deployment.json')
    config = read(package / 'config/apl_test.json')
    data = Path(settings['data_root']).resolve()
    base = Path(config['historical_manifests']).resolve()
    # A later seed experiment gets its own crop cache and initial folder as well.
    settings['line_adapter_options']['apl']['crop_root'] = str(
        data / 'crop_cache'
    )
    settings['initial_ok_root'] = str(data / 'dataset/initial_ok')
    for source in (
        package,
        base,
        *[
            Path(p).resolve()
            for p in settings['line_adapter_options']['apl']['source_packages']
        ],
    ):
        if (
            data == source
            or data.is_relative_to(source)
            or source.is_relative_to(data)
        ):
            raise ValueError(
                'APL data_root overlaps program/original/previous experiment input'
            )
    all_rows = {
        name: rows(base / name)
        for name in set(
            config['candidate_manifests']
            + config['fixed_test_manifests']
            + [
                'initial_july.csv',
                'initial_september.csv',
                'adaptation_september.csv',
                'optional_july_replay.csv',
            ]
        )
    }
    additional = []
    for source in config.get('additional_prepared_manifests', []):
        value = read(source)
        for row in value['records']:
            if (
                row.get('split') != 'adaptation'
                or row['capture_time'][5:7] != '07'
            ):
                continue
            physical, light = row['component'].rsplit('__', 1)
            additional.append(
                dict(
                    split='optional_july_replay',
                    cohort='previous_july_replay',
                    product=value['product'],
                    type=row['type'],
                    component=physical,
                    light=light,
                    label=row['label'],
                    capture_time=row['capture_time'],
                    confirm_time=row['confirm_time'],
                    source_image=row['path'],
                    source_xml=row['xml'],
                    crop_image=row['crop_path'],
                    status='ready',
                )
            )
    all_rows['additional_july'] = additional
    reference = all_rows['initial_july.csv'] + all_rows['initial_september.csv']
    groups = defaultdict(list)
    for r in reference:
        if not config['products'] or r['product'] in config['products']:
            groups[grouping(r)].append(r)
    candidates = defaultdict(dict)
    for name in [*config['candidate_manifests'], 'additional_july']:
        for r in all_rows[name]:
            key = grouping(r)
            if (
                key not in groups
                or r['label'] != 'OK'
                or r['capture_time'][:10] >= config['holdout_start']
            ):
                continue
            # Preserve the original source month for each group's initial cohort.
            month = (
                '09' if groups[key][0]['split'] == 'initial_september' else '07'
            )
            if r['capture_time'][5:7] != month:
                continue
            candidates[key][tuple(row_identity(r))] = r
    chosen = {}
    changes = []
    for key, original in sorted(groups.items()):
        pool = sorted(
            candidates[key].values(),
            key=lambda r: (r['capture_time'], r['source_image']),
        )
        count = int(config['images_per_group'])
        if config['selection'] == 'original':
            selection = original[:count]
        elif config['selection'] == 'seeded':
            seed = int(
                hashlib.sha256(
                    json.dumps([config['seed'], key]).encode()
                ).hexdigest()[:16],
                16,
            )
            selection = (
                random.Random(seed).sample(pool, count)
                if len(pool) >= count
                else []
            )
        else:
            raise ValueError('APL selection must be original or seeded')
        if len(selection) != count:
            raise ValueError(
                'Insufficient pre-holdout OK candidates: ' + str(key)
            )
        if any(
            r['confirm_time'].replace('/', '-')[:10] >= config['holdout_start']
            for r in selection
        ):
            raise ValueError(
                'Selected training sample was not human-confirmed before holdout; choose another seed'
            )
        chosen[key] = selection
        overlap = len(
            {tuple(row_identity(r)) for r in selection}
            & {tuple(row_identity(r)) for r in original}
        )
        changes.append(
            dict(
                product=key[0],
                component=key[1],
                pool=len(pool),
                selected=count,
                old_overlap=overlap,
                replaced=count - overlap,
                bootstrap_ready_at=max(
                    r['confirm_time'].replace('/', '-') for r in selection
                ),
            )
        )
    test = [
        r
        for name in config['fixed_test_manifests']
        for r in all_rows[name]
        if not config['products'] or r['product'] in config['products']
    ]
    if any(r['capture_time'][:10] < config['holdout_start'] for r in test):
        raise ValueError('Heldout manifest contains a training-period capture')
    fingerprint = digest(
        dict(
            config=config,
            grouping=settings['grouping'],
            view=settings['view'],
            initial=[
                [key, [row_identity(r) for r in value]]
                for key, value in sorted(chosen.items())
            ],
            test=[row_identity(r) for r in test],
        )
    )
    plan = dict(
        status='PLANNED',
        fingerprint=fingerprint,
        groups=len(chosen),
        initial_images=sum(map(len, chosen.values())),
        fixed_test_images=len(test),
        selection=config['selection'],
        seed=config['seed'],
        groups_with_changed_training=sum(r['replaced'] > 0 for r in changes),
        unchanged_training_groups=sum(r['replaced'] == 0 for r in changes),
        threshold_apply_mode=read(package / 'config/production_ks.json')[
            'threshold'
        ]['apply_mode'],
        raw_sources_modified=False,
        training_executed=False,
        inference_executed=False,
    )
    if plan_only:
        return plan
    output = data / 'dataset'
    record_path = output / 'prepared.json'
    old = read(record_path)
    if old and old.get('fingerprint') != fingerprint:
        raise ValueError(
            'This data_root belongs to another sample selection; use a new data_root'
        )
    if old and old.get('status') == 'READY':
        return old
    atomic(record_path, dict(plan, status='PREPARING'))
    materializer = Materializer(settings)
    initial = []
    initial_hashes = set()
    ready = {}
    selected_events = set()
    for n, (key, selection) in enumerate(sorted(chosen.items()), 1):
        ready[key] = max(r['confirm_time'].replace('/', '-') for r in selection)
        for i, row in enumerate(
            sorted(
                selection, key=lambda r: (r['capture_time'], r['source_image'])
            )
        ):
            source, provenance = materializer.image(row)
            checksum = sha(source)
            filename = f"{row['component']}__{row['light']}__OK-{checksum[:16]}__{i:02d}.png"
            destination = output / 'initial_ok' / key[0] / key[1] / filename
            copy_verified(source, destination)
            item = dict(
                row,
                **provenance,
                prepared_image=str(destination),
                crop_sha256=checksum,
                initial_ready_at=ready[key],
                model_key=key[1],
            )
            initial.append(item)
            initial_hashes.add((key[0], key[1], checksum))
            selected_events.add(event(row))
        if n % 20 == 0 or n == len(chosen):
            print(f'PREPARE initial: {n}/{len(chosen)} groups', flush=True)
    holdout = []
    for n, row in enumerate(test, 1):
        source, provenance = materializer.image(row)
        checksum = sha(source)
        key = grouping(row)
        if (key[0], key[1], checksum) in initial_hashes:
            raise ValueError('Held-out image content overlaps initial training')
        destination = (
            output / 'heldout/images' / key[0] / key[1] / f'{n:06d}.png'
        )
        copy_verified(source, destination)
        holdout.append(
            dict(
                row,
                **provenance,
                prepared_image=str(destination),
                crop_sha256=checksum,
                model_key=key[1],
            )
        )
        if n % 1000 == 0 or n == len(test):
            print(f'PREPARE heldout: {n}/{len(test)} images', flush=True)
    replay = []
    omitted = []
    for name in [
        'adaptation_september.csv',
        'optional_july_replay.csv',
        'additional_july',
    ]:
        for row in all_rows[name]:
            key = grouping(row)
            if key not in chosen:
                continue
            desired = config['replay_month_by_product'].get(
                row['product'], 'september'
            )
            if (name in {'optional_july_replay.csv', 'additional_july'}) != (
                desired == 'july'
            ):
                continue
            reason = (
                'INITIAL_SELECTED'
                if event(row) in selected_events
                else 'BEFORE_INITIAL_READY'
                if row['capture_time'] <= ready[key]
                else ''
            )
            if reason:
                omitted.append(dict(row, reason=reason))
                continue
            if row['capture_time'][:10] >= config['holdout_start']:
                raise ValueError('Heldout data entered replay plan')
            source, provenance = materializer.image(row)
            checksum = sha(source)
            if (key[0], key[1], checksum) in initial_hashes:
                omitted.append(dict(row, reason='SAME_CROP_AS_INITIAL'))
                continue
            destination = (
                output
                / 'replay/images'
                / row['capture_time'][:10]
                / key[0]
                / key[1]
                / f'{len(replay):06d}.png'
            )
            copy_verified(source, destination)
            replay.append(
                dict(
                    row,
                    **provenance,
                    prepared_image=str(destination),
                    crop_sha256=checksum,
                    model_key=key[1],
                )
            )
            if len(replay) % 1000 == 0:
                print(f'PREPARE replay: {len(replay)} images', flush=True)
    # Capture-only XML: preserve identity/Type/geometry, remove human truth from AOI inputs.
    documents = defaultdict(list)
    for r in replay:
        documents[r['source_xml']].append(r)
    schedule = []
    for original, items in sorted(documents.items()):
        raw = Path(original).read_bytes()
        root = ET.fromstring(raw)
        meta = header(root)
        allowed = {(r['component'], r['light']) for r in items}
        root.attrib.pop('ConfirmTime', None)
        root.attrib.pop('Status', None)
        for comp in root.findall('./Board/Component'):
            comp.attrib.pop('ConfirmDefect', None)
            comp.attrib.pop('Status', None)
            for parent in comp.findall('./CompImage'):
                for node in list(parent):
                    light = (
                        Path(node.get('PicPath', '').replace('\\', '/'))
                        .stem.rsplit('_', 1)[-1]
                        .lower()
                    )
                    if (comp.attrib['CompName'], light) not in allowed:
                        parent.remove(node)
        token = meta['delivery_id']
        capture = (
            output / 'replay/aoi' / meta['production_date'] / (token + '.xml')
        )
        review = (
            output
            / 'replay/rs'
            / items[0]['confirm_time'][:10].replace('/', '-')
            / (token + '.xml')
        )
        capture.parent.mkdir(parents=True, exist_ok=True)
        review.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(root).write(
            capture, encoding='utf-8', xml_declaration=True
        )
        review.write_bytes(raw)
        schedule.append(
            dict(
                product=meta['product'],
                capture_time=items[0]['capture_time'],
                confirm_time=items[0]['confirm_time'].replace('/', '-'),
                aoi=str(capture),
                rs=str(review),
                aoi_sha256=sha(capture),
                rs_sha256=sha(review),
                images=len(items),
            )
        )
    write_csv(output / 'manifests/initial.csv', initial)
    write_csv(output / 'manifests/test.csv', holdout)
    write_csv(output / 'manifests/replay.csv', replay)
    write_csv(output / 'manifests/replay_omitted.csv', omitted)
    write_csv(output / 'manifests/training_changes.csv', changes)
    atomic(output / 'replay/schedule.json', dict(records=schedule))
    # General v15 holdout guard covers OK; APL's RS boundary separately excludes
    # every heldout capture (including NG) from all feedback/update paths.
    unique = {}
    for r in holdout:
        identity = (r['product'], r['model_key'], r['crop_sha256'])
        value = dict(
            product=r['product'],
            component=r['model_key'],
            sha256=r['crop_sha256'],
            truth_label=r['label'],
        )
        if identity in unique and unique[identity]['truth_label'] != r['label']:
            raise ValueError('Conflicting fixed holdout content labels')
        unique[identity] = value
    atomic(output / 'heldout/guard.json', dict(images=list(unique.values())))
    result = dict(
        plan,
        status='READY',
        replay_images=len(replay),
        replay_xmls=len(schedule),
        replay_omitted=len(omitted),
        dataset=str(output),
        initial_ok_root=str(output / 'initial_ok'),
        note='No model has been trained or evaluated. Temporal readiness is recorded per group.',
    )
    atomic(record_path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    result = prepare(plan_only=args.plan_only)
    if not args.plan_only:
        result['index'] = finalize_index()
    print(json.dumps(result, ensure_ascii=False, indent=2))
