"""Prepare and release dated archive inputs for an isolated TRI experiment."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment'))
from apl_io import crop, header, model_key, time_value
from common import atomic, digest, read, sha
from data_root_bootstrap import atomic_copy, configured_root, file_lock
from tri_contract import atomic_xml, light_name, map_relative, safe_child
from training_exclusions import exclude_training_images


def plan(experiment, output, *, prior=None):
    prior = prior or {}
    replay = {row['job']: row for row in prior.get('replay', [])}
    heldout = {row['job']: row for row in prior.get('holdout', [])}
    issues = list(prior.get('issues', []))
    seen = Counter(prior.get('archive_checks', {}))
    for source in experiment['archives']:
        archive = Path(source['root']).resolve()
        xml_root = safe_child(archive, source['xml'])
        if not xml_root.is_dir():
            raise FileNotFoundError(xml_root)
        records = heldout if source['phase'] == 'holdout' else replay
        start, end = source['start'], source['end']
        low, high = (value.replace('-', '') for value in (start, end))
        date_dirs = sorted(
            p
            for p in xml_root.iterdir()
            if p.is_dir() and low <= p.name[:8] <= high
        )
        if not date_dirs:
            raise ValueError(
                f'No date folders for {archive} within {start} to {end}'
            )
        for folder in date_dirs:
            for path in sorted(folder.rglob('*.xml')):
                # The existing archive groups XML by date, station and product.
                # Read the header too and use its capture date as the authority.
                if not any(
                    part in experiment['products']
                    for part in path.relative_to(folder).parts
                ):
                    continue
                try:
                    root = ET.parse(path).getroot()
                    meta = header(root)
                    day = meta['production_date']
                    if (
                        meta['product'] not in experiment['products']
                        or not start <= day <= end
                    ):
                        continue
                    if not root.findall('./Board/Component'):
                        seen['empty_xml'] += 1
                        continue
                    confirmed = root.get('ConfirmTime', '').strip()
                    confirm_day = None
                    if confirmed:
                        try:
                            if time_value(confirmed) >= time_value(
                                root.attrib['fdate']
                            ):
                                confirm_day = (
                                    time_value(confirmed).date().isoformat()
                                )
                        except ValueError:
                            pass
                    if not confirm_day:
                        seen['unverified_or_invalid_confirm_time'] += 1
                    if (
                        source['phase'] == 'replay'
                        and confirm_day
                        and confirm_day >= '2026-09-17'
                    ):
                        seen['confirm_after_holdout_cutoff'] += 1
                        confirm_day = None
                    row = dict(
                        job=meta['delivery_id'],
                        product=meta['product'],
                        capture=day,
                        timestamp=meta['timestamp'],
                        confirm=confirm_day,
                        archive=str(archive),
                        source=str(path),
                    )
                    first = records.setdefault(row['job'], row)
                    if first is not row:
                        seen['duplicate_capture'] += 1
                        # Prefer a reviewed copy. When both are reviewed, keep the
                        # earliest actual confirmation available in the archive.
                        old = ET.parse(first['source']).getroot()
                        current_time = confirmed or '9999'
                        previous_time = old.get('ConfirmTime') or '9999'
                        if confirm_day and (
                            not first['confirm'] or current_time < previous_time
                        ):
                            records[row['job']] = row
                except (OSError, ET.ParseError, ValueError, KeyError) as exc:
                    issues.append(dict(source=str(path), error=str(exc)))
            print(
                f"PLAN {source['phase']} {folder.name}: {len(records)} captures",
                flush=True,
            )
    if not replay or not heldout:
        raise ValueError(
            'Both replay and heldout archives must contain usable captures'
        )
    if replay.keys() & heldout.keys():
        raise ValueError(
            'Capture overlap between rehearsal and heldout archives'
        )

    def ordered(records):
        return sorted(
            records.values(), key=lambda r: (r['timestamp'], r['job'])
        )

    schedule = dict(
        replay=ordered(replay),
        holdout=ordered(heldout),
        archive_checks=dict(seen),
        issues=sorted(issues, key=lambda item: item['source']),
    )
    schedule['fingerprint'] = digest(schedule)
    dst = output / 'schedule.json'
    if (
        dst.exists()
        and read(dst)['fingerprint'] != schedule['fingerprint']
        and (output / 'release.json').exists()
    ):
        raise ValueError(
            'This run has already released data. Use a fresh experiment state for a changed plan.'
        )
    atomic(dst, schedule)
    print(
        f'Replay {len(replay)} captures, heldout {len(heldout)} captures, source issues {len(issues)}'
    )


def dated_folders(root):
    root = Path(root)
    if not root.is_dir():
        return set()
    return {entry.name[:8] for entry in root.iterdir() if entry.is_dir()}


def day_phases(schedule, fallback_roots=()):
    days = defaultdict(lambda: {'aoi': [], 'rs': []})
    supplemental = set().union(
        *(dated_folders(root) for root in fallback_roots)
    )
    archives = {
        archive: dated_folders(Path(archive) / 'MAP')
        for archive in {row['archive'] for row in schedule['replay']}
    }
    for row in schedule['replay']:
        capture_date = row['capture'].replace('-', '')
        if (
            capture_date not in archives[row['archive']]
            and capture_date not in supplemental
        ):
            # XML-only days stay in the dataset inventory for traceability.
            continue
        days[row['capture']]['aoi'].append(row)
        if row['confirm']:
            days[row['confirm']]['rs'].append(row)
    return [
        (day, phase, items)
        for day, parts in sorted(days.items())
        for phase, items in parts.items()
        if items
    ]


def archive_image(archive, relative, fallback_roots):
    primary = safe_child(archive, relative)
    if primary.is_file():
        return primary
    tail = '/'.join(Path(relative).parts[1:])
    found = []
    for root in fallback_roots:
        candidate = safe_child(root, tail)
        if candidate.is_file():
            found.append(candidate)
    if not found:
        raise FileNotFoundError(primary)
    if len(found) > 1 and len({sha(item) for item in found}) != 1:
        raise ValueError(f'Alternate archives disagree on image {relative}')
    return found[0]


def training_exclusions(data, history):
    manifest = safe_child(data, history['training_manifest'])
    manifest_hash = sha(manifest)
    index_path = manifest.parent / 'replay_exclusions.json'
    saved = read(index_path)
    if not saved or saved.get('manifest_sha256') != manifest_hash:
        stations = {}
        keys = set()
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                source = row['source_xml']
                if source not in stations:
                    stations[source] = (
                        ET.parse(source).getroot().attrib['StationId']
                    )
                stamp = time_value(row['capture_time']).strftime('%Y%m%d%H%M%S')
                keys.add(
                    (
                        row['product'],
                        stations[source],
                        stamp,
                        row['component'],
                        row['light'],
                    )
                )
        saved = dict(
            manifest_sha256=manifest_hash,
            images=[list(key) for key in sorted(keys)],
        )
        atomic(index_path, saved)
    return {tuple(key) for key in saved['images']}, manifest_hash


def aoi_xml(row, inbox, fallback_roots=(), *, exclusions=(), config=None):
    source = Path(row['source'])
    root = ET.parse(source).getroot()
    removed = (
        exclude_training_images(root, exclusions, config) if exclusions else 0
    )
    if not root.findall('./Board/Component'):
        return dict(excluded_training_images=removed, released=False)
    images = {}
    for node in root.findall('./Board/Component/CompImage/Image'):
        relative = map_relative(node.get('PicPath', ''))
        images[relative] = archive_image(
            row['archive'], relative, fallback_roots
        )
    for relative, image in images.items():
        dst = safe_child(inbox, relative)
        if not dst.is_file():
            atomic_copy(image, dst)
        elif dst.stat().st_size != image.stat().st_size or sha(dst) != sha(
            image
        ):
            raise ValueError(
                f'An image already exists with different content at {dst}'
            )
    for node in root.iter():
        for key in (
            'ConfirmTime',
            'ConfirmDefect',
            'Status',
            'AI_result',
            'AI_Version',
        ):
            node.attrib.pop(key, None)
    day = row['capture'].replace('-', '')
    target = safe_child(inbox, f"XML/{day}/{row['job']}/{source.name}")
    content = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if not target.exists():
        atomic_xml(target, content)
    elif target.read_bytes() != content:
        raise ValueError(f'Released capture XML changed: {target}')
    return dict(excluded_training_images=removed, released=True)


def release(
    output,
    schedule,
    config,
    data,
    phase,
    day,
    fallback_roots=(),
    *,
    exclusions=(),
    exclusion_hash=None,
):
    state_file = output / 'release.json'
    with file_lock(output / 'release.lock'):
        state = read(state_file) or dict(
            fingerprint=schedule['fingerprint'], done=[], missing_images={}
        )
        if state['fingerprint'] != schedule['fingerprint']:
            raise ValueError(
                'The date plan differs from the data already released'
            )
        if (
            state['done']
            and state.get('training_exclusion_sha256') != exclusion_hash
        ):
            raise ValueError(
                'Training exclusion list changed after replay started; use an isolated data_root'
            )
        state['training_exclusion_sha256'] = exclusion_hash
        phases = day_phases(schedule, fallback_roots)
        pending = next(
            (
                (d, p, rows)
                for d, p, rows in phases
                if [d, p] not in state['done']
            ),
            None,
        )
        if pending is None:
            print('All replay dates have been released.')
            return
        next_day, next_phase, rows = pending
        if phase == 'status':
            print(
                f'Next: {next_phase} {next_day} ({len(rows)} XML), completed {len(state["done"])}/{len(phases)} phases.'
            )
            return
        if (phase, day) != (next_phase, next_day):
            raise ValueError(f'Next release is {next_phase} {next_day}')
        inbox = (
            data
            / config['paths']['aoi_inbox' if phase == 'aoi' else 'rs_inbox']
        )
        count, skipped, excluded, seed_only = 0, 0, 0, 0
        for i, row in enumerate(rows, 1):
            if phase == 'aoi':
                try:
                    result = aoi_xml(
                        row,
                        inbox,
                        fallback_roots,
                        exclusions=exclusions,
                        config=config,
                    )
                    excluded += result['excluded_training_images']
                    if not result['released']:
                        seed_only += 1
                        continue
                except FileNotFoundError as exc:
                    state['missing_images'][row['job']] = dict(
                        source=row['source'], missing=str(exc)
                    )
                    skipped += 1
                    continue
            else:
                if row['job'] in state['missing_images']:
                    skipped += 1
                    continue
                source = Path(row['source'])
                root = ET.parse(source).getroot()
                excluded += (
                    exclude_training_images(root, exclusions, config)
                    if exclusions
                    else 0
                )
                if not root.findall('./Board/Component'):
                    seed_only += 1
                    continue
                dest = safe_child(
                    inbox, f"{day.replace('-','')}/{row['job']}/{source.name}"
                )
                content = ET.tostring(
                    root, encoding='utf-8', xml_declaration=True
                )
                if not dest.exists():
                    atomic_xml(dest, content)
                elif dest.read_bytes() != content:
                    raise ValueError(f'Released review XML changed: {dest}')
            count += 1
            if i % 250 == 0:
                print(f'{phase} {day}: {i}/{len(rows)} XML', flush=True)
        state['done'].append([day, phase])
        state.setdefault('training_exclusions', []).append(
            dict(
                day=day,
                phase=phase,
                images=excluded,
                seed_only_captures=seed_only,
            )
        )
        atomic(state_file, state)
        print(
            f'{phase} {day}: {count} released, {skipped} missing-image captures skipped, '
            f'{excluded} training images excluded, {seed_only} training-only captures skipped.'
        )


def prepare_eval(settings, config, plan_data, output):
    test_root = output / 'heldout'
    from light_policy import selected

    lights = set(selected(settings))
    type_rules = read(ROOT / config['type_rules'])
    settings['line_adapter_options']['apl']['crop_root'] = str(
        test_root / 'crops'
    )
    columns = (
        'product',
        'board',
        'component',
        'model_key',
        'light',
        'capture_time',
        'capture_id',
        'label',
        'prepared_image',
        'crop_sha256',
        'source_xml',
        'source_image',
        'crop_issue',
    )
    tally = Counter()
    manifest = output / 'manifests/test.csv'
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pending = manifest.with_suffix('.tmp')
    with pending.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in plan_data['holdout']:
            xml = Path(row['source'])
            root = ET.parse(xml).getroot()
            for board in root.findall('./Board'):
                for comp in board.findall('./Component'):
                    code = comp.get('Type', '').strip().upper()
                    if (
                        not code
                        or type_rules['types'].get(
                            code, type_rules['default_owner']
                        )
                        != 'nonchiprc'
                    ):
                        continue
                    name = comp.attrib['CompName']
                    for node in comp.findall('./CompImage/Image'):
                        light = light_name(node, config)
                        if light not in lights:
                            continue
                        if (
                            not row['confirm']
                            or 'ConfirmDefect' not in comp.attrib
                        ):
                            tally['unlabeled_images'] += 1
                            continue
                        source = safe_child(
                            row['archive'], map_relative(node.attrib['PicPath'])
                        )
                        label = (
                            'NG'
                            if comp.attrib['ConfirmDefect'].strip()
                            else 'OK'
                        )
                        image, checksum, issue = '', '', ''
                        try:
                            prepared, info = crop(
                                xml,
                                node.attrib['PicPath'],
                                comp,
                                node,
                                settings,
                            )
                            image, checksum = str(prepared), info['crop_sha256']
                        except (OSError, ValueError) as exc:
                            tally['missing_or_invalid_images'] += 1
                            issue = str(exc)
                        writer.writerow(
                            dict(
                                product=row['product'],
                                board=board.attrib['imulti'],
                                component=name,
                                model_key=model_key(
                                    name, light, settings['grouping']
                                ),
                                light=light,
                                capture_time=time_value(
                                    root.attrib['fdate']
                                ).isoformat(sep=' '),
                                capture_id=row['job'],
                                label=label,
                                prepared_image=image,
                                crop_sha256=checksum,
                                source_xml=str(xml),
                                source_image=str(source),
                                crop_issue=issue,
                            )
                        )
                        tally['test_images'] += 1
                        if tally['test_images'] % 1000 == 0:
                            print(
                                f"PREPARE heldout: {tally['test_images']} images",
                                flush=True,
                            )
    pending.replace(manifest)
    atomic(
        output / 'prepared.json',
        dict(status='READY', fingerprint=plan_data['fingerprint'], **tally),
    )
    print(dict(tally))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action', choices=['plan', 'status', 'aoi', 'rs', 'prepare-eval']
    )
    parser.add_argument('day', nargs='?', type=date.fromisoformat)
    args = parser.parse_args()
    settings = read(ROOT / 'config/deployment.json')
    tri = read(ROOT / 'config/tri_integration.json')
    data = configured_root(ROOT, settings)
    output = data / 'dataset'
    if args.action == 'plan':
        return plan(read(ROOT / 'config/history_experiment.json'), output)
    schedule = read(output / 'schedule.json')
    if not schedule:
        raise ValueError('Run the plan action first')
    if args.action == 'prepare-eval':
        with file_lock(output / 'prepare_eval.lock'):
            return prepare_eval(settings, tri, schedule, output)
    if args.action != 'status' and args.day is None:
        parser.error('Choose the date printed by status')
    history = read(ROOT / 'config/history_experiment.json')
    exclusions, exclusion_hash = training_exclusions(data, history)
    return release(
        output,
        schedule,
        tri,
        data,
        args.action,
        args.day.isoformat() if args.day else None,
        history.get('replay_image_fallback_roots', []),
        exclusions=exclusions,
        exclusion_hash=exclusion_hash,
    )


if __name__ == '__main__':
    main()
