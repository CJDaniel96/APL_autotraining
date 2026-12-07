"""Evaluate the existing frozen historical holdout, without human-label reimport."""

import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.deployment.data_root_bootstrap import (
    configured_root,
    file_lock,
    sync,
)
from apl_autotraining.nonchiprc.deployment.common import (
    Context,
    atomic,
    read,
    sha,
)
from apl_autotraining.nonchiprc.review.defect_filter import DefectFilter


def prepare(context):
    base = Path(context.settings['data_root']) / 'dataset'
    source = base / 'fixed_heldout/test.csv'
    ready = read(source.parent / 'ready.json')
    if (
        not ready
        or ready['status'] != 'READY'
        or sha(source) != ready['manifest_sha256']
    ):
        raise ValueError(
            'The frozen historical test manifest is missing or changed'
        )
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != ready['images'] or not rows:
        raise ValueError('Historical holdout size mismatch')
    filter_ = DefectFilter(
        context.root, read(context.root / 'config/tri_integration.json')
    )
    cache = {}
    excluded = 0
    for row in rows:
        if not '2026-09-17' <= row['capture_time'][:10] <= '2026-10-01' or row[
            'label'
        ] not in {'OK', 'NG'}:
            raise ValueError(
                'Unexpected historical holdout date or truth label'
            )
        row['crop_issue'] = ''
        if any(filter_.codes.values()):
            xml = row['source_xml']
            if xml not in cache:
                if sha(xml) != row['source_xml_sha256']:
                    raise ValueError('Frozen historical XML changed')
                root = ET.parse(xml).getroot()
                cache[xml] = {
                    c.attrib['CompName']: filter_.reasons(c)
                    for c in root.findall('./Board/Component')
                }
            if cache[xml].get(row['component']):
                row.update(prepared_image='', crop_issue='EXCLUDED_3D')
                excluded += 1
    destination = base / 'manifests/test.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix('.tmp')
    with pending.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(destination)
    summary = dict(
        status='READY',
        fingerprint=sha(destination),
        test_images=len(rows),
        excluded_3d_images=excluded,
        label_source=ready['truth_source'],
        source_manifest_sha256=ready['manifest_sha256'],
        defect_rules_sha256=filter_.sha256,
        training_overlap=ready['initial_training_overlap'],
    )
    atomic(base / 'prepared.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    settings = read(layout.engine_root() / 'config/deployment.json')
    data = configured_root(layout.engine_root(), settings)
    with file_lock(data / '.sync.lock', timeout=30):
        engine = sync(layout.engine_root(), data, settings)
    context = Context(engine)
    with file_lock(data / '.fixed_holdout_evaluation.lock'):
        prepared = prepare(context)
        if args.check:
            print(json.dumps(prepared, ensure_ascii=False, indent=2))
            return
        from apl_autotraining.nonchiprc.deployment.apl_test import evaluate

        try:
            result = evaluate(context)
        finally:
            context.close_inference_session()
        report = Path(result['report'])
        summary = read(report / 'results.json')
        summary.update(
            truth_source='FROZEN_HISTORICAL_REVIEW_LABELS',
            excluded_3d_images=prepared['excluded_3d_images'],
        )
        atomic(report / 'results.json', summary)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(
            'Fixed historical evaluation failed: ' + str(exc), file=sys.stderr
        )
        raise SystemExit(1)
