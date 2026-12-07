"""Read-only heldout reporting for APL; training and updates use shared services."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    Context,
    atomic,
    read,
    sha,
)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def dataset(context):
    base = Path(context.settings['data_root']) / 'dataset'
    value = read(base / 'prepared.json')
    if not value or value.get('status') != 'READY':
        raise ValueError(
            'Frozen APL test data is not ready. Prepare it with run_04_evaluate.ps1 --check.'
        )
    return base, value


def metrics(rows):
    total = len(rows)
    scored = [r for r in rows if r['status'] == 'SCORED']
    correct = sum(r['decision'] == r['label'] for r in scored)
    ok = sum(r['label'] == 'OK' for r in scored)
    ng = len(scored) - ok
    overkill = sum(r['label'] == 'OK' and r['decision'] == 'NG' for r in scored)
    underkill = sum(
        r['label'] == 'NG' and r['decision'] == 'OK' for r in scored
    )
    return dict(
        total_images=total,
        covered_images=len(scored),
        uncovered_images=total - len(scored),
        coverage=len(scored) / total if total else 0,
        accuracy_within_covered=correct / len(scored) if scored else None,
        correct=correct,
        ok=ok,
        ng=ng,
        overkill=overkill,
        underkill=underkill,
        effective_accuracy=correct / total if total else 0,
    )


def component_results(predictions, policy='all_views_required'):
    from apl_autotraining.nonchiprc.inference.apl_result_policy import combine

    groups = defaultdict(list)
    for row in predictions:
        key = (
            row['product'],
            row['capture_id'],
            row['board'],
            row['component'],
        )
        groups[key].append(row)
    merged = []
    for (product, capture, board, name), rows in groups.items():
        labels = {row['label'] for row in rows}
        if len(labels) != 1:
            raise ValueError(f'Conflicting heldout labels for {capture}/{name}')
        result = combine([r['light'] for r in rows], rows, policy)
        covered = result['covered']
        verdict = result['decision']
        merged.append(
            dict(
                product=product,
                capture_id=capture,
                board=board,
                component=name,
                label=labels.pop(),
                status='SCORED' if covered else 'INCOMPLETE',
                decision=verdict,
                lights=len(rows),
                reason=result['reason'],
                coverage=result['coverage'],
                used_lights='|'.join(result['used_lights']),
                unmodeled_lights='|'.join(result['unmodeled_lights']),
            )
        )
    return merged


def evaluate(context):
    base, prepared = dataset(context)
    rows = csv_rows(base / 'manifests/test.csv')
    from apl_autotraining.nonchiprc.inference.current_model_evaluation import (
        Scorer,
        clean_pins,
        snapshot_models,
    )

    report = (
        context.root
        / 'reports/apl_test'
        / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    report.mkdir(parents=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['product']].append(row)
    scorer = Scorer(context.settings, context.production().backbone)
    predictions = []
    provenance = {}
    registries = {}
    for product, items in sorted(grouped.items()):
        folder = report / product
        folder.mkdir()
        config = context.for_product(product).config
        cfg = read(config)
        if cfg:
            registry = context.for_product(product).production().registry_path
            if registry.is_file():
                registries[str(registry)] = sha(registry)
        routes, failures, meta = snapshot_models(
            context.root,
            context.settings,
            product,
            {r['model_key'] for r in items},
            folder,
        )
        provenance[product] = meta
        by_component = defaultdict(list)
        for row in items:
            by_component[row['model_key']].append(row)
        try:
            for component, images in sorted(by_component.items()):
                route = routes.get(component)
                scores = {}
                valid = [
                    (index, row)
                    for index, row in enumerate(images)
                    if row['prepared_image']
                ]
                if route and valid:
                    for _, row in valid:
                        if sha(row['prepared_image']) != row['crop_sha256']:
                            raise ValueError('Frozen APL test image changed')
                    scored = scorer.score(
                        [Path(row['prepared_image']) for _, row in valid], route
                    )
                    scores = dict(zip((index for index, _ in valid), scored))
                for index, row in enumerate(images):
                    status = (
                        'SCORED'
                        if index in scores
                        else 'NO_MODEL'
                        if row['prepared_image']
                        else 'NO_IMAGE'
                    )
                    result = dict(
                        row,
                        status=status,
                        score='',
                        threshold='',
                        decision='',
                        model_version='',
                    )
                    if index in scores:
                        score, threshold, decision = scores[index]
                        result.update(
                            score=score,
                            threshold=threshold,
                            decision=decision,
                            model_version=route['version']['version_id'],
                        )
                    predictions.append(result)
                print(
                    f'EVALUATE {product} {component}: {len(predictions)}/{len(rows)}',
                    flush=True,
                )
        finally:
            clean_pins(folder)
    for path, checksum in registries.items():
        if sha(path) != checksum:
            raise ValueError(
                'Model publication changed during isolated evaluation; retry from a stable checkpoint'
            )
    overall = metrics(predictions)
    test_config = read(context.root / 'config/apl_test.json')
    chip_share = float(test_config['chiprc_share'])
    chip_acc = float(test_config['chiprc_accuracy'])
    from apl_autotraining.nonchiprc.inference.apl_result_policy import (
        configured,
    )

    result_policy = configured(context.settings)
    components = component_results(predictions, result_policy)
    component_metrics = {
        k.replace('images', 'components'): v
        for k, v in metrics(components).items()
    }
    release = read(base / 'release.json') or {}
    summary = dict(
        phase='CURRENT_PUBLISHED_V15',
        metric_unit='image',
        data_fingerprint=prepared['fingerprint'],
        overall=overall,
        products={
            p: metrics([r for r in predictions if r['product'] == p])
            for p in grouped
        },
        overall_by_component=component_metrics,
        component_result_policy=result_policy,
        by_light={
            light: metrics([r for r in predictions if r['light'] == light])
            for light in context.settings['view']
        },
        holdout_data_summary={
            k: v
            for k, v in prepared.items()
            if k not in {'status', 'fingerprint'}
        },
        replay_phases_released=release.get('done', []),
        assumed_chiprc_share=chip_share,
        assumed_chiprc_accuracy=chip_acc,
        estimated_combined_effective_accuracy=(1 - chip_share)
        * overall['effective_accuracy']
        + chip_share * chip_acc,
        threshold_policy={
            p: context.for_product(p).production().raw['threshold']
            for p in grouped
        },
        heldout_used_for_training_or_updates=False,
        model_registry_unchanged=True,
        model_snapshots=provenance,
    )
    atomic(report / 'results.json', summary)
    with (report / 'predictions.csv').open(
        'w', encoding='utf-8-sig', newline=''
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    with (report / 'component_predictions.csv').open(
        'w', encoding='utf-8-sig', newline=''
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(components[0]))
        writer.writeheader()
        writer.writerows(components)
    atomic(
        context.root / 'reports/apl_test/latest.json',
        dict(report=str(report), results=str(report / 'results.json')),
    )
    return dict(
        report=str(report),
        overall=overall,
        overall_by_component=component_metrics,
        estimated_combined_effective_accuracy=summary[
            'estimated_combined_effective_accuracy'
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=None)
    parser.add_argument('action', choices=['evaluate'])
    args = parser.parse_args()
    context = Context(args.root or layout.engine_root())
    from apl_autotraining.deployment import engine_integrity

    expected_files = engine_integrity.expected_file_hashes(context.root)
    changed = engine_integrity.changed_files(context.root, expected_files)
    if changed:
        raise ValueError('APL package verification failed: ' + str(changed))
    try:
        value = evaluate(context)
    finally:
        context.close_inference_session()
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
