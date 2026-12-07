"""Evaluate immutable published generations without sampling or feeding labels back."""

import argparse
import csv
import json
import math
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    Context,
    atomic,
    inside,
    now,
    read,
    sha,
)
from apl_autotraining.nonchiprc.deployment.managed_process import ManagedProcess

# This file also runs directly as the owned evaluation child, outside live.py.


def dataset(context):
    options = context.settings.get('fixed_test') or {}
    if not options.get('enabled'):
        return None, []
    from apl_autotraining.nonchiprc.review.fixed_holdout import manifest

    path = inside(context.root, context.root / options['manifest'])
    value = manifest(path, options['manifest_sha256'])
    return path, value['images']


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def metrics(predictions, truth):
    counts = {
        (label, decision): 0
        for label in ('OK', 'NG')
        for decision in ('OK', 'NG')
    }
    for key, row in predictions.items():
        counts[truth[key]['truth_label'], row['decision']] += 1
    ok = sum(counts['OK', d] for d in ('OK', 'NG'))
    ng = sum(counts['NG', d] for d in ('OK', 'NG'))
    false, missed = counts['OK', 'NG'], counts['NG', 'OK']
    return dict(
        images=ok + ng,
        ok=ok,
        ng=ng,
        false_ng=false,
        missed_ng=missed,
        caught_ng=counts['NG', 'NG'],
        accuracy_pct=100 * (ok + ng - false - missed) / (ok + ng),
        overkill_pct=100 * false / ok if ok else None,
        underkill_pct=100 * missed / ng if ng else None,
    )


def run(context, receipt_path):
    receipt = read(receipt_path)
    try:
        path, rows = dataset(context)
        if sha(path) != receipt['manifest_sha256']:
            raise ValueError('Fixed test manifest changed during evaluation')
        selected = [r for r in rows if r['product'] == receipt['product']]
        expected = {(r['component'], r['filename']): r for r in selected}
        for row in selected:
            image = inside(context.root, path.parent / row['relative_path'])
            if sha(image) != row['sha256']:
                raise ValueError('Fixed test image changed: ' + str(image))
        from apl_autotraining.nonchiprc.inference.production_config import (
            load_production_config,
        )

        production = load_production_config(
            Path(receipt['config']), workspace_root=context.root
        )
        if sha(production.registry_path) != receipt['registry_sha256']:
            raise ValueError('Published fixed-test registry changed')
        import subprocess

        command = [
            sys.executable,
            '-B',
            '-u',
            '-X',
            'utf8',
            '-m',
            'apl_autotraining.nonchiprc.inference.production_runner',
            '--config',
            receipt['config'],
            '--product',
            receipt['product'],
            '--production-date',
            receipt['review_date'],
            '--input',
            str(path.parent / 'input' / receipt['product']),
            '--output',
            receipt['output'],
            '--batch-size',
            str(context.settings['batch_size']),
            '--device',
            context.settings['device'],
            '--no-sample-review',
            '--no-daily-archive',
            '--stop-on-error',
        ]
        if context.settings.get('cpu_gpu_overlap'):
            command.append('--cpu-gpu-overlap')
        subprocess.run(
            command,
            cwd=context.root / 'autotraining',
            check=True,
            env=layout.child_environment(context.root),
        )
        found = {}
        for prediction_path in Path(receipt['output']).rglob('predictions.csv'):
            if prediction_path.parent.name != 'active':
                continue
            with prediction_path.open(
                encoding='utf-8-sig', newline=''
            ) as stream:
                for row in csv.DictReader(stream):
                    key = row['component'], row['file']
                    if (
                        key not in expected
                        or key in found
                        or row['image_sha256'] != expected[key]['sha256']
                    ):
                        raise ValueError(
                            'Unexpected/duplicate fixed-test prediction'
                        )
                    score, threshold = float(row['decision_score']), float(
                        row['decision_threshold']
                    )
                    if (
                        not math.isfinite(score)
                        or not math.isfinite(threshold)
                        or row['decision']
                        != ('NG' if score >= threshold else 'OK')
                    ):
                        raise ValueError('Invalid fixed-test score or decision')
                    found[key] = row
        if found.keys() != expected.keys():
            raise ValueError(
                f'Incomplete fixed test: {len(found)}/{len(expected)}'
            )
        if sha(production.registry_path) != receipt['registry_sha256']:
            raise ValueError('Evaluation changed the published registry')
        result = dict(
            product=receipt['product'],
            review_date=receipt['review_date'],
            published_job=receipt['job_id'],
            **metrics(found, expected),
        )
        reference = path.parent / 'reference_ps1.csv'
        with reference.open(encoding='utf-8-sig', newline='') as stream:
            old = next(
                (
                    r
                    for r in csv.DictReader(stream)
                    if r['date'] == receipt['review_date']
                ),
                None,
            )
        for key in ('accuracy_pct', 'overkill_pct', 'underkill_pct'):
            result['ps1_' + key] = (
                float(old[key]) if old and old.get(key) else None
            )
        report = (
            context.root
            / 'reports/fixed_test'
            / f"{receipt['review_date']}_{receipt['job_id']}.json"
        )
        atomic(
            report,
            dict(
                result=result,
                model_registry_sha256=receipt['registry_sha256'],
                dataset_manifest_sha256=receipt['manifest_sha256'],
                note='218 OK holdout; 28 NG tracking references also receive production RS feedback. Evaluation never samples or updates.',
            ),
        )
        table = context.root / 'reports/fixed_test_comparison.csv'
        previous = []
        if table.exists():
            with table.open(encoding='utf-8-sig', newline='') as stream:
                previous = [
                    r
                    for r in csv.DictReader(stream)
                    if r['published_job'] != receipt['job_id']
                ]
        write_csv(table, previous + [result])
        receipt.update(
            status='COMPLETED',
            finished_at=now(),
            result=result,
            report=str(report),
        )
        atomic(receipt_path, receipt)
    except BaseException as exc:
        receipt.update(
            status='FAILED',
            finished_at=now(),
            error=f'{type(exc).__name__}: {exc}',
        )
        atomic(receipt_path, receipt)
        raise


class FixedTestManager:

    def __init__(self, context):
        self.context = context
        self.process = self.receipt_path = None

    @property
    def busy(self):
        return self.process is not None

    def poll(self):
        if self.process is None or self.process.poll() is None:
            return []
        code = self.process.poll()
        self.process.close()
        self.process = None
        receipt = read(self.receipt_path)
        if receipt['status'] == 'RUNNING':
            receipt.update(
                status='FAILED',
                error=f'Evaluation exited {code} without completion',
                finished_at=now(),
            )
            atomic(self.receipt_path, receipt)
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        notify(self.context, 'fixed_test', receipt)
        return [
            dict(
                status='FIXED_TEST_' + receipt['status'], job=receipt['job_id']
            )
        ]

    def start_next(self):
        if self.busy:
            return []
        if not self.context.settings.get('fixed_test', {}).get(
            'after_updates', True
        ):
            return []
        path, rows = dataset(self.context)
        if path is None:
            return []
        from apl_autotraining.nonchiprc.training.update_job_index import (
            for_context,
        )

        jobs = [
            job
            for p, job in for_context(self.context).jobs(status=['PUBLISHED'])
        ]
        jobs = sorted(
            (
                j
                for j in jobs
                if j['status'] == 'PUBLISHED' and j.get('kind') != 'bootstrap'
            ),
            key=lambda j: (j.get('published_at', ''), j['id']),
        )
        for job in jobs:
            if not any(r['product'] == job['product'] for r in rows):
                continue
            folder = self.context.runtime / 'fixed_tests' / job['id']
            receipt_path = folder / 'evaluation.json'
            previous = read(receipt_path, {})
            if previous.get('status') in {'COMPLETED', 'FAILED'}:
                continue
            attempt = int(previous.get('attempt', 0)) + 1
            if attempt > 3:
                previous.update(
                    status='FAILED', error='Fixed-test recovery limit reached'
                )
                atomic(receipt_path, previous)
                continue
            run_root = folder / f'attempt_{attempt:02d}'
            raw = json.loads(json.dumps(job['publish_config']))
            # Model registry/artifacts belong to this immutable published generation.
            model_root = raw['paths']['model_root']
            for field in raw['paths']:
                if field != 'backbone':
                    raw['paths'][field] = str(run_root / 'runtime' / field)
            raw['paths']['model_root'] = model_root
            raw['paths']['production_input_root'] = str(
                path.parent / 'input' / job['product']
            )
            raw['experiment_root'] = str(self.context.root)
            raw['ng_monitor'].update(
                enabled=False, output_root=str(run_root / 'runtime/ng_monitor')
            )
            raw['model_promotion']['candidate_inference_mode'] = 'offline'
            raw['integration'].update(
                history_archive_enabled=False,
                daily_archive_enabled=False,
                auto_stable_enabled=False,
            )
            config = (
                self.context.root
                / 'config/fixed_evaluation'
                / f"{job['id']}_{attempt:02d}.json"
            )
            atomic(config, raw)
            from apl_autotraining.nonchiprc.inference.production_config import (
                load_production_config,
            )

            production = load_production_config(
                config, workspace_root=self.context.root
            )
            day = (
                job.get('result', {}).get('review_date')
                or job.get('review_date')
                or datetime.now(TAIPEI).date().isoformat()
            )
            log = run_root / 'evaluation.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                status='RUNNING',
                attempt=attempt,
                job_id=job['id'],
                product=job['product'],
                review_date=day,
                started_at=now(),
                config=str(config),
                output=str(run_root / 'output'),
                manifest_sha256=sha(path),
                registry_sha256=sha(production.registry_path),
                log=str(log),
            )
            atomic(receipt_path, receipt)
            env = dict(
                layout.child_environment(self.context.root),
                PYTHONDONTWRITEBYTECODE='1',
                PYTHONUTF8='1',
                PYTHONIOENCODING='utf-8',
                KS_GPU_POLICY=self.context.settings.get(
                    'background_update', {}
                ).get('gpu_policy', 'concurrent'),
                KS_GPU_SCHEDULER_DIR=str(
                    self.context.runtime / 'gpu_scheduler'
                ),
                KS_WORKLOAD_ROLE='background',
                KS_UPDATE_DEADLINE='0',
                KS_BACKGROUND_MAX_QUEUE_SECONDS=str(
                    self.context.settings.get('background_max_queue_seconds', 1)
                ),
            )
            try:
                self.process = ManagedProcess(
                    [
                        sys.executable,
                        '-B',
                        '-u',
                        '-X',
                        'utf8',
                        '-m',
                        'apl_autotraining.nonchiprc.inference.fixed_evaluation',
                        '--root',
                        str(self.context.root),
                        '--receipt',
                        str(receipt_path),
                    ],
                    cwd=self.context.root,
                    env=env,
                    log=log,
                    memory_limit_mb=self.context.settings.get(
                        'background_memory_limit_mb', 0
                    ),
                )
            except Exception as exc:
                receipt.update(
                    status='FAILED',
                    finished_at=now(),
                    error=f'Cannot start fixed test: {exc}',
                )
                atomic(receipt_path, receipt)
                from apl_autotraining.nonchiprc.deployment.runtime_console import (
                    notify,
                )

                notify(self.context, 'fixed_test', receipt)
                return [
                    dict(
                        status='FIXED_TEST_FAILED',
                        job=job['id'],
                        error=str(exc),
                    )
                ]
            self.receipt_path = receipt_path
            from apl_autotraining.nonchiprc.deployment.runtime_console import (
                notify,
            )

            notify(self.context, 'fixed_test', receipt)
            return [dict(status='FIXED_TEST_STARTED', job=job['id'])]
        return []

    def close(self):
        if self.process is not None:
            self.process.stop()
            self.process = None
            receipt = read(self.receipt_path)
            if receipt.get('status') == 'RUNNING':
                receipt.update(
                    status='INTERRUPTED',
                    error='Updater stopped; fixed test resumes on restart',
                )
                atomic(self.receipt_path, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    run(Context(args.root), inside(args.root, args.receipt))
