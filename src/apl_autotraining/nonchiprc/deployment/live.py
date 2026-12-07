"""BAT/Task Scheduler entrypoint. Does not install or start scheduled tasks."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from apl_autotraining.deployment import engine_integrity, layout
from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    Context,
    atomic,
    inside,
    now,
    read,
    sha,
    singleton,
)


def check(context):
    production = context.production()
    from apl_autotraining.nonchiprc.review.txt_export import flag_settings
    from apl_autotraining.nonchiprc.review.txt_export import (
        settings as txt_settings,
    )

    txt_settings(context)
    flag_settings(context)
    probe = sqlite3.connect(':memory:')
    try:
        if (
            probe.execute(
                "SELECT json_extract('{\"ok\":1}','$.ok')"
            ).fetchone()[0]
            != 1
        ):
            raise ValueError('SQLite JSON indexing is unavailable')
    finally:
        probe.close()
    expected_files = engine_integrity.expected_file_hashes(context.root)
    changed_copy = engine_integrity.changed_files(context.root, expected_files)
    if changed_copy:
        raise ValueError(
            f'Copied engine differs from source manifest: {changed_copy}'
        )
    context.resolve_sources()
    root_sources = None
    if context.settings.get('initial_ok_root'):
        from apl_autotraining.nonchiprc.training.initial_setup import (
            initial_sources,
        )

        root_sources = initial_sources(context)
    registry = read(production.registry_path, {})
    report = dict(
        status='CONFIG_VALID',
        root=str(context.root),
        product=context.product,
        rs_adapter=context.settings.get('rs_adapter', 'legacy'),
        line_adapter=context.settings.get('line_adapter', 'ks'),
        source_mode=context.settings.get('source_mode', 'explicit_paths'),
        ks_source_root=context.settings.get('ks_source_root'),
        copied_files_verified=len(expected_files),
        initial_ok_source=(
            str(context.source('initial_ok_source'))
            if context.settings.get('initial_ok_source')
            else None
        ),
        aoi_source=str(context.source('aoi_source')),
        rs_source=str(context.source('rs_source')),
        python=sys.executable,
        backbone_exists=production.backbone.exists(),
        models=len(registry.get('models', {})),
        automatic_update_time=context.settings.get('update_time'),
        note='CONFIG_VALID is not model/throughput acceptance; empty inbox/models need setup.',
    )
    report['multi_product'] = bool(context.settings.get('multi_product'))
    from apl_autotraining.nonchiprc.inference.light_policy import (
        receiver_options,
        selected,
    )

    report['selected_views'] = list(selected(context.settings))
    report['receiver'] = dict(
        mode='incremental', **receiver_options(context.settings)
    )
    report['feedback_index'] = dict(
        storage='sqlite',
        incremental=True,
        sqlite_version=sqlite3.sqlite_version,
        note='First migration indexes old metadata; subsequent joins refresh changed batches only.',
    )
    if root_sources is not None:
        report['initial_ok_root'] = str(
            context._source_path(context.settings['initial_ok_root'])
        )
        report['initial_ok_products'] = [
            dict(product=product, initial_ok_source=folder)
            for product, folder in root_sources
        ]
    report['known_products'] = (
        sorted(
            set(context.settings.get('products', {}))
            | set(context.queue.products())
        )
        if report['multi_product']
        else [context.product]
    )
    report['background_updates'] = context.settings.get('background_update', {})
    report['resident_services'] = {
        'receiver': '10',
        'inference': '20',
        'updates': '25',
    }
    from apl_autotraining.nonchiprc.inference.inference_options import (
        options as inference_options,
    )

    report['inference_optimizations'] = inference_options(context.settings)
    report['unmodeled_policy'] = context.settings.get(
        'unmodeled_policy', 'wait'
    )
    report['model_retention'] = context.settings.get(
        'model_retention', {'enabled': False}
    )
    report['candidate_updates'] = context.settings.get('candidate_updates', {})
    report['operator_approval_required'] = True
    report['source_scan'] = context.settings.get('source_scan', {})
    from apl_autotraining.nonchiprc.review.fixed_holdout import excluded_keys

    report['fixed_ok_excluded_from_updates'] = len(excluded_keys(production))
    if context.settings.get('fixed_test', {}).get('enabled'):
        from apl_autotraining.nonchiprc.inference.fixed_evaluation import (
            dataset,
        )

        fixed_path, images = dataset(context)
        for row in images:
            if (
                sha(
                    inside(
                        context.root, fixed_path.parent / row['relative_path']
                    )
                )
                != row['sha256']
            ):
                raise ValueError('Fixed test image changed')
        report['fixed_test'] = dict(
            ok=sum(r['truth_label'] == 'OK' for r in images),
            ng=sum(r['truth_label'] == 'NG' for r in images),
            after_updates=bool(
                context.settings['fixed_test'].get('after_updates', True)
            ),
        )
    if not production.backbone.exists():
        raise ValueError(f'Missing backbone: {production.backbone}')
    if (
        root_sources is not None
        and not context.source('initial_ok_source').is_dir()
    ):
        report['initial_data'] = dict(
            status='NO_INITIAL_OK_FOR_DEFAULT_PRODUCT', training_executed=False
        )
    elif context.settings.get('initial_ok_source'):
        from apl_autotraining.nonchiprc.receiving.prepare_source import (
            inspect_initial,
        )

        plan, _rows = inspect_initial(
            context,
            None,
            context.settings.get('initial_ok_policy', 'filename_ok'),
        )
        report['initial_data'] = dict(
            side_images=plan['side_images'],
            model_groups=plan['model_groups'],
            excluded_images=plan['excluded_images'],
            policy=plan['policy'],
            training_executed=False,
        )
    if context.settings.get('rs_adapter') == 'apl_manual':
        from apl_autotraining.nonchiprc.review.defect_filter import DefectFilter

        tri = read(context.root / 'config/tri_integration.json')
        from apl_autotraining.nonchiprc.inference.apl_result_policy import (
            LEGACY,
            configured,
        )
        from apl_autotraining.nonchiprc.review.manual_folder_service import (
            processing_options,
        )

        if configured(context.settings) != tri.get(
            'nonchiprc_result_policy', LEGACY
        ):
            raise ValueError(
                'APL result policy differs between deployment.json and tri_integration.json'
            )
        rules = DefectFilter(context.root, tri)
        report['manual_review'] = dict(
            tri_format=tri['merge']['format'],
            processing=processing_options(context.settings),
            window_output=tri['merge'].get('window_output', 'empty'),
            component_result_policy=configured(context.settings),
            external_rs_enabled=tri.get('review_ingress_enabled', True),
            truth_source='HUMAN_FOLDER_CLASSIFICATION',
            defect_rules_sha256=rules.sha256,
            defect_rule_counts={k: len(v) for k, v in rules.codes.items()},
            exclusion_scope='whole_component',
            initial_images_per_group=context.settings['manual_review'][
                'initial_images_per_group'
            ],
        )
    return report


def verify_source(context):
    manifest = read(context.root / 'SOURCE_COPY_MANIFEST.json')
    source = Path(manifest['source'])
    changed = [
        name
        for name, expected in manifest['files'].items()
        if not (source / name).is_file() or sha(source / name) != expected
    ]
    return dict(
        source=str(source),
        verified_files=len(manifest['files']),
        source_unchanged=not changed,
        changed=changed,
    )


def report(context):
    from apl_autotraining.nonchiprc.inference.worker import (
        batches,
        confirmed_rows,
        job_path,
    )

    statuses = Counter(
        read(job_path(context, p.parent.name), {}).get('status', 'QUEUED')
        for p in batches(context)
    )
    try:
        if context.settings.get('multi_product'):
            feedback = {}
            for product in sorted(
                set(context.settings.get('products', {}))
                | set(context.queue.products())
            ):
                labels, pending = confirmed_rows(context.for_product(product))
                feedback[product] = dict(
                    confirmed_images=len(labels), pending_rs=len(pending)
                )
        else:
            labels, pending = confirmed_rows(context)
            feedback = dict(
                confirmed_images=len(labels), pending_rs=len(pending)
            )
    except (ValueError, OSError) as exc:
        feedback = dict(status='CONFLICT', error=str(exc))
    result = dict(
        created_at=now(),
        product=context.product,
        jobs=dict(statuses),
        feedback=feedback,
        receiver=read(context.state / 'receiver.json', {}),
        worker=read(context.state / 'worker_heartbeat.json', {}),
        update=read(context.state / 'update.json', {}),
    )
    if context.settings.get('multi_product'):
        summaries = []
        for job_path in (context.runtime / 'background_updates').glob(
            '*/job.json'
        ):
            job = read(job_path)
            summaries.append(
                {
                    key: job.get(key)
                    for key in [
                        'product',
                        'status',
                        'cutoff',
                        'finished_at',
                        'published_at',
                        'error',
                        'publication_error',
                    ]
                }
            )
        result['background_updates'] = sorted(
            summaries, key=lambda row: row.get('cutoff') or ''
        )[-30:]
        result['update_admission'] = [
            read(p) for p in (context.state / 'update_admission').glob('*.json')
        ]
        result['update_requests'] = [
            read(p) for p in (context.state / 'update_requests').glob('*.json')
        ]
        result['bootstrap_requests'] = [
            read(p)
            for p in (context.state / 'bootstrap_requests').glob('*.json')
        ]
    path = (
        context.root
        / 'reports'
        / (datetime.now(TAIPEI).strftime('%Y-%m-%d_%H%M%S') + '.json')
    )
    atomic(path, result)
    return dict(
        report=str(path),
        jobs=dict(statuses),
        feedback=feedback,
        update_requests=dict(
            Counter(
                row.get('status', 'INVALID')
                for row in result.get('update_requests', [])
            )
        ),
        bootstrap_requests=dict(
            Counter(
                row.get('status', 'INVALID')
                for row in result.get('bootstrap_requests', [])
            )
        ),
    )


def bootstrap_configured(
    context, source=None, prepare_only=False, dry_run=False, policy=None
):
    """Read initial OK/AOI/RS paths from JSON unless a delivery root is explicitly supplied."""
    from apl_autotraining.nonchiprc.inference.worker import bootstrap

    if source is None:
        context.resolve_sources()
    if source is not None or context.settings.get('initial_ok_source'):
        from apl_autotraining.nonchiprc.receiving.prepare_source import prepare

        policy = policy or context.settings.get(
            'initial_ok_policy', 'filename_ok'
        )
        with singleton(context.state / 'receiver.process.lock'):
            preparation = prepare(context, source, policy, dry_run)
        if prepare_only or dry_run:
            return preparation
        return dict(preparation=preparation, training=bootstrap(context))
    if prepare_only or policy:
        raise ValueError(
            'Set initial_ok_source in config/deployment.json or supply --source'
        )
    # Retain support for an already arranged manual training directory.
    return bootstrap(context, dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'command',
        choices=[
            'check',
            'verify-source',
            'bootstrap',
            'receiver',
            'worker',
            'updater',
            'infer',
            'update',
            'report',
            'add-product',
            'request-update',
        ],
    )
    parser.add_argument(
        '--product',
        help='Product for bootstrap/update/add-product; worker routes every batch automatically',
    )
    parser.add_argument(
        '--initial-ok-source',
        type=Path,
        help='Confirmed initial OK directory for bootstrap/add-product',
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='bootstrap: select product, register and monitor initial training',
    )
    parser.add_argument(
        '--all-products',
        action='store_true',
        help='bootstrap: queue every initial OK product, missing components only',
    )
    parser.add_argument(
        '--export-only',
        action='store_true',
        help='infer only: export existing completed decisions without running models',
    )
    parser.add_argument(
        '--once', action='store_true', help='One scan/work cycle, then exit'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Plan GPU actions without launching the engine',
    )
    parser.add_argument(
        '--review-date',
        help='Update/request-update: gate statistics date YYYY-MM-DD',
    )
    parser.add_argument(
        '--request-id',
        help='request-update/bootstrap: optional idempotent request ID',
    )
    parser.add_argument(
        '--request-window-minutes',
        type=int,
        help='request-update only: wall-clock time allowed for this request',
    )
    parser.add_argument(
        '--source',
        type=Path,
        help='KS delivery root; bootstrap discovers OK/AOI/RS folders',
    )
    parser.add_argument(
        '--prepare-only',
        action='store_true',
        help='Bootstrap: prepare initial OK from JSON paths (or --source); no training',
    )
    parser.add_argument(
        '--ok-policy',
        choices=['whole_folder_confirmed', 'filename_ok'],
        help='Initial label authority; defaults to the configured policy',
    )
    args = parser.parse_args()
    context = Context()
    selections = None
    if args.interactive:
        if (
            args.command != 'bootstrap'
            or args.prepare_only
            or args.product
            or args.source
            or args.initial_ok_source
            or args.all_products
        ):
            parser.error(
                '--interactive is for bootstrap product selection; do not combine with source/product/prepare-only'
            )
        from apl_autotraining.nonchiprc.training.initial_setup import (
            choose_initial,
        )

        selection = choose_initial(context)
        if selection is None:
            print('已離開，沒有送出建模申請。', flush=True)
            return 0
        if isinstance(selection, list):
            selections = selection
            args.all_products = True
        else:
            args.product, args.initial_ok_source = selection
    if args.all_products:
        if (
            args.command != 'bootstrap'
            or args.product
            or args.initial_ok_source
            or args.source
            or args.prepare_only
            or args.request_id
            or not context.settings.get('multi_product')
        ):
            parser.error(
                '--all-products requires multi-product bootstrap without product/source/prepare-only/request-id'
            )
    if args.initial_ok_source is not None and args.command not in {
        'bootstrap',
        'add-product',
    }:
        parser.error(
            '--initial-ok-source applies only to bootstrap/add-product'
        )
    if (
        args.command == 'bootstrap'
        and args.initial_ok_source is not None
        and (args.source or args.prepare_only)
    ):
        parser.error(
            '--initial-ok-source cannot be combined with --source/--prepare-only'
        )
    if (
        args.command == 'bootstrap'
        and (args.interactive or args.initial_ok_source is not None)
        and not context.settings.get('multi_product')
    ):
        parser.error(
            'Initial product selection/registration requires multi_product=true'
        )
    if args.command == 'add-product':
        if not args.product:
            parser.error('add-product requires --product')
        product_context = context.for_product(args.product)
        from apl_autotraining.nonchiprc.training.initial_setup import (
            register_product,
        )

        register_product(
            product_context, initial_ok_source=args.initial_ok_source
        )
        print(
            json.dumps(
                dict(
                    status='PRODUCT_REGISTERED',
                    product=args.product,
                    config=str(product_context.config),
                    note='Initial models must be trained/imported before this product can infer',
                ),
                ensure_ascii=False,
            )
        )
        return 0
    if args.product:
        context = context.for_product(args.product)
    if args.review_date and args.command not in {'update', 'request-update'}:
        parser.error('--review-date applies only to update/request-update')
    if args.request_id and args.command not in {'request-update', 'bootstrap'}:
        parser.error('--request-id applies only to request-update/bootstrap')
    if (
        args.request_window_minutes is not None
        and args.command != 'request-update'
    ):
        parser.error('--request-window-minutes applies only to request-update')
    if args.export_only and args.command != 'infer':
        parser.error('--export-only applies only to infer')
    if (
        args.source or args.prepare_only or args.ok_policy
    ) and args.command != 'bootstrap':
        parser.error(
            '--source/--prepare-only/--ok-policy apply only to bootstrap'
        )
    if (
        args.command == 'bootstrap'
        and context.settings.get('multi_product')
        and not args.prepare_only
    ):
        if args.all_products:
            from apl_autotraining.nonchiprc.training.bootstrap_requests import (
                submit_all,
            )
            from apl_autotraining.nonchiprc.training.initial_setup import (
                all_initial_sources,
                watch_initial_many,
            )

            requests = submit_all(
                context,
                selections
                if selections is not None
                else all_initial_sources(context),
                policy=args.ok_policy,
                dry_run=args.dry_run,
            )
            if args.interactive and not args.dry_run:
                requests = watch_initial_many(requests)
            failed = any(
                row['status']
                in {'FAILED', 'INTERRUPTED', 'EXPIRED', 'PUBLICATION_REJECTED'}
                for row in requests
            )
            value = dict(
                status='FAILED'
                if failed
                else (
                    'PLANNED'
                    if args.dry_run
                    else 'COMPLETED'
                    if all(
                        row['status'] in {'COMPLETED', 'SKIPPED'}
                        for row in requests
                    )
                    else 'QUEUED'
                ),
                requests=requests,
            )
            print(json.dumps(value, ensure_ascii=False, indent=2))
            return 1 if failed else 0
        from apl_autotraining.nonchiprc.training.bootstrap_requests import (
            submit_or_run,
        )

        value = submit_or_run(
            context,
            source=args.source,
            policy=args.ok_policy,
            initial_ok_source=args.initial_ok_source,
            request_id=args.request_id,
            dry_run=args.dry_run,
        )
        print(
            f"{context.product}：補建 {len(value.get('expected_components',[]))} 個元件；"
            f"略過 {len(value.get('skipped_components',[]))} 個已有模型元件",
            flush=True,
        )
        if (
            args.interactive
            and not args.dry_run
            and value.get('status') in {'QUEUED', 'STARTED'}
        ):
            from apl_autotraining.nonchiprc.training.initial_setup import (
                watch_initial,
            )

            value = watch_initial(value['request'])
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0
    if args.command == 'request-update':
        if not args.review_date:
            parser.error('request-update requires --review-date')
        from apl_autotraining.nonchiprc.training.update_requests import enqueue

        value = enqueue(
            context,
            review_date=args.review_date,
            request_id=args.request_id,
            window_minutes=args.request_window_minutes,
            dry_run=args.dry_run,
        )
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0
    if args.command == 'check':
        value = check(context)
    elif args.command == 'verify-source':
        value = verify_source(context)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0 if value['source_unchanged'] else 1
    elif args.command == 'report':
        value = report(context)
    elif args.command == 'receiver':
        from apl_autotraining.nonchiprc.receiving.receiver import scan_once

        if args.dry_run:
            value = dict(
                aoi_source=str(context.source('aoi_source')),
                rs_source=str(context.source('rs_source')),
                note='No scans or snapshots performed',
            )
        else:
            with singleton(context.state / 'receiver.process.lock'):
                if not args.once:
                    from apl_autotraining.nonchiprc.deployment.runtime_console import (
                        attach,
                    )

                    attach(context, '10')
                if context.settings.get('multi_product'):
                    from apl_autotraining.nonchiprc.receiving.receiver_service import (
                        run_receiver,
                    )

                    value = run_receiver(context, once=args.once)
                else:
                    while True:
                        value = scan_once(context)
                        if args.once:
                            break
                        time.sleep(float(context.settings['poll_seconds']))
    else:
        from apl_autotraining.nonchiprc.inference.worker import (
            batches,
            infer_batch,
            update_once,
            work_once,
        )

        context.production()  # Validate output isolation before obtaining the shared GPU lock.
        owner_lock = (
            'update.process.lock'
            if args.command in {'update', 'updater'}
            else 'gpu.process.lock'
        )
        with singleton(context.state / owner_lock), ExitStack() as cleanup:
            if args.command == 'worker' and not args.once and not args.dry_run:
                context._inference_only = True
                from apl_autotraining.nonchiprc.deployment.runtime_console import (
                    attach,
                    notify,
                )

                attach(context, '20')
                notify(context, 'worker_start')
            if args.command == 'updater' and not args.once and not args.dry_run:
                from apl_autotraining.nonchiprc.deployment.runtime_console import (
                    attach,
                    notify,
                )

                attach(context, '25')
                notify(context, 'updater_start')
            # Stop the inference child BEFORE relinquishing the shared GPU lock,
            # including errors and Ctrl+C. A later 21 starts a new bounded session.
            cleanup.callback(context.close_inference_session)

            def close_updates():
                folders = getattr(context, '_manual_folders', None)
                if folders is not None:
                    folders.close()
                evaluation = getattr(context, '_fixed_tests', None)
                if evaluation is not None:
                    evaluation.close()
                manager = getattr(context, '_updates', None)
                if manager is not None:
                    manager.close()

            cleanup.callback(close_updates)
            if args.command == 'bootstrap':
                value = bootstrap_configured(
                    context,
                    args.source,
                    args.prepare_only,
                    args.dry_run,
                    args.ok_policy,
                )
            elif args.command == 'update':
                if context.settings.get('multi_product') and not args.dry_run:
                    from apl_autotraining.nonchiprc.training.background_updates import (
                        UpdateManager,
                    )

                    context._updates = UpdateManager(context)
                    value = context._updates.start(
                        context.product, review_date=args.review_date
                    )
                    while context._updates.processes:
                        context._updates.poll()
                        time.sleep(0.25)
                    context._updates.poll()
                    value = (
                        read(Path(value['job'])) if value.get('job') else value
                    )
                else:
                    value = update_once(
                        context, args.dry_run, review_date=args.review_date
                    )
            elif args.command == 'infer':
                if args.export_only:
                    from apl_autotraining.nonchiprc.review.result_export import (
                        publish_completed,
                    )

                    value = [
                        publish_completed(
                            context.for_product(read(path)['product']),
                            path,
                            args.dry_run,
                        )
                        for path in batches(context)
                    ]
                else:
                    value = [
                        infer_batch(context, path, args.dry_run)
                        for path in batches(context)
                    ]
            else:
                database_attempt = 0
                while True:
                    try:
                        if args.command == 'updater':
                            from apl_autotraining.nonchiprc.training.update_service import (
                                work_once as update_cycle,
                            )

                            value = update_cycle(context, args.dry_run)
                        else:
                            value = work_once(
                                context, args.dry_run, inference_only=True
                            )
                    except sqlite3.OperationalError as exc:
                        from apl_autotraining.storage.database_retry import (
                            pause,
                            retryable,
                        )

                        if not retryable(exc):
                            raise
                        database_attempt += 1
                        time.sleep(pause(context, exc, database_attempt))
                        continue
                    if database_attempt:
                        from apl_autotraining.storage.database_retry import (
                            recovered,
                        )

                        recovered(context)
                        database_attempt = 0
                    if args.once or args.dry_run:
                        break
                    if args.command == 'updater':
                        time.sleep(
                            float(
                                context.settings.get(
                                    'update_service_poll_seconds', 0.5
                                )
                            )
                        )
                    elif context.settings.get('multi_product'):
                        if not any(
                            row.get('batch_id')
                            and row.get('status') == 'COMPLETED'
                            for row in value
                        ):
                            time.sleep(
                                float(
                                    context.settings.get(
                                        'worker_idle_seconds', 0.25
                                    )
                                )
                            )
                    else:
                        time.sleep(float(context.settings['poll_seconds']))
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            'Stopped. Stage receipts are retained for recovery.',
            file=sys.stderr,
        )
        raise SystemExit(130)
    except Exception as exc:
        import traceback

        try:
            log = layout.engine_root() / 'runtime/logs/worker_errors.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open('a', encoding='utf-8') as stream:
                stream.write('\n' + now() + ' ' + repr(sys.argv) + '\n')
                traceback.print_exc(file=stream)
        except OSError:
            pass
        print(f'ERROR: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
