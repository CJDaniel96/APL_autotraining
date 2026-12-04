"""Run the independent OK collector using the one deployment configuration."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main(argv=None):
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument(
        '--config',
        type=Path,
        default=Path(__file__).resolve().parents[2] / 'config/deployment.json',
    )
    command.add_argument('--dry-run', action='store_true')
    command.add_argument('--max-groups', type=int, default=0)
    command.add_argument(
        '--audit',
        action='store_true',
        help='Explicit full source/output verification',
    )
    args = command.parse_args(argv)
    settings = json.loads(args.config.read_text(encoding='utf-8-sig'))
    source = args.config.resolve().parent.parent
    data_root = Path(settings['data_root'])
    if not data_root.is_absolute():
        raise ValueError('data_root must be an absolute path')
    engine = data_root / 'engine'
    options = settings.get('ok_collector', {})
    if settings.get('initial_ok_policy') != 'whole_folder_confirmed':
        raise ValueError(
            'Collector filenames require initial_ok_policy=whole_folder_confirmed'
        )

    def input_path(value):
        if isinstance(value, list):
            return [input_path(item) for item in value]
        path = Path(value)
        return str(
            path.resolve() if path.is_absolute() else (engine / path).resolve()
        )

    initial = settings.get('initial_ok_root')
    if not initial and not options.get('output_root'):
        raise ValueError(
            'Set initial_ok_root or ok_collector.output_root to the ok image root'
        )
    deployment = str(source / 'deployment')
    if deployment not in sys.path:
        sys.path.insert(0, deployment)
    from line_adapter import collector_configuration

    adapter_config, station_map = collector_configuration(settings, input_path)
    normalized = dict(
        python=settings['python'],
        aoi_source=input_path(
            options.get('aoi_source', settings['aoi_source'])
        ),
        rs_source=input_path(options.get('rs_source', settings['rs_source'])),
        output_root=input_path(options.get('output_root') or initial),
        products=options.get('products', []),
        images_per_group=options.get('images_per_group', 7),
        grouping=settings.get('grouping', 'shared'),
        view=settings.get('view', 'side'),
        station_map=station_map,
        adapter_config=adapter_config,
        from_date=options.get('from_date'),
        to_date=options.get('to_date'),
        source_scan=options.get('source_scan', settings.get('source_scan', {})),
    )
    if (
        data_root.resolve() == source
        or data_root.resolve().is_relative_to(source)
        or source.is_relative_to(data_root.resolve())
    ):
        raise ValueError('Program and data_root must be separate')
    state = data_root / 'ok_collector_control'
    state.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(
        '_standalone_ok_collector', Path(__file__).with_name('collector.py')
    )
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    config = state / 'collector.effective.json'
    collector.shared_collector.atomic_json(config, normalized)
    forwarded = ['--config', str(config), '--max-groups', str(args.max_groups)]
    if args.dry_run:
        forwarded.append('--dry-run')
    if args.audit:
        forwarded.append('--audit')
    return collector.main(forwarded)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f'[失敗] {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
