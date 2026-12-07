"""Private serial host for the unchanged production_runner.run_batch API."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.inference.inference_session import (
    RESPONSE_PREFIX,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    extractor, extractor_key = None, None
    detector_cache = None
    routes_since_cleanup = 0
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request['id']
            command = request['command']
            if (
                len(command) < 9
                or command[5:7]
                != [
                    '-m',
                    layout.module_name('autotraining/production_runner.py'),
                ]
                or command[7] != '--config'
                or not Path(command[8])
                .resolve()
                .is_relative_to(root / 'config')
            ):
                raise ValueError('Unexpected production inference command')
            # Use the existing parser/defaults and API, rather than copying inference rules.
            import apl_autotraining.nonchiprc.inference.production_runner as runner

            previous_argv = sys.argv
            try:
                sys.argv = command[6:]
                args = runner.parse_args()
            finally:
                sys.argv = previous_argv
            if args.input is None or args.output is None or args.dry_run:
                raise ValueError(
                    'Deployment inference requires one explicit input/output batch'
                )
            production = runner.load_production_config(
                args.config, workspace_root=root
            )  # Fresh JSON each batch.
            settings_path = root / 'config/deployment.json'
            settings = (
                json.loads(settings_path.read_text(encoding='utf-8-sig'))
                if settings_path.exists()
                else {}
            )
            args.cpu_gpu_overlap = bool(settings.get('cpu_gpu_overlap', False))
            from apl_autotraining.nonchiprc.inference.inference_options import (
                options as inference_options,
            )

            for name, value in inference_options(settings).items():
                setattr(args, name, value)
            if hasattr(production, 'model_root'):
                from apl_autotraining.nonchiprc.inference.model_cache import (
                    DetectorCache,
                )

                if detector_cache is None:
                    detector_cache = DetectorCache(
                        int(settings.get('detector_cache_mb', 256))
                        * 1024
                        * 1024,
                        reserve_bytes=int(
                            settings.get('system_memory_reserve_mb', 4096)
                        )
                        * 1024
                        * 1024,
                    )
                args.detector_cache = detector_cache
                args.cleanup_every_routes = 0
                # Preload a bounded set once; all later loads use the same cache.
                if detector_cache.misses == 0:
                    from apl_autotraining.nonchiprc.registry.production_registry import (
                        load_registry,
                    )

                    registry = load_registry(production.registry_path)
                    preload = int(settings.get('max_preload_models', 16))
                    for unit in list(registry.get('models', {}).values())[
                        :preload
                    ]:
                        version = next(
                            (
                                v
                                for v in unit.get('versions', [])
                                if v.get('version_id')
                                == unit.get('active_version')
                            ),
                            None,
                        )
                        if version and unit.get('backend') != 'patchcore':
                            detector_cache.get(
                                production.model_root / version['model_path']
                            )
            key = (str(production.backbone.resolve()), args.device)
            if extractor_key != key:
                extractor = None
                import gc

                gc.collect()
                if 'torch' in sys.modules:
                    torch = sys.modules['torch']
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            args.shared_extractor = extractor
            input_root = args.input.resolve()
            summary = runner.run_batch(
                args,
                production,
                product=runner.resolve_batch_product(
                    args.product,
                    input_root,
                    production.registry_path,
                    production.product,
                ),
                date=runner.resolve_batch_date(
                    args.production_date, input_root
                ),
                input_root=input_root,
                output_root=args.output.resolve(),
            )
            extractor, extractor_key = args.shared_extractor, key
            routes_since_cleanup += int(
                (summary or {}).get('planned_model_routes', 0)
            )
            if routes_since_cleanup >= int(
                settings.get('cleanup_every_routes', 128)
            ):
                import gc

                gc.collect()
                routes_since_cleanup = 0
            response = dict(id=request_id, ok=True)
        except BaseException as exc:
            traceback.print_exc()
            response = dict(
                id=request_id, ok=False, error=f'{type(exc).__name__}: {exc}'
            )
            print('\n' + RESPONSE_PREFIX + json.dumps(response), flush=True)
            return 1  # Partial output must be inspected; never auto-replay a failed batch.
        print('\n' + RESPONSE_PREFIX + json.dumps(response), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
