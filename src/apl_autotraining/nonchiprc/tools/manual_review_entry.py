"""Operator entrypoints: initial export, three-bucket export, human label import."""

import argparse
import json
import sys

from apl_autotraining.deployment import layout
from apl_autotraining.deployment.data_root_bootstrap import (
    configured_root,
    file_lock,
    sync,
)
from apl_autotraining.nonchiprc.deployment.common import Context, read
from apl_autotraining.nonchiprc.review.manual_review import ManualReview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action',
        choices=[
            'initial',
            'export',
            'import',
            'status',
            'holdout',
            'evaluate',
        ],
    )
    parser.add_argument('batch', nargs='?')
    args = parser.parse_args()
    settings = read(layout.engine_root() / 'config/deployment.json')
    data = configured_root(layout.engine_root(), settings)
    with file_lock(data / '.sync.lock', timeout=30):
        engine = sync(layout.engine_root(), data, settings)
    context = Context(engine)
    service = ManualReview(context)
    try:
        with file_lock(service.state / 'operator.lock'):
            service.recover()
            if args.action == 'initial':
                result = service.initial()
            elif args.action == 'export':
                result = service.samples()
            elif args.action == 'holdout':
                value = args.batch or input(
                    '貼上隔離測試資料的根目錄（包含 MAP 與 XML）：'
                ).strip().strip('"')
                result = service.holdout(value)
            elif args.action == 'evaluate':
                result = service.evaluate()
            elif args.action == 'status':
                result = dict(
                    root=str(service.root),
                    batches=service.db.execute(
                        'SELECT count(*) FROM packets'
                    ).fetchone()[0],
                    exported_images=service.db.execute(
                        'SELECT count(*) FROM exported'
                    ).fetchone()[0],
                    confirmed_images=service.db.execute(
                        'SELECT count(*) FROM imported'
                    ).fetchone()[0],
                )
            else:
                value = args.batch or input(
                    '貼上分好類的日期或產品資料夾完整路徑：'
                ).strip().strip('"')
                result = service.import_packet(value)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        service.close()
        if getattr(context, '_queue', None):
            context.queue.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print(f'人工分類作業失敗：{exc}', file=sys.stderr)
        raise SystemExit(1)
