"""Operator entrypoints: initial export, three-bucket export, human label import."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT / 'tools')]
from common import Context, read
from data_root_bootstrap import configured_root, sync, file_lock
from manual_review import ManualReview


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
    settings = read(ROOT / 'config/deployment.json')
    data = configured_root(ROOT, settings)
    with file_lock(data / '.sync.lock', timeout=30):
        engine = sync(ROOT, data, settings)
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
