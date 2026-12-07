"""Optional maintenance commands; not part of the resident inference hot path."""

import argparse
import json
import sys
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    inside,
    now,
)
from apl_autotraining.storage.storage_io import read


def main():
    parser = argparse.ArgumentParser(description='影像反查／舊更新副本封存工具')
    parser.add_argument('--root', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    trace = commands.add_parser(
        'trace', help='建立或更新反查索引；不推論、不更新模型'
    )
    for flag in ['product', 'date', 'component', 'name', 'sha256']:
        trace.add_argument('--' + flag)
    trace.add_argument('--limit', type=int, default=20)
    trace.add_argument('--verify', action='store_true')
    cleanup = commands.add_parser(
        'cleanup', help='預設只產生清單；--apply 指定已產生的清單'
    )
    cleanup.add_argument('--retention-days', type=int, default=30)
    cleanup.add_argument('--apply', type=Path)
    args = parser.parse_args()
    root = (args.root or layout.engine_root()).resolve()
    if not (root / 'config/deployment.json').is_file():
        raise ValueError('Missing deployment configuration')
    if args.command == 'trace':
        from apl_autotraining.nonchiprc.review.image_trace import find

        result = find(
            root,
            product=args.product,
            date=args.date,
            component=args.component,
            name=args.name,
            sha256=args.sha256,
            limit=args.limit,
            verify=args.verify,
        )
    else:
        from apl_autotraining.storage.storage_cleanup import apply, preview

        if args.apply:
            plan_path = inside(root, args.apply)
            result = apply(root, read(plan_path))
        else:
            result = preview(root, retention_days=args.retention_days)
            output = inside(
                root,
                root
                / 'reports/storage_cleanup'
                / (
                    'preview_'
                    + now().replace(':', '').replace('+', '_')
                    + '.json'
                ),
            )
            atomic(output, result)
            result = dict(
                status='PREVIEW_ONLY',
                report=str(output),
                candidates=len(result['candidates']),
                retention_days=args.retention_days,
                note='沒有刪除資料。套用時請先停止25；10/20可保持運作，工具需取得XML批次邊界。歷史影像與模型內容均保留。',
            )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
