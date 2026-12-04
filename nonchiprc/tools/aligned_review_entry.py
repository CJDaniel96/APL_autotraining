"""Manually release one old experiment review day; never train or infer here."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT / 'tools')]
from common import Context, read
from data_root_bootstrap import configured_root, sync, file_lock
from historical_review_folders import Reference
from manual_review import ManualReview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'release'])
    parser.add_argument('day', nargs='?')
    args = parser.parse_args()
    settings = read(ROOT / 'config/deployment.json')
    data = configured_root(ROOT, settings)
    with file_lock(data / '.sync.lock', timeout=30):
        engine = sync(ROOT, data, settings)
    context = Context(engine)
    manual = ManualReview(context)
    try:
        with file_lock(data / '.aligned_review_release.lock'):
            with file_lock(manual.state / 'operator.lock'):
                service = Reference(context)
                if args.action == 'status':
                    result = dict(
                        manual_review_root=str(manual.root),
                        replay_clock=service.current_day(),
                        next_simulation_day=next(
                            (
                                d
                                for d in sorted(service.days)
                                if d > service.current_day()
                            ),
                            None,
                        ),
                        exported_images=manual.db.execute(
                            'SELECT count(*) FROM exported'
                        ).fetchone()[0],
                        imported_images=manual.db.execute(
                            'SELECT count(*) FROM imported'
                        ).fetchone()[0],
                        feedback_mode='HUMAN_FOLDERS',
                    )
                else:
                    day = (
                        args.day
                        or input(
                            '請輸入要模擬人工分類的日期，例如 2026-07-02：'
                        ).strip()
                    )
                    result = service.simulate_folders(manual, day)
                print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        manual.close()
        if getattr(context, '_queue', None):
            context.queue.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        print('Aligned review release failed: ' + str(exc), file=sys.stderr)
        raise SystemExit(1)
