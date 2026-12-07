"""Manually release one old experiment review day; never train or infer here."""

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
from apl_autotraining.nonchiprc.review.historical_review_folders import (
    Reference,
)
from apl_autotraining.nonchiprc.review.manual_review import ManualReview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'release'])
    parser.add_argument('day', nargs='?')
    args = parser.parse_args()
    settings = read(layout.engine_root() / 'config/deployment.json')
    data = configured_root(layout.engine_root(), settings)
    with file_lock(data / '.sync.lock', timeout=30):
        engine = sync(layout.engine_root(), data, settings)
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
