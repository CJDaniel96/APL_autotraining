"""Private background update entrypoint; never publishes a live generation itself."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / 'autotraining'))
    from background_updates import run_job

    run_job(args.root, args.job)


if __name__ == '__main__':
    main()
