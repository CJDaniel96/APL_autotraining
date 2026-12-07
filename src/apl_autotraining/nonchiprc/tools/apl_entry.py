"""APL report entry; legacy training delegates to the shared production entry."""

import subprocess
import sys
from contextlib import ExitStack

from apl_autotraining.deployment import layout
from apl_autotraining.deployment.data_root_bootstrap import (
    configured_root,
    file_lock,
    load,
    sync,
)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {'train', 'replay', 'evaluate'}:
        raise ValueError('Expected train, replay or evaluate')
    action = sys.argv[1]
    root = layout.engine_root()
    if action == 'train':
        return subprocess.call(
            [
                'powershell.exe',
                '-NoProfile',
                '-ExecutionPolicy',
                'Bypass',
                '-File',
                str(root / 'tools/production_entry.ps1'),
                'initial',
                *sys.argv[2:],
            ]
        )
    if action == 'replay':
        raise ValueError(
            'Use shared 10/20/25 and manually copy live_replay MAP/XML and RS; batch APL replay is retired'
        )
    settings = load(root / 'config/deployment.json')
    data = configured_root(root, settings)
    with ExitStack() as locks:
        with file_lock(data / '.sync.lock', timeout=30):
            engine = sync(root, data, settings)
            names = ['report']
            for name in names:
                locks.enter_context(
                    file_lock(data / '.active' / (name + '.lock'))
                )
        env = dict(
            layout.child_environment(engine),
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUTF8='1',
            PYTHONIOENCODING='utf-8',
            KS_V9_DATA_MIRROR='1',
        )
        return subprocess.call(
            [
                sys.executable,
                '-B',
                '-u',
                '-X',
                'utf8',
                '-m',
                'apl_autotraining.nonchiprc.deployment.apl_test',
                '--root',
                str(engine),
                action,
                *sys.argv[2:],
            ],
            env=env,
        )


if __name__ == '__main__':
    raise SystemExit(main())
