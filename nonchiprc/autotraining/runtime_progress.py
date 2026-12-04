"""Structured display events in existing background logs, without changing work."""

import json
import os


def emit_progress(phase, **fields):
    if os.environ.get('KS_WORKLOAD_ROLE') != 'background':
        return
    try:
        print(
            '\n__KS_STATUS__'
            + json.dumps(dict(phase=phase, **fields), ensure_ascii=False),
            flush=True,
        )
    except Exception:
        pass
