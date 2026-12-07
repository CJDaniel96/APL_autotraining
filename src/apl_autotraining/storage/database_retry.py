"""Reconnect transient queue failures without relabeling or discarding any jobs."""

import sqlite3
import traceback

from apl_autotraining.nonchiprc.deployment.common import atomic, now, read


def retryable(exc):
    message = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and any(
        value in message
        for value in (
            'disk i/o error',
            'database is locked',
            'database is busy',
            'database table is locked',
        )
    )


def pause(context, exc, attempt, *, role='worker'):
    delay = min(30, 2 ** min(attempt - 1, 5))
    owner = getattr(context, '_owner', context)
    queue = getattr(owner, '_queue', None)
    if queue is not None:
        try:
            queue.close()
        except sqlite3.Error:
            owner._queue = None
    owner._recovery_checked = False
    record = dict(
        status='RETRYING',
        at=now(),
        attempt=attempt,
        retry_seconds=delay,
        error=str(exc),
        sqlite_errorcode=getattr(exc, 'sqlite_errorcode', None),
        sqlite_errorname=getattr(exc, 'sqlite_errorname', None),
    )
    try:
        atomic(context.state / (role + '_database_retry.json'), record)
        log = context.runtime / 'logs' / (role + '_database_retry.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        # Preserve the first failure and occasional reminders without filling the disk.
        if attempt == 1 or attempt % 10 == 0:
            with log.open('a', encoding='utf-8') as stream:
                stream.write('\n' + now() + ' attempt=' + str(attempt) + '\n')
                traceback.print_exception(
                    type(exc), exc, exc.__traceback__, file=stream
                )
    except OSError:
        pass
    if getattr(getattr(context, '_owner', context), '_status_console', None):
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        notify(context, 'database_issue', exc, delay)
    else:
        print(
            f'{role}: queue database unavailable ({exc}); reconnecting in {delay}s. Saved jobs retained.',
            flush=True,
        )
    return delay


def recovered(context, *, role='worker'):
    path = context.state / (role + '_database_retry.json')
    try:
        record = read(path, {})
        record.update(status='RECOVERED', recovered_at=now())
        atomic(path, record)
    except (OSError, ValueError):
        pass
    if getattr(getattr(context, '_owner', context), '_status_console', None):
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        notify(context, 'database_recovered')
    else:
        print(role + ': queue database connection recovered.', flush=True)
