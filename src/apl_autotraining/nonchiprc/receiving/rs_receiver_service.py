"""Supervised RS ingestion owned by BAT 10; no model or update policy changes.

Only this child writes rs_receiver.json. The AOI owner alone writes
receiver.json, including its backwards-compatible RS status summary.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import traceback
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    Context,
    LockBusy,
    atomic,
    now,
    read,
    singleton,
)
from apl_autotraining.nonchiprc.deployment.managed_process import ManagedProcess


def initial_state(context):
    path = context.state / 'rs_receiver.json'
    if path.exists():
        return read(path)
    old = read(context.state / 'receiver.json', {})
    # Preserve partial legacy TXT offsets, Bak settle times and SQLite migration
    # flags. The original receiver file stays intact for older v12 rollback.
    state = {key: value for key, value in old.items() if key.startswith('rs_')}
    state.update(
        schema_version=1, inherited_from='receiver.json', inherited_at=now()
    )
    atomic(path, state)
    return state


def summary(
    context, state, status, *, seconds=None, error=None, retry_seconds=None
):
    value = dict(
        schema_version=1,
        at=now(),
        pid=os.getpid(),
        status=status,
        rs_record_count=state.get('rs_record_count', 0),
        rs_issues=state.get('rs_issues', []),
    )
    if seconds is not None:
        value['scan_seconds'] = seconds
    if error is not None:
        value['error'] = str(error)
    if retry_seconds is not None:
        value['retry_seconds'] = retry_seconds
    atomic(context.state / 'rs_receiver_summary.json', value)


def relevant(events, settings):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import load

    suffix = load(settings).input_suffix(settings)
    # Folder names and overflow request a reconciliation. Outer RunLog/NG.log
    # writes do not repeatedly trigger scans of every historical Bak TXT.
    return any(
        path is None
        or Path(path).name.lower().endswith(suffix)
        or not Path(path).suffix
        for path in events
    )


def waiting_files(state, settings=None):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import load

    return load(settings or {'rs_adapter': 'bak'}).waiting_files(state)


def run(context):
    from apl_autotraining.nonchiprc.deployment.runtime_console import (
        attach,
        notify,
    )
    from apl_autotraining.nonchiprc.receiving.directory_watch import (
        DirectoryWatch,
    )
    from apl_autotraining.nonchiprc.receiving.receiver import scan_rs
    from apl_autotraining.storage.database_retry import (
        pause,
        recovered,
        retryable,
    )

    state = initial_state(context)
    ui = attach(context, '10-RS')
    ui.emit('啟動', 'RS背景接收已啟動；AOI收件持續運作，沿用既有RS進度')
    watch = None
    last_scan = float('-inf')
    attempt = 0
    database_attempt = 0
    interval = max(
        0.5, float(context.settings.get('receiver_reconcile_seconds', 30))
    )
    poll = max(0.05, float(context.settings.get('receiver_poll_seconds', 0.5)))
    summary(context, state, 'STARTED')
    try:
        while True:
            clock = time.monotonic()
            try:
                if watch is None:
                    watch = DirectoryWatch(context.source('rs_source'))
                events = watch.drain()
                if not (
                    relevant(events, context.settings)
                    or waiting_files(state, context.settings)
                    or clock - last_scan >= interval
                ):
                    notify(context, 'tick')
                    time.sleep(poll)
                    continue
                started = time.monotonic()
                issues = scan_rs(context, state)
                state.update(rs_issues=issues, heartbeat=now())
                atomic(context.state / 'rs_receiver.json', state)
                summary(
                    context,
                    state,
                    'RUNNING',
                    seconds=time.monotonic() - started,
                )
                if attempt:
                    ui.emit('恢復', 'RS來源已恢復，已保存資料繼續接收')
                if database_attempt:
                    recovered(context, role='rs_receiver')
                attempt = database_attempt = 0
                # Count reconciliation from completion, not a stale pre-scan time.
                last_scan = time.monotonic()
                if not watch.active:
                    watch.close()
                    watch = None
            except sqlite3.OperationalError as exc:
                if not retryable(exc):
                    raise
                database_attempt += 1
                delay = pause(
                    context, exc, database_attempt, role='rs_receiver'
                )
                summary(
                    context, state, 'RETRYING', error=exc, retry_seconds=delay
                )
                time.sleep(delay)
            except (OSError, ValueError) as exc:
                attempt += 1
                delay = min(30, 2 ** min(attempt - 1, 5))
                # Cursor commits always follow durable RS insertions. Saving
                # partial progress here cannot consume uncommitted feedback.
                atomic(context.state / 'rs_receiver.json', state)
                summary(
                    context, state, 'RETRYING', error=exc, retry_seconds=delay
                )
                ui.change(
                    'source-error',
                    str(exc),
                    '來源重試',
                    f'{exc}；{delay}秒後重試；AOI收件不受影響',
                    interval=30,
                )
                if watch is not None:
                    watch.close()
                    watch = None
                time.sleep(delay)
            notify(context, 'tick')
            time.sleep(poll)
    finally:
        if watch is not None:
            watch.close()
        queue = getattr(context, '_queue', None)
        if queue is not None:
            queue.close()


class RSReceiver:
    """AOI owner: launch/restart child and mirror only its small local summary."""

    def __init__(self, context):
        self.context = context
        self.process = None
        self.retry_at = 0
        self.failures = 0
        self.stamp = None

    def poll(self):
        from apl_autotraining.nonchiprc.deployment.runtime_console import notify

        if self.context.settings.get('rs_adapter') == 'apl_manual':
            # 07 is the only human-label ingress. Observe its indexed local queue;
            # do not start an external RS watcher or parse historical XML.
            count = (
                self.context.queue.connect()
                .execute('SELECT coalesce(max(rowid),0) FROM rs_records')
                .fetchone()[0]
            )
            previous = getattr(self, '_manual_count', None)
            if count != previous:
                state = read(
                    self.context.state / 'receiver.json',
                    {'panels': {}, 'rs_files': {}},
                )
                state.update(
                    rs_record_count=count,
                    rs_issues=[],
                    review_ingress='manual_folder_import',
                )
                atomic(self.context.state / 'receiver.json', state)
                self._manual_count = count
                ui = getattr(self.context, '_status_console', None)
                if ui:
                    ui.emit(
                        '人工回流',
                        f'已匯入 {count} 筆人工標籤；不接收外部 RS／ConfirmDefect',
                    )
            return
        clock = time.monotonic()
        if self.process is not None and self.process.poll() is not None:
            code = self.process.poll()
            self.process.close()
            self.process = None
            self.failures += 1
            delay = min(30, 2 ** min(self.failures - 1, 5))
            self.retry_at = clock + delay
            ui = getattr(self.context, '_status_console', None)
            if ui:
                ui.emit(
                    'RS背景重啟',
                    f'RS程序退出（{code}）；{delay}秒後自動重啟；AOI繼續收件',
                )
        if self.process is None and clock >= self.retry_at:
            try:
                command = [
                    sys.executable,
                    '-B',
                    '-u',
                    '-X',
                    'utf8',
                    '-m',
                    'apl_autotraining.nonchiprc.receiving.rs_receiver_service',
                    '--root',
                    str(self.context.root),
                ]
                self.process = ManagedProcess(
                    command,
                    cwd=self.context.root,
                    env=layout.child_environment(self.context.root),
                    log=None,
                )
                atomic(
                    self.context.state / 'rs_receiver_process.json',
                    dict(pid=self.process.process.pid, started_at=now()),
                )
            except OSError as exc:
                self.failures += 1
                self.retry_at = clock + min(30, 2 ** min(self.failures - 1, 5))
                ui = getattr(self.context, '_status_console', None)
                if ui:
                    ui.change(
                        'rs-start',
                        str(exc),
                        'RS背景重試',
                        str(exc) + '；AOI繼續收件',
                        interval=30,
                    )
        path = self.context.state / 'rs_receiver_summary.json'
        try:
            info = path.stat()
            stamp = (info.st_mtime_ns, info.st_size)
        except FileNotFoundError:
            return
        if stamp == self.stamp:
            return
        try:
            value = read(path)
            if not isinstance(value, dict) or not all(
                key in value for key in ('status', 'at', 'pid')
            ):
                raise ValueError('Incomplete RS background summary')
        except (OSError, ValueError) as exc:
            ui = getattr(self.context, '_status_console', None)
            if ui:
                ui.change(
                    'rs-summary',
                    str(exc),
                    'RS狀態重試',
                    str(exc) + '；保留上次狀態，AOI繼續收件',
                    interval=30,
                )
            return
        # A single writer keeps existing worker/25 parser-error gates intact.
        state = read(
            self.context.state / 'receiver.json', {'panels': {}, 'rs_files': {}}
        )
        state.update(
            rs_record_count=value.get('rs_record_count', 0),
            rs_issues=value.get('rs_issues', []),
            rs_background=dict(
                status=value['status'], at=value['at'], pid=value['pid']
            ),
        )
        atomic(self.context.state / 'receiver.json', state)
        self.stamp = stamp
        ui = getattr(self.context, '_status_console', None)
        if ui:
            ui.rs_issues = value.get('rs_issues', [])
            notify(self.context, 'tick')

    def close(self):
        if self.process is not None:
            self.process.stop()
            self.process = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    context = Context(args.root)
    # A standalone leftover or accidental duplicate cannot read the same cursor.
    with singleton(context.state / 'rs_receiver.process.lock'):
        run(context)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except LockBusy as exc:
        print('RS receiver already owned: ' + str(exc), flush=True)
        raise SystemExit(2)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
