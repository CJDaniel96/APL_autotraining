"""Change-driven receive loop with stable-file retries and reconciliation."""

import sqlite3
import time

from apl_autotraining.nonchiprc.receiving.directory_watch import DirectoryWatch
from apl_autotraining.nonchiprc.receiving.incremental_inbox import (
    IncrementalInbox,
)
from apl_autotraining.nonchiprc.receiving.line_adapter import document_source
from apl_autotraining.nonchiprc.receiving.receiver import scan_once


def record_timing(context, row):
    """Bounded best-effort diagnostics must never reject a delivery."""
    import json

    from apl_autotraining.nonchiprc.deployment.common import atomic, now

    try:
        folder = context.runtime / 'logs'
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(at=now(), **row)
        path = folder / 'receiver_timing.jsonl'
        if path.exists() and path.stat().st_size > 5 * 1024 * 1024:
            path.replace(folder / 'receiver_timing.previous.jsonl')
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        atomic(folder / 'receiver_timing_latest.json', row)
    except (OSError, ValueError):
        pass


def run_receiver(context, *, once=False):
    if once:
        return scan_once(context)
    aoi = DirectoryWatch(document_source(context))
    from apl_autotraining.nonchiprc.receiving.rs_receiver_service import (
        RSReceiver,
    )

    rs = RSReceiver(context)
    from apl_autotraining.nonchiprc.deployment.runtime_console import notify

    notify(context, 'receiver_start')
    inbox = IncrementalInbox(context)
    database_attempt = 0
    try:
        while True:
            cycle_start = time.monotonic()
            rs.poll()
            events = aoi.drain()
            if not aoi.active:
                notify(context, 'receiver_polling')
            selection_start = time.monotonic()
            try:
                candidates = inbox.step(events, native_active=aoi.active)
            except sqlite3.OperationalError as exc:
                from apl_autotraining.storage.database_retry import (
                    pause,
                    retryable,
                )

                if not retryable(exc):
                    raise
                inbox.reconcile()
                database_attempt += 1
                time.sleep(
                    pause(context, exc, database_attempt, role='receiver')
                )
                continue
            selection_seconds = time.monotonic() - selection_start
            if candidates:
                try:
                    scan_start = time.monotonic()
                    outcome = scan_once(
                        context,
                        candidates=candidates,
                        fast_receipts=True,
                        include_rs=False,
                    )
                    inbox.finish(candidates)
                    scan_seconds = time.monotonic() - scan_start
                    elapsed = time.monotonic() - cycle_start
                    if elapsed >= 2 or outcome.get('created'):
                        row = dict(
                            full_scan=False,
                            incremental=True,
                            event_paths=len(events),
                            xml_candidates=len(candidates),
                            selection_seconds=selection_seconds,
                            scan_seconds=scan_seconds,
                            cycle_seconds=elapsed,
                            stable_seconds=float(
                                context.settings['stable_seconds']
                            ),
                            **outcome,
                        )
                        record_timing(context, row)
                        notify(context, 'receiver_timing', row)
                except sqlite3.OperationalError as exc:
                    from apl_autotraining.storage.database_retry import (
                        pause,
                        retryable,
                    )

                    if not retryable(exc):
                        raise
                    database_attempt += 1
                    inbox.reconcile()  # Persist a bounded recovery scan, not a full rglob.
                    time.sleep(
                        pause(context, exc, database_attempt, role='receiver')
                    )
                    continue
                if database_attempt:
                    from apl_autotraining.storage.database_retry import (
                        recovered,
                    )

                    recovered(context, role='receiver')
                    database_attempt = 0
            notify(context, 'tick')
            time.sleep(
                float(context.settings.get('receiver_poll_seconds', 0.5))
            )
    finally:
        inbox.close()
        aoi.close()
        rs.close()
