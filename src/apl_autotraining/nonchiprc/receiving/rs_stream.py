"""Append-aware RS ingestion with durable identities and incomplete-line recovery."""

import csv

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    now,
    read,
)


def scan_rs_stream(context, state):
    from apl_autotraining.nonchiprc.receiving.receiver import stamp
    from apl_autotraining.nonchiprc.receiving.rs_adapter import (
        load as review_adapter,
    )

    parse_review_line = review_adapter(context).parse_line
    root = context.source('rs_source')
    if not root.is_dir():
        raise FileNotFoundError(f'RS source is unavailable: {root}')
    # One-time migration of an existing legacy receipt file, never discard labels.
    legacy = context.state / 'rs_records.json'
    if not state.get('rs_sqlite_migrated'):
        old = read(legacy, {})
        if '_storage' not in old:
            context.queue.insert_rs(list(old.values()))
        state['rs_sqlite_migrated'] = True
    cursors = state.setdefault('rs_cursors', {})
    per_file = state.setdefault('rs_file_issues', {})
    messages = []
    for source in sorted(root.rglob('*.txt')):
        key = str(source.resolve())
        current = stamp(source)
        previous = cursors.get(key, {})
        if previous.get('stamp') == current:
            continue
        offset = int(previous.get('offset', 0))
        line_number = int(previous.get('line', 0))
        with source.open('rb') as stream:
            reset = current[0] < offset or bool(
                previous and current[0] <= previous['stamp'][0]
            )
            if offset and not reset:
                stream.seek(max(0, offset - 64))
                reset = digest(
                    stream.read(min(64, offset)).hex()
                ) != previous.get('tail')
            if reset:
                offset = line_number = 0
            stream.seek(offset)
            data = stream.read()
        if stamp(source) != current:
            continue
        issues = [] if reset else list(per_file.get(key, []))
        original_issues = len(issues)
        records = []
        consumed = 0
        for raw in data.splitlines(keepends=True):
            if not raw.endswith((b'\n', b'\r')):
                break
            consumed += len(raw)
            line_number += 1
            try:
                try:
                    text = raw.decode('utf-8-sig')
                except UnicodeDecodeError:
                    text = raw.decode('cp950')
                if not text.strip():
                    continue
                record = parse_review_line(
                    text.strip(), key, line_number, now()
                )
                if (
                    record['product'] == context.product
                    or context.settings.get('accept_unknown_products')
                    or record['product'] in context.settings.get('products', {})
                ):
                    records.append(record)
            except (ValueError, UnicodeError, csv.Error) as exc:
                issues.append(
                    dict(source=key, line=line_number, error=str(exc))
                )
        new_offset = offset + consumed
        with source.open('rb') as stream:
            stream.seek(max(0, new_offset - 64))
            tail = digest(stream.read(min(64, new_offset)).hex())
        if stamp(source) != current:
            continue
        # SQLite commit precedes cursor persistence; a crash may re-read, never duplicate.
        inserted = context.queue.insert_rs(records)
        cursors[key] = dict(
            stamp=current, offset=new_offset, line=line_number, tail=tail
        )
        per_file[key] = issues
        if consumed or data:
            messages.append(
                (
                    source.name,
                    inserted,
                    len(records) - inserted,
                    len(issues) - original_issues,
                    len(data) > consumed,
                )
            )
    count = context.queue.rs_count()
    atomic(
        legacy,
        dict(_storage='sqlite', database=str(context.queue.path), count=count),
    )
    state['rs_record_count'] = count
    from apl_autotraining.nonchiprc.deployment.runtime_console import notify

    for values in messages:
        notify(context, 'rs_received', *values, total=count)
    return [problem for problems in per_file.values() for problem in problems]
