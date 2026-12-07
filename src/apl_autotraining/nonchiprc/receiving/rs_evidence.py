"""Shared label contract for legacy panel defaults and explicit new RS rows."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

UUID = re.compile(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


def xml_identity(root):
    # Backwards-compatible helper for callers that explicitly provide a KS root.
    from apl_autotraining.nonchiprc.receiving.adapters.ks import (
        xml_identity as extract,
    )

    return extract(root)


def prepare_meta(meta, snapshot_xml=None):
    if meta.get('rs_identity'):
        return True
    source = Path(snapshot_xml) if snapshot_xml else Path(meta.get('xml', ''))
    if not source.is_file():
        return False
    try:
        from apl_autotraining.nonchiprc.deployment.common import sha

        if meta.get('xml_sha256') and sha(source) != meta['xml_sha256']:
            return False
        from apl_autotraining.nonchiprc.receiving.line_adapter import for_meta

        meta['rs_identity'] = for_meta(meta).review_identity(source)
        return True
    except (OSError, ValueError, ET.ParseError):
        return False


def matches(meta, record):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import for_evidence

    return for_evidence(meta, [record]).matches(meta, record)


def original_records(records):
    """Re-resolve derived views, rather than treating them as source evidence."""
    values = []
    for record in records:
        if record.get('rs_pairing', {}).get('policy') in {
            'unique-fragment-mapping-v1',
            'unique-explicit-row-mapping-v1',
        }:
            sources = record.get('source_records', [])
            if any(r.get('source_records') for r in sources):
                continue
            values.extend(sources)
        else:
            values.append(record)
    # Semantic record IDs already ignore source path and file arrival time.
    unique = {}
    for index, record in enumerate(values):
        unique.setdefault(
            record.get('record_id', 'missing:' + str(index)), record
        )
    return list(unique.values())


def _fused(meta, records):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import for_evidence

    return for_evidence(meta, records)._fused(meta, records)


def accepted(meta, records, snapshot_xml=None, *, asof=None):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import for_evidence

    return for_evidence(meta, records).accepted(
        meta, records, snapshot_xml, asof=asof
    )


def from_connection(conn, meta):
    import json

    rows = conn.execute(
        """SELECT payload FROM rs_records WHERE product=?
        AND json_extract(payload,'$.station')=? AND json_extract(payload,'$.timestamp')=?""",
        (meta['product'], meta['rs_station'], meta['timestamp']),
    ).fetchall()
    database = next(
        (
            row[2]
            for row in conn.execute('PRAGMA database_list')
            if row[1] == 'main'
        ),
        '',
    )
    snapshot = (
        Path(database).parent.parent
        / 'batches'
        / meta.get('batch_id', '')
        / 'source.xml'
        if database
        else None
    )
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='batches'"
    ).fetchone():
        count = conn.execute(
            'SELECT count(*) FROM batches WHERE product=? AND acquired=?',
            (meta['product'], meta['timestamp']),
        ).fetchone()[0]
        if count > 1:
            meta['_rs_fusion_allowed'] = False
    return accepted(meta, [json.loads(row[0]) for row in rows], snapshot)


def truth(record, physical_component, board, *, unlisted_ok=True, meta=None):
    from apl_autotraining.nonchiprc.receiving.rs_adapter import for_evidence

    return for_evidence(meta or {}, [record]).truth(
        record, physical_component, board, unlisted_ok=unlisted_ok, meta=meta
    )


def include_ok(row, settings):
    # The legacy switch controls implicit OK, not explicitly reviewed OK rows.
    return (
        row['ground_truth'] != 'OK'
        or row.get('explicit_label')
        or settings['rs_unlisted_components_are_ok']
    )
