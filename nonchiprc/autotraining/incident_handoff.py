"""Prepare an idempotent incident handoff. Never train or publish a model here.

RS/manual CSV: image_sha256,label,label_source,reference_id.
The CSV is an explicit trusted-label input, not OCR or detector predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ng_monitor import Monitor, Policy, atomic_json, isolated_path


def prepare_handoff(monitor, event_id, registry_path, labels_path=None):
    registry_path = isolated_path(registry_path)
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    found = monitor.db.execute(
        'SELECT unit,payload FROM events WHERE event_id=?', (event_id,)
    ).fetchone()
    if not found:
        raise ValueError('unknown event_id')
    event = json.loads(found['payload'])
    identity = event['identity']
    matching = [
        unit
        for unit in registry.get('models', {}).values()
        if all(
            str((unit.get('identity') or {}).get(k, '')).casefold()
            == identity[k].casefold()
            for k in ('product', 'component')
        )
    ]
    blockers = []
    active = [
        version
        for unit in matching
        if unit.get('backend') == identity['backend']
        for version in unit.get('versions', [])
        if version.get('version_id') == unit.get('active_version')
    ]
    if (
        len(active) != 1
        or active[0].get('version_id') != identity['model_version']
    ):
        blockers.append('ACTIVE_MODEL_CHANGED_OR_MISSING')
    elif active[0].get('deployment_threshold') != identity['threshold']:
        blockers.append('ACTIVE_THRESHOLD_CHANGED_OR_MISSING')
    if any(unit.get('candidate_version') for unit in matching):
        blockers.append('CANDIDATE_ALREADY_EXISTS')
    for adaptation in registry.get('adaptations', {}).values():
        if all(
            str((adaptation.get('identity') or {}).get(k, '')).casefold()
            == identity[k].casefold()
            for k in ('product', 'component')
        ):
            if adaptation.get('pending_candidate_version') or adaptation.get(
                'status'
            ) in ('CANDIDATE_EVALUATION', 'TRAINING'):
                blockers.append('ADAPTATION_IN_PROGRESS')
    if event['status'] != 'OPEN':
        blockers.append('EVENT_NOT_OPEN')
    observations = [
        json.loads(r[0])
        for r in monitor.db.execute(
            'SELECT payload FROM observations WHERE unit=?', (found['unit'],)
        )
    ]
    # Only observations from this incident period can establish current hard-OK evidence.
    incident_windows = {
        r['window_id']
        for r in (
            json.loads(record[0])
            for record in monitor.db.execute(
                'SELECT payload FROM windows WHERE unit=?', (found['unit'],)
            )
        )
        if r.get('event_id') == event_id
    }
    hashes = {row['image_sha256'] for row in observations}
    # The rows may have accumulated across several small windows; select by evaluated-window
    # evidence plus the diagnostic samples, so sampled earlier pending rows remain eligible.
    incident_hashes = {
        s['image_sha256']
        for s in event['samples']
        if s['sampling_reason'] != 'historical_predicted_ok_reference'
    }
    for r in monitor.db.execute(
        'SELECT window_id,payload FROM observations WHERE unit=?',
        (found['unit'],),
    ):
        if r['window_id'] in incident_windows:
            incident_hashes.add(json.loads(r['payload'])['image_sha256'])
    predictions = {}
    for row in observations:
        predictions.setdefault(row['image_sha256'], set()).add(row['decision'])
    previous = monitor.db.execute(
        'SELECT payload FROM handoffs WHERE event_id=?', (event_id,)
    ).fetchone()
    evidence = (
        {
            row['image_sha256']: row
            for row in json.loads(previous[0]).get('evidence', [])
        }
        if previous
        else {}
    )
    ignored_labels = 0
    if labels_path:
        with Path(labels_path).open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                image_hash = row.get('image_sha256', '').strip()
                if image_hash not in hashes or any(
                    row.get(k) and row[k].casefold() != identity[k].casefold()
                    for k in ('product', 'component')
                ):
                    ignored_labels += 1
                    continue
                label = row.get('label', '').strip().upper()
                source = row.get('label_source', '').strip().upper()
                reference = row.get('reference_id', '').strip()
                if (
                    label not in ('OK', 'NG')
                    or source not in ('RS', 'HUMAN')
                    or not reference
                ):
                    raise ValueError(
                        'labels require OK/NG, RS/HUMAN, and a traceable reference_id'
                    )
                if (
                    image_hash in evidence
                    and evidence[image_hash]['label'] != label
                ):
                    raise ValueError(
                        'conflicting labels for identical image content'
                    )
                evidence[image_hash] = dict(
                    image_sha256=image_hash,
                    label=label,
                    label_source=source,
                    reference_id=reference,
                    incident_image=image_hash in incident_hashes,
                    predicted_decisions=sorted(predictions[image_hash]),
                )
    hard_ok = [
        row
        for row in evidence.values()
        if row['label'] == 'OK'
        and row['incident_image']
        and row['predicted_decisions'] == ['NG']
    ]
    if not hard_ok:
        blockers.append('WAITING_CONFIRMED_HARD_OK')
    request = dict(
        event_id=event_id,
        identity=identity,
        status='BLOCKED' if blockers else 'READY_FOR_RETRAIN_PREFLIGHT',
        blockers=sorted(set(blockers)),
        confirmed_hard_ok=len(hard_ok),
        confirmed_ng=sum(row['label'] == 'NG' for row in evidence.values()),
        ignored_unmatched_labels=ignored_labels,
        evidence=list(evidence.values()),
        registry_path=str(registry_path),
        review_cycle=active[0].get('review_cycle')
        if len(active) == 1
        else None,
        automatic_execution=False,
        next_step='Import verified reviews with sampling provenance, then run the existing candidate workflow preflight. Candidate training/promotion gates still apply.',
    )
    with monitor.db:
        # One durable request per event, updated as labels arrive; no repeated restart.
        monitor.db.execute(
            'INSERT OR REPLACE INTO handoffs VALUES (?,?)',
            (event_id, json.dumps(request)),
        )
    atomic_json(monitor.root / 'events' / event_id / 'handoff.json', request)
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monitor-root', type=Path, required=True)
    parser.add_argument('--event-id', required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    # Read the persisted policy, rather than silently replacing its pilot settings.
    import sqlite3

    db_path = isolated_path(args.monitor_root / 'monitor.sqlite3')
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    with sqlite3.connect(db_path) as db:
        policy = Policy(
            **json.loads(
                db.execute(
                    "SELECT value FROM metadata WHERE key='policy'"
                ).fetchone()[0]
            )
        )
    monitor = Monitor(args.monitor_root, policy)
    try:
        print(
            json.dumps(
                prepare_handoff(
                    monitor, args.event_id, args.registry, args.labels
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        monitor.close()


if __name__ == '__main__':
    main()
