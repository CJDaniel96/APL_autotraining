"""Persistent, label-free NG surveillance. No detector, calibration or GPU imports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import statistics
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date as calendar_date, datetime, timezone
from pathlib import Path

DEV_ROOT = Path(__file__).resolve().parent.parent


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def isolated_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(DEV_ROOT):
        raise ValueError(
            f'monitor output must stay inside development folder: {path}'
        )
    return path


def atomic_json(path, value):
    path = isolated_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Policy:
    # Pilot settings, to be validated per production process (not quality guarantees).
    min_samples: int = 30
    baseline_windows: int = 20
    baseline_min_samples: int = 100
    absolute_rate: float = 0.30
    severe_rate: float = 0.80
    rate_increase: float = 0.15
    rate_multiplier: float = 3.0
    persistence: int = 2
    recovery_windows: int = 2
    samples_per_event: int = 20
    samples_per_day: int = 40

    def __post_init__(self):
        for key in (
            'min_samples',
            'baseline_windows',
            'baseline_min_samples',
            'persistence',
            'recovery_windows',
            'samples_per_event',
            'samples_per_day',
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('absolute_rate', 'severe_rate', 'rate_increase'):
            if (
                type(getattr(self, key)) not in (float, int)
                or not 0 < getattr(self, key) <= 1
            ):
                raise ValueError(f'{key} must be in (0, 1]')
        if (
            type(self.rate_multiplier) not in (float, int)
            or not math.isfinite(self.rate_multiplier)
            or self.severe_rate < self.absolute_rate
            or self.rate_multiplier < 1
        ):
            raise ValueError(
                'severe_rate must >= absolute_rate; rate_multiplier must >= 1'
            )


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('window time requires a timezone')
    return parsed.astimezone(timezone.utc).isoformat()


def load_rows(paths, *, station, production_date, ingestion_manifest=None):
    """Read decisions even when images have been archived. Never invent OK labels."""
    if not str(station).strip():
        raise ValueError('station is required')
    sources = {}
    if ingestion_manifest and Path(ingestion_manifest).is_file():
        manifest = Path(ingestion_manifest).resolve()
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                sources[
                    str(
                        (manifest.parent / row['destination']).resolve()
                    ).casefold()
                ] = row['source']
    rows, warnings = [], []
    for value in sorted(set(map(str, paths))):
        path = Path(value).resolve()
        summary_path = path.with_name('summary.json')
        summary = (
            json.loads(summary_path.read_text(encoding='utf-8-sig'))
            if summary_path.exists()
            else {}
        )
        if summary.get('model_role', 'active') != 'active':
            continue
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for line, raw in enumerate(csv.DictReader(stream), 2):
                try:
                    if raw.get('model_role', 'active') != 'active':
                        continue
                    identity = {
                        key: str(raw.get(key) or summary.get(key) or '').strip()
                        for key in (
                            'product',
                            'component',
                            'backend',
                            'model_version',
                        )
                    }
                    if not all(identity.values()):
                        raise ValueError(
                            'missing product/component/backend/model_version'
                        )
                    decision = raw.get('decision', '').strip().upper()
                    if decision not in ('OK', 'NG'):
                        raise ValueError(
                            'unknown decision (not counted as OK or NG)'
                        )
                    score = float(raw['decision_score'])
                    threshold = float(
                        raw.get('decision_threshold')
                        or summary.get('threshold')
                    )
                    if not math.isfinite(score) or not math.isfinite(threshold):
                        raise ValueError('non-finite score/threshold')
                    if not raw.get('path', '').strip():
                        raise ValueError('missing image path')
                    source = Path(raw['path'])
                    source = (
                        source.resolve()
                        if source.is_absolute()
                        else (path.parent / source).resolve()
                    )
                    original = (
                        raw.get('source_image_path')
                        or sources.get(str(source).casefold())
                        or str(source)
                    )
                    image_hash = raw.get('image_sha256', '').strip()
                    if not image_hash:
                        image_hash = hashlib.sha256(
                            source.read_bytes()
                        ).hexdigest()
                    date = str(
                        raw.get('production_date')
                        or summary.get('production_date')
                        or production_date
                    )
                    if not date:
                        raise ValueError('missing production date')
                    date = calendar_date.fromisoformat(date).isoformat()
                    # component already includes __channel in the existing routing contract.
                    channel = (
                        raw.get('capture_channel')
                        or identity['component'].partition('__')[2]
                        or 'mixed'
                    )
                    identity.update(
                        station=str(raw.get('station') or station),
                        channel=channel,
                        threshold=threshold,
                        score_field=str(
                            raw.get('decision_score_field')
                            or summary.get('decision_score_field')
                            or 'decision_score'
                        ),
                        map_version=str(
                            raw.get('map_version')
                            or summary.get('score_map_version')
                            or 'unspecified'
                        ),
                    )
                    key = digest(identity)
                    # Preserve identical pixels on DIFFERENT panels; dedup re-runs of the same acquisition.
                    acquisition = (
                        raw.get('acquisition_id')
                        or str(Path(original).resolve()).casefold()
                    )
                    observation = digest([key, date, acquisition, image_hash])
                    rows.append(
                        dict(
                            identity=identity,
                            unit=key,
                            observation=observation,
                            decision=decision,
                            score=score,
                            image_sha256=image_hash,
                            source_image_path=str(source),
                            original_source=str(original),
                            source_predictions_csv=str(path),
                            production_date=date,
                        )
                    )
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    warnings.append(f'{path}:{line}: {exc}')
    return rows, warnings


def representatives(rows, limit):
    """Deterministic random NG plus score spread and contemporaneous predicted OK."""
    ng = sorted(
        (r for r in rows if r['decision'] == 'NG'), key=lambda r: r['score']
    )
    ok = sorted(
        (r for r in rows if r['decision'] == 'OK'),
        key=lambda r: digest(r['observation']),
    )
    picks = []
    if ng:
        for index, reason in (
            (0, 'ng_low_score'),
            (len(ng) // 2, 'ng_mid_score'),
            (-1, 'ng_high_score'),
        ):
            picks.append((ng[index], reason))
    picks.extend((r, 'current_predicted_ok') for r in ok[:3])
    picks.extend(
        (r, 'ng_random')
        for r in sorted(ng, key=lambda r: digest(r['observation']))
    )
    picks.extend((r, 'current_predicted_ok') for r in ok[3:])
    selected, seen = [], set()
    for row, reason in picks:
        if row['observation'] not in seen:
            selected.append(
                {**row, 'sampling_reason': reason, 'label': 'UNKNOWN'}
            )
            seen.add(row['observation'])
        if len(selected) >= limit:
            break
    return selected if limit > 0 else []


class Monitor:

    def __init__(self, root, policy=None):
        self.root = isolated_path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.policy = policy or Policy()
        self.db = sqlite3.connect(self.root / 'monitor.sqlite3', timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS units (unit TEXT PRIMARY KEY, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS observations (
                observation TEXT PRIMARY KEY, unit TEXT NOT NULL, window_id TEXT NOT NULL,
                payload TEXT NOT NULL, evaluated INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS pending_unit ON observations(unit,evaluated);
            CREATE TABLE IF NOT EXISTS windows (
                unit TEXT NOT NULL, window_id TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(unit,window_id));
            CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, unit TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS handoffs (event_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS daily (
                unit TEXT NOT NULL, production_date TEXT NOT NULL, identity TEXT NOT NULL,
                count INTEGER NOT NULL, predicted_ng INTEGER NOT NULL,
                PRIMARY KEY(unit,production_date));
        """)
        signature = json.dumps(asdict(self.policy), sort_keys=True)
        old = self.db.execute(
            "SELECT value FROM metadata WHERE key='policy'"
        ).fetchone()
        if old and old[0] != signature:
            self.db.close()
            raise ValueError(
                'policy changed: use a new monitor root for a controlled replay'
            )
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO metadata VALUES ('policy', ?)",
                (signature,),
            )
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='daily_initialized'"
            ).fetchone():
                # One-time upgrade for an earlier development database, without recounting on restart.
                totals = {}
                for record in self.db.execute(
                    'SELECT payload FROM observations'
                ):
                    row = json.loads(record[0])
                    key = (row['unit'], row['production_date'])
                    entry = totals.setdefault(
                        key, [json.dumps(row['identity']), 0, 0]
                    )
                    entry[1] += 1
                    entry[2] += row['decision'] == 'NG'
                for (unit, day), entry in totals.items():
                    self.db.execute(
                        'INSERT OR REPLACE INTO daily VALUES (?,?,?,?,?)',
                        (unit, day, *entry),
                    )
                self.db.execute(
                    "INSERT INTO metadata VALUES ('daily_initialized','1')"
                )

    def close(self):
        self.db.close()

    def ingest(self, rows, *, window_id, window_time):
        if not window_id.strip():
            raise ValueError('window_id must not be empty')
        when = timestamp(window_time)
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['unit']].append(row)
        results = []
        # Serialize concurrent ingesters; observations, counters and incident update commit together.
        self.db.execute('BEGIN IMMEDIATE')
        try:
            for unit, values in sorted(grouped.items()):
                old = self.db.execute(
                    'SELECT state FROM units WHERE unit=?', (unit,)
                ).fetchone()
                state = (
                    json.loads(old[0])
                    if old
                    else dict(
                        baseline=[],
                        streak=0,
                        recovery=0,
                        event=None,
                        references=[],
                    )
                )
                prior_window = self.db.execute(
                    'SELECT payload FROM windows WHERE unit=? AND window_id=?',
                    (unit, window_id),
                ).fetchone()
                signature = digest(
                    sorted(set(r['observation'] for r in values))
                )
                if prior_window:
                    previous = json.loads(prior_window[0])
                    if previous['input_signature'] != signature:
                        raise ValueError(
                            'a completed window changed; submit a new window_id (old images are deduplicated)'
                        )
                    results.append(
                        dict(
                            unit=unit, status='DUPLICATE_WINDOW', new_samples=0
                        )
                    )
                    continue
                if state.get('last_time', '') > when:
                    raise ValueError(
                        'out-of-order input: replay chronologically into a separate monitor root'
                    )
                fresh = 0
                for row in values:
                    added = self.db.execute(
                        'INSERT OR IGNORE INTO observations VALUES (?,?,?,?,0)',
                        (row['observation'], unit, window_id, json.dumps(row)),
                    ).rowcount
                    fresh += added
                    if added:
                        self.db.execute(
                            """INSERT INTO daily VALUES (?,?,?,1,?)
                            ON CONFLICT(unit,production_date) DO UPDATE SET
                            count=count+1, predicted_ng=predicted_ng+excluded.predicted_ng""",
                            (
                                unit,
                                row['production_date'],
                                json.dumps(row['identity']),
                                int(row['decision'] == 'NG'),
                            ),
                        )
                pending = [
                    json.loads(r[0])
                    for r in self.db.execute(
                        'SELECT payload FROM observations WHERE unit=? AND evaluated=0 ORDER BY observation',
                        (unit,),
                    )
                ]
                result = dict(
                    unit=unit,
                    identity=values[0]['identity'],
                    window_id=window_id,
                    window_time=when,
                    new_samples=fresh,
                    pending_samples=len(pending),
                    input_signature=signature,
                    status='COLLECTING',
                    event_id=state['event'],
                )
                if fresh and len(pending) >= self.policy.min_samples:
                    result.update(
                        self._evaluate(unit, state, pending, when, window_id)
                    )
                    self.db.execute(
                        'UPDATE observations SET evaluated=1 WHERE unit=? AND evaluated=0',
                        (unit,),
                    )
                elif not fresh:
                    result['status'] = 'DUPLICATE_OBSERVATIONS'
                state['last_time'] = when
                self.db.execute(
                    'INSERT OR REPLACE INTO units VALUES (?,?)',
                    (unit, json.dumps(state)),
                )
                self.db.execute(
                    'INSERT INTO windows VALUES (?,?,?)',
                    (unit, window_id, json.dumps(result)),
                )
                results.append(result)
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        # Retryable exports: SQLite is authoritative if interrupted while writing files.
        self.export_events()
        return results

    def _evaluate(self, unit, state, rows, when, window_id):
        policy = self.policy
        n = len(rows)
        ng = sum(r['decision'] == 'NG' for r in rows)
        rate = ng / n
        base_n = sum(r[0] for r in state['baseline'])
        base_rate = (
            sum(r[1] for r in state['baseline']) / base_n if base_n else None
        )
        relative = base_n >= policy.baseline_min_samples and rate >= max(
            base_rate + policy.rate_increase, base_rate * policy.rate_multiplier
        )
        severe = rate >= policy.severe_rate
        suspicious = rate >= policy.absolute_rate or relative
        state['streak'] = state['streak'] + 1 if suspicious else 0
        trigger = severe or state['streak'] >= policy.persistence
        evidence = dict(
            window_id=window_id,
            window_time=when,
            count=n,
            predicted_ng=ng,
            predicted_ng_rate=rate,
            baseline_count=base_n,
            baseline_rate=base_rate,
            score_median=statistics.median(r['score'] for r in rows),
            score_p90=sorted(r['score'] for r in rows)[math.ceil(0.9 * n) - 1],
            reason='SEVERE_RATE'
            if severe
            else 'RATE_RISE'
            if relative
            else 'HIGH_RATE'
            if suspicious
            else 'NORMAL',
        )
        event = None
        if state['event']:
            event = json.loads(
                self.db.execute(
                    'SELECT payload FROM events WHERE event_id=?',
                    (state['event'],),
                ).fetchone()[0]
            )
        if trigger and event is None:
            event_id = digest([unit, window_id])[:24]
            event = dict(
                event_id=event_id,
                identity=rows[0]['identity'],
                status='OPEN',
                created_at=when,
                last_seen=when,
                first_evidence=evidence,
                evaluated_windows=0,
                samples=[],
                classification='UNRESOLVED',
                label_status='NO_GROUND_TRUTH',
                action='DIAGNOSE',
                policy=asdict(policy),
            )
            state['event'] = event_id
        if event:
            event['last_seen'] = when
            event['latest_evidence'] = evidence
            event['evaluated_windows'] += 1
            state['recovery'] = 0 if suspicious else state['recovery'] + 1
            if suspicious:
                remaining = policy.samples_per_event - len(event['samples'])
                # Daily cap is shared across threshold/model versions for the physical monitoring unit.
                identity = rows[0]['identity']
                quota_key = {
                    k: identity[k]
                    for k in ('product', 'component', 'station', 'channel')
                }
                day = rows[0]['production_date']
                used = 0
                for record in self.db.execute('SELECT payload FROM events'):
                    other = json.loads(record[0])
                    if {
                        k: other['identity'][k] for k in quota_key
                    } == quota_key:
                        used += sum(
                            s.get('sampled_day') == day
                            for s in other['samples']
                        )
                remaining = min(
                    remaining, max(0, policy.samples_per_day - used)
                )
                known = {s['observation'] for s in event['samples']}
                candidates = [r for r in rows if r['observation'] not in known]
                references = [
                    dict(
                        r,
                        sampling_reason='historical_predicted_ok_reference',
                        label='UNKNOWN',
                    )
                    for r in state['references']
                    if r['observation'] not in known
                ][:2]
                picks = references[:remaining]
                picks += representatives(candidates, remaining - len(picks))
                for sample in picks:
                    sample['sampled_day'] = day
                event['samples'].extend(picks)
            if state['recovery'] >= policy.recovery_windows:
                event.update(status='RECOVERED', recovered_at=when)
                state['event'] = None
                state['recovery'] = 0
            self.db.execute(
                'INSERT OR REPLACE INTO events VALUES (?,?,?)',
                (event['event_id'], unit, json.dumps(event)),
            )
        # Freeze baseline through incidents; recovery does not establish normal ground truth.
        elif not suspicious:
            state['baseline'] = (state['baseline'] + [[n, ng]])[
                -policy.baseline_windows :
            ]
            state['references'] = [
                r for r in representatives(rows, 4) if r['decision'] == 'OK'
            ][:2]
        return dict(
            **evidence,
            event_id=event['event_id'] if event else None,
            status=event['status']
            if event
            else 'WATCH'
            if suspicious
            else 'NORMAL',
        )

    def export_events(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self._export_events()
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _export_events(self):
        index = []
        for record in self.db.execute(
            'SELECT payload FROM events ORDER BY event_id'
        ):
            event = json.loads(record[0])
            folder = isolated_path(self.root / 'events' / event['event_id'])
            for sample in event['samples']:
                source = Path(sample['source_image_path'])
                target = isolated_path(
                    folder
                    / 'unlabeled'
                    / (sample['observation'] + source.suffix.lower())
                )
                sample['copy_status'] = 'MISSING_SOURCE'
                sample['queue_path'] = str(target)
                try:
                    if (
                        target.is_file()
                        and hashlib.sha256(target.read_bytes()).hexdigest()
                        == sample['image_sha256']
                    ):
                        sample['copy_status'] = 'COPIED'
                    elif source.is_file():
                        data = source.read_bytes()
                        if (
                            hashlib.sha256(data).hexdigest()
                            != sample['image_sha256']
                        ):
                            sample['copy_status'] = 'SOURCE_HASH_MISMATCH'
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            temporary = target.with_name(
                                target.name + '.' + uuid.uuid4().hex + '.tmp'
                            )
                            try:
                                temporary.write_bytes(data)
                                os.replace(temporary, target)
                            finally:
                                temporary.unlink(missing_ok=True)
                            sample['copy_status'] = 'COPIED'
                except OSError as exc:
                    sample['copy_status'] = f'COPY_ERROR: {exc}'
            atomic_json(folder / 'event.json', event)
            index.append(
                {
                    k: event[k]
                    for k in (
                        'event_id',
                        'identity',
                        'status',
                        'created_at',
                        'latest_evidence',
                    )
                }
            )
        atomic_json(self.root / 'events.json', index)
        daily = []
        for record in self.db.execute(
            'SELECT * FROM daily ORDER BY production_date,unit'
        ):
            item = dict(record)
            item['identity'] = json.loads(item['identity'])
            item['predicted_ng_rate'] = item['predicted_ng'] / item['count']
            daily.append(item)
        atomic_json(self.root / 'daily_summary.json', daily)
        # A single non-severe window remains actionable for review even if this
        # component never appears again. It does not become a second observation.
        requests = []
        for record in self.db.execute('SELECT unit,state FROM units'):
            state = json.loads(record['state'])
            if state.get('event') or not state.get('streak'):
                continue
            for window in self.db.execute(
                'SELECT payload FROM windows WHERE unit=? ORDER BY rowid DESC',
                (record['unit'],),
            ):
                evidence = json.loads(window[0])
                if evidence.get('status') != 'WATCH':
                    continue
                candidates = [
                    json.loads(row[0])
                    for row in self.db.execute(
                        'SELECT payload FROM observations WHERE unit=? AND window_id=?',
                        (record['unit'], evidence['window_id']),
                    )
                ]
                requests.append(
                    dict(
                        request_id=digest(
                            [record['unit'], evidence['window_id']]
                        )[:24],
                        status='WATCH_REVIEW_REQUEST',
                        evidence=evidence,
                        samples=representatives(
                            candidates, min(5, self.policy.samples_per_event)
                        ),
                        label='UNKNOWN',
                        automatic_retraining=False,
                        next_step='Obtain RS/HUMAN confirmation; do not count a repeated check as new evidence.',
                    )
                )
                break
        atomic_json(self.root / 'diagnostic_requests.json', requests)


def monitor_completed(
    production,
    completed,
    *,
    window_id,
    window_time,
    production_date,
    ingestion_root=None,
):
    settings = production.raw.get('ng_monitor') or {}
    if not settings.get('enabled', False):
        return {'status': 'DISABLED'}
    station = str(settings.get('station') or '').strip()
    if not station:
        raise ValueError('ng_monitor.station must identify this line/station')
    root = Path(settings.get('output_root') or 'runtime/ng_monitor')
    if not root.is_absolute():
        root = production.config_path.parent / root
    paths = [
        Path(item['output']) / 'predictions.csv'
        for item in completed
        if item['model_role'] == 'active'
    ]
    rows, warnings = load_rows(
        paths,
        station=station,
        production_date=production_date,
        ingestion_manifest=Path(ingestion_root) / 'ingestion_manifest.csv'
        if ingestion_root
        else None,
    )
    monitor = Monitor(root, Policy(**settings.get('policy', {})))
    try:
        results = monitor.ingest(
            rows, window_id=window_id, window_time=window_time
        )
        handoffs = []
        registry = getattr(production, 'registry_path', None)
        if registry:
            from incident_handoff import prepare_handoff

            labels = settings.get('confirmed_labels_csv')
            if labels:
                labels = Path(labels)
                if not labels.is_absolute():
                    labels = production.config_path.parent / labels
            event_ids = {
                r['event_id']
                for r in results
                if r.get('status') == 'OPEN' and r.get('event_id')
            }
            for event_id in sorted(event_ids):
                request = prepare_handoff(monitor, event_id, registry, labels)
                handoffs.append(
                    {
                        k: request[k]
                        for k in (
                            'event_id',
                            'status',
                            'blockers',
                            'confirmed_hard_ok',
                        )
                    }
                )
        report = dict(
            status='DEGRADED' if warnings else 'OK',
            windows=results,
            warnings=warnings,
            source_csv_count=len(paths),
            valid_rows=len(rows),
            handoffs=handoffs,
        )
        atomic_json(
            monitor.root / 'runs' / (digest(window_id) + '.json'), report
        )
        return report
    finally:
        monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--station', required=True)
    parser.add_argument('--production-date', required=True)
    parser.add_argument('--window-id', required=True)
    parser.add_argument(
        '--window-time',
        required=True,
        help='ISO time with timezone; replay in chronological order',
    )
    parser.add_argument('--ingestion-manifest', type=Path)
    parser.add_argument(
        '--policy', type=Path, help='optional JSON containing Policy fields'
    )
    args = parser.parse_args()
    policy = (
        Policy(**json.loads(args.policy.read_text(encoding='utf-8')))
        if args.policy
        else Policy()
    )
    rows, warnings = load_rows(
        args.predictions,
        station=args.station,
        production_date=args.production_date,
        ingestion_manifest=args.ingestion_manifest,
    )
    monitor = Monitor(args.output, policy)
    try:
        report = dict(
            windows=monitor.ingest(
                rows, window_id=args.window_id, window_time=args.window_time
            ),
            warnings=warnings,
        )
        atomic_json(
            monitor.root / 'runs' / (digest(args.window_id) + '.json'), report
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        monitor.close()


if __name__ == '__main__':
    main()
