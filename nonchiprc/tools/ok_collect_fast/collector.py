"""Incremental initial-OK collection. Output and truth rules are the V12 rules.

Uses the original collector lock/receipts and input cache; new SQLite tables are
an accelerator, never the authority to change an already published OK group.
No inference/training engine or service startup checker is modified/imported.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
import time

_spec = importlib.util.spec_from_file_location(
    '_ok_collect_shared',
    (Path(__file__).resolve().parents[1] / 'ok_collector' / 'collect_ok.py'),
)
shared_collector = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shared_collector)
VERSION = (
    shared_collector.VERSION
)  # Keep existing collector profile/receipt ownership compatible.
SCHEMA = 1


def packed(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )


class Progress:

    def __init__(self):
        self.last = time.perf_counter()

    def show(self, message, *, force=False):
        clock = time.perf_counter()
        if force or clock - self.last >= 3:
            print(message, flush=True)
            self.last = clock


class Index:

    def __init__(self, settings, counters, progress):
        self.settings, self.counters, self.progress = (
            settings,
            counters,
            progress,
        )
        self.cache = shared_collector.InputCache(settings['state'], settings)
        self.db = self.cache.db
        self.db.execute('PRAGMA busy_timeout=10000')
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS fast_control(key TEXT PRIMARY KEY,value TEXT);
          CREATE TABLE IF NOT EXISTS fast_events(path TEXT PRIMARY KEY);
          CREATE TRIGGER IF NOT EXISTS fast_input_insert AFTER INSERT ON inputs
            BEGIN INSERT OR IGNORE INTO fast_events VALUES(NEW.path); END;
          CREATE TRIGGER IF NOT EXISTS fast_input_update AFTER UPDATE ON inputs
            BEGIN INSERT OR IGNORE INTO fast_events VALUES(NEW.path); END;
          CREATE TRIGGER IF NOT EXISTS fast_input_delete AFTER DELETE ON inputs
            BEGIN INSERT OR IGNORE INTO fast_events VALUES(OLD.path); END;
          CREATE TABLE IF NOT EXISTS fast_meta(
            path TEXT PRIMARY KEY,kind TEXT,product TEXT,captured TEXT,sha TEXT);
          CREATE INDEX IF NOT EXISTS fast_meta_acq ON fast_meta(product,captured,kind);
          CREATE TABLE IF NOT EXISTS fast_dirty_acq(product TEXT,captured TEXT,PRIMARY KEY(product,captured));
          CREATE TABLE IF NOT EXISTS fast_dirty_groups(product TEXT,group_key TEXT,PRIMARY KEY(product,group_key));
          CREATE TABLE IF NOT EXISTS fast_candidates(
            id TEXT PRIMARY KEY,product TEXT,captured TEXT,group_key TEXT,label TEXT,
            carrier TEXT,board INTEGER,source TEXT,payload TEXT);
          CREATE INDEX IF NOT EXISTS fast_candidate_acq ON fast_candidates(product,captured);
          CREATE INDEX IF NOT EXISTS fast_candidate_group ON fast_candidates(product,group_key,label);
          CREATE TABLE IF NOT EXISTS fast_acq_stats(product TEXT,captured TEXT,payload TEXT,PRIMARY KEY(product,captured));
          CREATE TABLE IF NOT EXISTS fast_totals(key TEXT PRIMARY KEY,value INTEGER);
          CREATE TABLE IF NOT EXISTS fast_issues(product TEXT,captured TEXT,kind TEXT,payload TEXT);
          CREATE INDEX IF NOT EXISTS fast_issue_acq ON fast_issues(product,captured);
          CREATE TABLE IF NOT EXISTS fast_group_issues(product TEXT,group_key TEXT,kind TEXT,payload TEXT);
          CREATE INDEX IF NOT EXISTS fast_group_issue_group ON fast_group_issues(product,group_key);
          CREATE TABLE IF NOT EXISTS fast_groups(
            product TEXT,group_key TEXT,status TEXT,receipt TEXT,summary TEXT,retry INTEGER,audit_needed INTEGER,
            PRIMARY KEY(product,group_key));
          CREATE INDEX IF NOT EXISTS fast_group_status ON fast_groups(status);
          CREATE TABLE IF NOT EXISTS fast_image_hashes(id TEXT PRIMARY KEY,sha TEXT,bytes INTEGER,decoded INTEGER);
        """)
        signature = packed(
            dict(
                schema=SCHEMA,
                parser=settings.get(
                    'parser_signature', shared_collector.PARSER_VERSION
                ),
                aoi=list(map(str, settings['aoi_roots'])),
                rs=str(settings['rs_root']),
                start=settings['start'],
                end=settings['end'],
                products=settings['products'],
                station_map=settings['station_map'],
                views=settings['views'],
                grouping=settings['grouping'],
            )
        )
        old = self.db.execute(
            "SELECT value FROM fast_control WHERE key='scope'"
        ).fetchone()
        self.initializing = old is None or old[0] != signature
        if self.initializing:
            progress.show(
                '[索引] 首次使用或範圍變更：建立一次歷史配對索引；已輸出 OK 影像保留',
                force=True,
            )
            for table in (
                'fast_meta',
                'fast_dirty_acq',
                'fast_dirty_groups',
                'fast_candidates',
                'fast_acq_stats',
                'fast_totals',
                'fast_issues',
                'fast_group_issues',
                'fast_groups',
                'fast_image_hashes',
                'fast_events',
            ):
                self.db.execute('DELETE FROM ' + table)
            inputs = self.db.execute(
                'SELECT path FROM inputs ORDER BY path'
            ).fetchall()
            self.db.executemany(
                'INSERT OR IGNORE INTO fast_events VALUES(?)', inputs
            )
            for number, path in enumerate(
                sorted((settings['state'] / 'groups').glob('*.json')), 1
            ):
                receipt = shared_collector.load_json(path)
                if (
                    settings['products']
                    and receipt['product'] not in settings['products']
                ):
                    continue
                summary = dict(
                    product=receipt['product'],
                    group=receipt['group'],
                    status='READY_UNCHANGED',
                    images=len(receipt['samples']),
                    directory=receipt['directory'],
                )
                self.db.execute(
                    'INSERT OR REPLACE INTO fast_groups VALUES(?,?,?,?,?,?,?)',
                    (
                        receipt['product'],
                        receipt['group'],
                        'READY',
                        packed(receipt),
                        packed(summary),
                        0,
                        1,
                    ),
                )
                self.dirty_group(receipt['product'], receipt['group'])
                progress.show(f'[索引] 已載入 {number} 份既有群組紀錄')
            self.consume_events()
            self.db.execute(
                "INSERT OR REPLACE INTO fast_control VALUES('scope',?)",
                (signature,),
            )
            self.db.commit()

        # One-time upgrade: revisit only still-unmatched acquisitions that have
        # multiple RS fragments. Published OK samples and unrelated old files
        # stay untouched; later arrivals use the existing dirty-event triggers.
        if not self.db.execute(
            "SELECT 1 FROM fast_control WHERE key='rs_fusion_v1'"
        ).fetchone():
            pending = self.db.execute(
                """SELECT a.product,a.captured FROM fast_acq_stats a
                WHERE coalesce(json_extract(a.payload,'$.matched_xml'),0)<json_extract(a.payload,'$.xmls')
                AND (SELECT count(*) FROM fast_meta m WHERE m.product=a.product
                     AND m.captured=a.captured AND m.kind='rs')>=2"""
            ).fetchall()
            for product, captured in pending:
                self.dirty_acquisition(product, captured)
            self.db.execute(
                "INSERT INTO fast_control VALUES('rs_fusion_v1','1')"
            )
            self.db.commit()
            if pending:
                progress.show(
                    f'[配對升級] 檢查 {len(pending)} 個既有未配對、含多份RS的板次；已收滿影像保留',
                    force=True,
                )

        # An existing "matched" result can still contain only the first block.
        # Reuse cached XML/RS facts; do not parse all historical sources again.
        if not self.db.execute(
            "SELECT 1 FROM fast_control WHERE key='rs_partial_direct_v2'"
        ).fetchone():
            pending = self.db.execute(
                """SELECT a.product,a.captured FROM fast_acq_stats a
                WHERE coalesce(json_extract(a.payload,'$.fusion_unique'),0)=0
                AND (SELECT count(*) FROM fast_meta m WHERE m.product=a.product
                     AND m.captured=a.captured AND m.kind='rs')>=2"""
            ).fetchall()
            for product, captured in pending:
                self.dirty_acquisition(product, captured)
            self.db.execute(
                "INSERT INTO fast_control VALUES('rs_partial_direct_v2','1')"
            )
            self.db.commit()
            if pending:
                progress.show(
                    f'[配對升級] 重新核對 {len(pending)} 個既有多份RS板次的完整性；不重掃歷史來源，已收滿影像保留',
                    force=True,
                )

        if not self.db.execute(
            "SELECT 1 FROM fast_control WHERE key='rs_explicit_rows_v3'"
        ).fetchone():
            # Only cached unresolved acquisitions need the partial-row policy.
            # No parser-scope reset or walk of years of unchanged source files.
            pending = self.db.execute(
                """SELECT a.product,a.captured FROM fast_acq_stats a
                WHERE (coalesce(json_extract(a.payload,'$.unmatched_xml'),0)>0 OR
                       coalesce(json_extract(a.payload,'$.fusion_no_unique_compatible_mapping'),0)>0)
                AND EXISTS(SELECT 1 FROM fast_meta m WHERE m.product=a.product
                           AND m.captured=a.captured AND m.kind='rs')"""
            ).fetchall()
            for product, captured in pending:
                self.dirty_acquisition(product, captured)
            self.db.execute(
                "INSERT INTO fast_control VALUES('rs_explicit_rows_v3','1')"
            )
            self.db.commit()
            if pending:
                progress.show(
                    f'[配對升級] 核對 {len(pending)} 個既有未完整配對板次的明確復判列；使用快取，已收滿影像保留',
                    force=True,
                )

    def dirty_group(self, product, group):
        self.db.execute(
            'INSERT OR IGNORE INTO fast_dirty_groups VALUES(?,?)',
            (product, group),
        )

    def dirty_acquisition(self, product, captured):
        self.db.execute(
            'INSERT OR IGNORE INTO fast_dirty_acq VALUES(?,?)',
            (product, captured),
        )

    def included(self, path, kind, row):
        roots = (
            self.settings['aoi_roots']
            if kind == 'xml'
            else [self.settings['rs_root']]
        )
        return any(
            Path(path).is_relative_to(root) for root in roots
        ) and shared_collector.selected_record(row, self.settings)

    def consume_events(self):
        for number, (path,) in enumerate(
            self.db.execute(
                'SELECT path FROM fast_events ORDER BY path'
            ).fetchall(),
            1,
        ):
            old = self.db.execute(
                'SELECT kind,product,captured,sha FROM fast_meta WHERE path=?',
                (path,),
            ).fetchone()
            item = self.db.execute(
                'SELECT kind,payload FROM inputs WHERE path=?', (path,)
            ).fetchone()
            row = json.loads(item[1]) if item else None
            if row and self.included(path, item[0], row):
                new = (item[0], row['product'], row['time'], row['sha256'])
                if old != new:
                    if old:
                        self.dirty_acquisition(old[1], old[2])
                    self.dirty_acquisition(row['product'], row['time'])
                    self.db.execute(
                        'INSERT OR REPLACE INTO fast_meta VALUES(?,?,?,?,?)',
                        (path, *new),
                    )
            elif old:
                self.dirty_acquisition(old[1], old[2])
                self.db.execute('DELETE FROM fast_meta WHERE path=?', (path,))
            self.db.execute('DELETE FROM fast_events WHERE path=?', (path,))
            self.progress.show(f'[索引] 已處理 {number} 筆新增／變動中繼資料')

    def discover(self, audit, issues):
        started = time.perf_counter()
        for kind, roots, suffix in (
            (
                'xml',
                self.settings['aoi_roots'],
                shared_collector.boundaries(self.settings)[0].collection_suffix(
                    shared_collector.boundary_settings(self.settings)
                ),
            ),
            (
                'rs',
                [self.settings['rs_root']],
                shared_collector.boundaries(self.settings)[1].collection_suffix(
                    shared_collector.boundary_settings(self.settings)
                ),
            ),
        ):
            start = self.settings['start']
            if not start and kind == 'rs':
                earliest = self.db.execute(
                    "SELECT min(captured) FROM fast_meta WHERE kind='xml'"
                ).fetchone()[0]
                if earliest:
                    start = earliest[:10]
            if not start:
                dates = [
                    r.name
                    for r in self.settings['aoi_roots']
                    if shared_collector.re.fullmatch(r'\d{8}', r.name)
                ]
                if dates:
                    start = (
                        datetime.strptime(min(dates), '%Y%m%d')
                        .date()
                        .isoformat()
                    )
            options = dict(self.settings['source_scan'], reconcile_seconds=0)
            if audit:
                options['full_rescan'] = True
            discovery = shared_collector.discovery_type()(
                self.settings['state'] / ('discover_' + kind),
                roots,
                suffix,
                options,
                start=start,
                end=self.settings['end'],
            )
            self.progress.show(
                f'[掃描] 檢查 {kind.upper()} 新增／變動檔案', force=True
            )
            pending = []

            def commit():
                # Input facts/dirty events are durable before discovery commits.
                # A crash between commits only replays facts, never loses them.
                self.db.commit()
                for path, error, retry in pending:
                    if retry:
                        continue
                    discovery.db.execute(
                        'UPDATE files SET status=?,error=? WHERE path=?',
                        (
                            'QUARANTINED' if error else 'COMMITTED',
                            error,
                            str(path.resolve()),
                        ),
                    )
                discovery.db.commit()
                pending.clear()

            try:
                for number, path in enumerate(discovery.scan(), 1):
                    try:
                        self.cache.read(path, kind)
                        pending.append((path, None, False))
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        shared_collector.ET.ParseError,
                    ) as exc:
                        self.db.execute(
                            'DELETE FROM inputs WHERE path=?',
                            (str(path.resolve()),),
                        )
                        retry = isinstance(exc, OSError)
                        pending.append((path, str(exc), retry))
                        issues.append(
                            dict(
                                kind='INVALID_' + kind.upper(),
                                source=str(path),
                                error=str(exc),
                            )
                        )
                    self.counters['new_or_changed_' + kind] += 1
                    if len(pending) >= 100:
                        commit()
                    self.progress.show(
                        f'[掃描] {kind.upper()} 新增／變動檔案已檢查 {number} 份'
                    )
                commit()
                self.counters['discovery_' + kind + '_directories'] = (
                    discovery.visited_directories
                )
                self.counters['discovery_' + kind + '_checked_files'] = (
                    discovery.checked_files
                )
                issues.extend(
                    dict(kind='QUARANTINED_' + kind.upper(), **issue)
                    for issue in discovery.issues()
                )
                self.consume_events()
                self.db.commit()
            finally:
                discovery.close()
        reused = max(
            0,
            self.db.execute('SELECT count(*) FROM fast_meta').fetchone()[0]
            - self.counters['new_or_changed_xml']
            - self.counters['new_or_changed_rs'],
        )
        self.counters['metadata_cache_hits'] = self.cache.hits + reused
        return time.perf_counter() - started

    def pair(self):
        started = time.perf_counter()
        dirty = self.db.execute(
            'SELECT product,captured FROM fast_dirty_acq ORDER BY product,captured'
        ).fetchall()
        for number, (product, captured) in enumerate(dirty, 1):
            rows = self.db.execute(
                'SELECT m.kind,i.payload FROM fast_meta m JOIN inputs i ON i.path=m.path '
                'WHERE m.product=? AND m.captured=? ORDER BY m.path',
                (product, captured),
            ).fetchall()
            xmls, records, seen, duplicates = [], [], set(), 0
            for kind, payload in rows:
                item = json.loads(payload)
                if kind == 'rs':
                    records.append(item)
                elif item['sha256'] not in seen:
                    xmls.append(item)
                    seen.add(item['sha256'])
                else:
                    duplicates += 1
            issues = []
            candidates, counts = shared_collector.join_records(
                xmls, records, self.settings, issues
            )
            counts['duplicate_xml_copies'] = duplicates
            previous = self.db.execute(
                'SELECT payload FROM fast_acq_stats WHERE product=? AND captured=?',
                (product, captured),
            ).fetchone()
            before = Counter(json.loads(previous[0])) if previous else Counter()
            for key in set(before) | set(counts):
                delta = counts[key] - before[key]
                self.db.execute(
                    'INSERT INTO fast_totals VALUES(?,?) '
                    'ON CONFLICT(key) DO UPDATE SET value=value+excluded.value',
                    (key, delta),
                )
            for (group,) in self.db.execute(
                'SELECT DISTINCT group_key FROM fast_candidates WHERE product=? AND captured=?',
                (product, captured),
            ).fetchall():
                self.dirty_group(product, group)
            self.db.execute(
                'DELETE FROM fast_candidates WHERE product=? AND captured=?',
                (product, captured),
            )
            prior_issues = Counter(
                dict(
                    self.db.execute(
                        'SELECT kind,count(*) FROM fast_issues '
                        'WHERE product=? AND captured=? GROUP BY kind',
                        (product, captured),
                    )
                )
            )
            next_issues = Counter(row['kind'] for row in issues)
            for key in set(prior_issues) | set(next_issues):
                self.db.execute(
                    'INSERT INTO fast_totals VALUES(?,?) '
                    'ON CONFLICT(key) DO UPDATE SET value=value+excluded.value',
                    ('issue:' + key, next_issues[key] - prior_issues[key]),
                )
            self.db.execute(
                'DELETE FROM fast_issues WHERE product=? AND captured=?',
                (product, captured),
            )
            for (_product, group), items in candidates.items():
                self.dirty_group(product, group)
                for item in items:
                    self.db.execute(
                        'INSERT OR REPLACE INTO fast_candidates VALUES(?,?,?,?,?,?,?,?,?)',
                        (
                            shared_collector.digest(item),
                            product,
                            captured,
                            group,
                            item['label'],
                            item['carrier'],
                            int(item['board']),
                            item['source'],
                            packed(item),
                        ),
                    )
            self.db.executemany(
                'INSERT INTO fast_issues VALUES(?,?,?,?)',
                [
                    (product, captured, issue['kind'], packed(issue))
                    for issue in issues
                ],
            )
            if rows:
                self.db.execute(
                    'INSERT OR REPLACE INTO fast_acq_stats VALUES(?,?,?)',
                    (product, captured, packed(dict(counts))),
                )
            else:
                self.db.execute(
                    'DELETE FROM fast_acq_stats WHERE product=? AND captured=?',
                    (product, captured),
                )
            self.db.execute(
                'DELETE FROM fast_dirty_acq WHERE product=? AND captured=?',
                (product, captured),
            )
            self.db.commit()
            self.progress.show(
                f'[配對] 本輪變動板次 {number}/{len(dirty)}；歷史未變動板次不重新配對'
            )
        self.counters['repaired_acquisitions'] = len(dirty)
        return time.perf_counter() - started

    def image_hash(self, row, validated, audit, decode):
        identifier = shared_collector.digest(row)
        cached = self.db.execute(
            'SELECT sha,bytes,decoded FROM fast_image_hashes WHERE id=?',
            (identifier,),
        ).fetchone()
        if not audit and cached and (cached[2] or not decode):
            self.counters['image_hash_cache_hits'] += 1
            return cached[0], cached[1]
        self.counters['source_image_reads'] += 1
        raw, checksum = shared_collector.read_image(
            row, validated, decode_image=decode
        )
        self.db.execute(
            'INSERT OR REPLACE INTO fast_image_hashes VALUES(?,?,?,?)',
            (identifier, checksum, len(raw), int(decode)),
        )
        return checksum, len(raw)

    def process_group(
        self, product, group, validated, issues, audit, dry_run, max_groups
    ):
        saved = self.db.execute(
            'SELECT status,receipt,audit_needed FROM fast_groups WHERE product=? AND group_key=?',
            (product, group),
        ).fetchone()
        receipt_file = shared_collector.receipt_path(
            self.settings, product, group
        )
        existing = json.loads(saved[1]) if saved and saved[1] else None
        # A complete filesystem receipt wins after a crash following publish_group.
        if not saved or saved[0] != 'READY':
            existing = (
                shared_collector.load_json(receipt_file)
                if receipt_file.exists()
                else None
            )
        folder = self.settings['output'] / product / group
        rows = [
            json.loads(r[0])
            for r in self.db.execute(
                'SELECT payload FROM fast_candidates '
                'WHERE product=? AND group_key=? ORDER BY captured,carrier,board,source,id',
                (product, group),
            )
        ]
        if not rows and not existing:
            self.db.execute(
                'DELETE FROM fast_groups WHERE product=? AND group_key=?',
                (product, group),
            )
            return None
        negatives, retry = set(), False
        for row in rows:
            if row['label'] != 'NG':
                continue
            try:
                checksum, _size = self.image_hash(row, validated, audit, False)
                negatives.add(checksum)
            except (OSError, ValueError) as exc:
                retry = True
                issues.append(
                    dict(
                        kind='UNREADABLE_NG_IMAGE',
                        source=row['source'],
                        error=str(exc),
                    )
                )
        if existing and folder.exists():
            if audit or not saved or saved[2] or existing['status'] != 'READY':
                shared_collector.verify_group(folder, existing)
                self.counters['existing_groups_audited'] += 1
            if any(s['sha256'] in negatives for s in existing['samples']):
                issues.append(
                    dict(
                        kind='PUBLISHED_LABEL_CONFLICT',
                        product=product,
                        group=group,
                        error='Previously exported OK content now has NG feedback; manual review required',
                    )
                )
                result = dict(
                    product=product,
                    group=group,
                    status='BLOCKED_LABEL_CONFLICT',
                )
            else:
                if existing['status'] != 'READY' and not dry_run:
                    for sample in existing['samples']:
                        shared_collector.assert_evidence_current(
                            sample, validated
                        )
                    existing['status'] = 'READY'
                    shared_collector.atomic_json(receipt_file, existing)
                    self.counters['recovered_groups'] += 1
                result = dict(
                    product=product,
                    group=group,
                    status='READY_UNCHANGED',
                    images=len(existing['samples']),
                    directory=str(folder),
                )
            self.store_group(product, group, result, existing, retry)
            return result
        if existing and existing['status'] == 'READY':
            raise ValueError(
                'A published OK group was removed; refusing to replace its samples: '
                + str(folder)
            )
        if existing and existing.get('stage'):
            shared_collector.clean_stage(Path(existing['stage']), self.settings)
        samples, used, filenames = [], set(), set()
        for row in rows:
            if row['label'] != 'OK':
                continue
            try:
                checksum, size = self.image_hash(row, validated, audit, True)
            except (OSError, ValueError) as exc:
                retry = True
                issues.append(
                    dict(
                        kind='UNREADABLE_OK_IMAGE',
                        source=row['source'],
                        error=str(exc),
                    )
                )
                continue
            if checksum in negatives:
                self.counters['conflicting_content_skipped'] += 1
                issues.append(
                    dict(
                        kind='CONFLICTING_IMAGE_LABEL',
                        source=row['source'],
                        product=product,
                        group=group,
                        sha256=checksum,
                    )
                )
                continue
            if checksum in used:
                self.counters['duplicate_images_seen'] += 1
                continue
            used.add(checksum)
            filename = shared_collector.boundaries(self.settings)[
                0
            ].collection_filename(row, len(samples), checksum)
            if filename.casefold() in filenames:
                raise ValueError('Image digest prefix collision')
            filenames.add(filename.casefold())
            samples.append(
                dict(row, filename=filename, sha256=checksum, bytes=size)
            )
            if len(samples) == self.settings['target']:
                break
        status = 'WAITING_IMAGES'
        if len(samples) == self.settings['target']:
            if dry_run:
                status = 'READY_TO_EXPORT'
            elif max_groups and self.counters['new_groups'] >= max_groups:
                status = 'READY_RUN_LIMIT'
            else:
                payloads = []
                for sample in samples:
                    self.counters['source_image_reads'] += 1
                    raw, checksum = shared_collector.read_image(
                        sample, validated
                    )
                    if checksum != sample['sha256']:
                        self.db.executemany(
                            'DELETE FROM fast_image_hashes WHERE id=?',
                            [(shared_collector.digest(row),) for row in rows],
                        )
                        self.db.commit()
                        raise ValueError(
                            'Image changed since cached selection; run 01 again: '
                            + sample['source']
                        )
                    payloads.append(raw)
                existing = shared_collector.publish_group(
                    self.settings, product, group, samples, payloads
                )
                self.counters['new_groups'] += 1
                self.counters['copied_images'] += len(samples)
                self.counters['copied_bytes'] += sum(
                    s['bytes'] for s in samples
                )
                status = 'READY_EXPORTED'
                self.progress.show(
                    f'[已收滿] {product} / {group}：{len(samples)} 張',
                    force=True,
                )
        result = dict(
            product=product,
            group=group,
            status=status,
            verified_unique_images=len(samples),
            target=self.settings['target'],
            missing=max(0, self.settings['target'] - len(samples)),
            ok_candidate_images=sum(r['label'] == 'OK' for r in rows),
        )
        self.store_group(product, group, result, existing, retry)
        return result

    def store_group(self, product, group, result, receipt, retry):
        status = (
            'READY'
            if result['status'] in {'READY_EXPORTED', 'READY_UNCHANGED'}
            else result['status']
        )
        self.db.execute(
            'INSERT OR REPLACE INTO fast_groups VALUES(?,?,?,?,?,?,?)',
            (
                product,
                group,
                status,
                packed(receipt) if receipt else None,
                packed(result),
                int(retry),
                0,
            ),
        )

    def groups(self, audit, dry_run, max_groups):
        started = time.perf_counter()
        for product, group in self.db.execute(
            'SELECT product,group_key FROM fast_groups WHERE retry=1 '
            "OR status IN ('READY_TO_EXPORT','READY_RUN_LIMIT')"
        ).fetchall():
            self.dirty_group(product, group)
        if audit:
            for product, group in self.db.execute(
                'SELECT product,group_key FROM fast_groups'
            ).fetchall():
                self.dirty_group(product, group)
        self.db.commit()
        dirty = self.db.execute(
            'SELECT product,group_key FROM fast_dirty_groups ORDER BY product,group_key'
        ).fetchall()
        output, validated = [], {}
        for number, (product, group) in enumerate(dirty, 1):
            group_issues = []
            result = self.process_group(
                product,
                group,
                validated,
                group_issues,
                audit,
                dry_run,
                max_groups,
            )
            self.db.execute(
                'DELETE FROM fast_group_issues WHERE product=? AND group_key=?',
                (product, group),
            )
            self.db.executemany(
                'INSERT INTO fast_group_issues VALUES(?,?,?,?)',
                [
                    (product, group, row['kind'], packed(row))
                    for row in group_issues
                ],
            )
            if result:
                output.append(result)
            self.db.execute(
                'DELETE FROM fast_dirty_groups WHERE product=? AND group_key=?',
                (product, group),
            )
            self.db.commit()
            self.progress.show(
                f'[群組進度] 本輪 {number}/{len(dirty)}；目前 {product} / {group}'
            )
        self.counters['groups_checked_this_run'] = len(dirty)
        return output, time.perf_counter() - started


def collect(settings, *, dry_run=False, max_groups=0, audit=False):
    started = time.perf_counter()
    progress = Progress()
    counters = Counter()
    issues = []
    profile = dict(
        version=shared_collector.VERSION,
        grouping=settings['grouping'],
        views=settings['views'],
        images_per_group=settings['target'],
    )
    owner = settings['state'] / 'profile.json'
    if owner.exists():
        if shared_collector.load_json(owner) != profile:
            raise ValueError(
                'Output already uses different grouping/view/count settings; use a different output_root'
            )
    else:
        if settings['output'].exists() and any(settings['output'].iterdir()):
            raise ValueError(
                'Nonempty OK output has no collector ownership record; choose an empty output_root'
            )
        shared_collector.atomic_json(owner, profile)
    index = Index(settings, counters, progress)
    initialization = time.perf_counter() - started
    try:
        discovery = index.discover(audit, issues)
        pairing = index.pair()
        groups, group_seconds = index.groups(audit, dry_run, max_groups)
        status = Counter(
            dict(
                index.db.execute(
                    'SELECT status,count(*) FROM fast_groups GROUP BY status'
                )
            )
        )
        status_counts = dict(status)
        ready = status_counts.pop('READY', 0)
        status_counts['READY_EXPORTED'] = counters['new_groups']
        status_counts['READY_UNCHANGED'] = ready - counters['new_groups']
        counters['unchanged_groups'] = ready - counters['new_groups']
        totals = dict(index.db.execute('SELECT key,value FROM fast_totals'))
        counters.update(
            {k: v for k, v in totals.items() if not k.startswith('issue:')}
        )
        issue_counts = Counter(
            {
                k[6:]: v
                for k, v in totals.items()
                if k.startswith('issue:') and v
            }
        )
        issue_counts.update(
            dict(
                index.db.execute(
                    'SELECT kind,count(*) FROM fast_group_issues GROUP BY kind'
                )
            )
        )
        issue_counts.update(issue['kind'] for issue in issues)
        stored = [
            json.loads(r[0])
            for r in index.db.execute(
                'SELECT payload FROM fast_issues ORDER BY product,captured,kind LIMIT 1000'
            )
        ]
        group_issue_rows = [
            json.loads(r[0])
            for r in index.db.execute(
                'SELECT payload FROM fast_group_issues '
                'ORDER BY product,group_key,kind LIMIT 1000'
            )
        ]
        details = (issues + group_issue_rows + stored)[:1000]
        seconds = round(time.perf_counter() - started, 3)
        progress.show(
            f'[群組檢查完成] 本輪檢查 {counters["groups_checked_this_run"]} 組；'
            f'已滿保留 {counters["unchanged_groups"]} 組；準備寫入報告',
            force=True,
        )
        report = dict(
            tool='confirmed_ok_collector',
            version=VERSION,
            accelerator_version=SCHEMA,
            status='NEEDS_REVIEW'
            if status.get('BLOCKED_LABEL_CONFLICT')
            else 'COMPLETED',
            dry_run=dry_run,
            audit=audit,
            generated_at=datetime.now().isoformat(timespec='seconds'),
            seconds=seconds,
            output_root=str(settings['output']),
            state_root=str(settings['state']),
            grouping=settings['grouping'],
            view=settings['views'],
            images_per_group=settings['target'],
            counters=dict(counters),
            group_status_counts=status_counts,
            issue_counts=dict(issue_counts),
            groups=groups,
            issues=details,
            group_details_scope='This run only; group_status_counts covers all indexed groups in selected scope',
            issue_details_truncated=sum(issue_counts.values()) > len(details),
            source_files_modified=False,
            training_executed=False,
            timings=dict(
                index_initialization=round(initialization, 3),
                source_discovery=round(discovery, 3),
                pairing=round(pairing, 3),
                group_processing=round(group_seconds, 3),
            ),
            note='Same V12 exact RS matching, content exclusion and deterministic first-N selection. '
            'Previously published groups stay frozen. New/changed evidence reopens only affected groups. '
            'Unchanged image hashes are cached; --audit explicitly revalidates all available evidence/outputs.',
        )
        save = time.perf_counter()
        shared_collector.atomic_json(
            settings['state'] / 'reports/latest.json', report
        )
        progress.show(
            f'[報告寫入完成] {time.perf_counter()-save:.2f} 秒；本輪合計 {time.perf_counter()-started:.2f} 秒',
            force=True,
        )
        print(
            f'[完成] 新輸出 {counters["new_groups"]} 組、{counters["copied_images"]} 張；'
            f'已收滿保留 {counters["unchanged_groups"]} 組；待補 {status.get("WAITING_IMAGES",0)} 組',
            flush=True,
        )
        if issue_counts:
            print(
                '[略過] '
                + '；'.join(
                    f'{k}={v}' for k, v in sorted(issue_counts.items())
                ),
                flush=True,
            )
        print(
            '[報告] ' + str(settings['state'] / 'reports/latest.json'),
            flush=True,
        )
        return report
    finally:
        index.db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--max-groups', type=int, default=0)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args(argv)
    if args.max_groups < 0:
        parser.error('--max-groups must be >= 0')
    try:
        settings = shared_collector.load_settings(args.config)
        print(
            f'[設定] 增量蒐集 / {settings["grouping"]} / {",".join(settings["views"])} / 每組 {settings["target"]} 張',
            flush=True,
        )
        print('[輸出] ' + str(settings['output']), flush=True)
        with shared_collector.run_lock(settings['state']):
            report = collect(
                settings,
                dry_run=args.dry_run,
                max_groups=args.max_groups,
                audit=args.audit,
            )
        return 2 if report['status'] == 'NEEDS_REVIEW' else 0
    except KeyboardInterrupt:
        print('\n[中止] 已完成的群組保留；下次 01 接續。', flush=True)
        return 130
    except Exception as exc:
        print(
            f'[失敗] {type(exc).__name__}: {exc}', file=sys.stderr, flush=True
        )
        return 1
