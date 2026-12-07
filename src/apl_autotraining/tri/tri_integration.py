"""Rule-based dispatch and TRI result merging, outside both model systems."""

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import time
import uuid
import xml.etree.ElementTree as ET
from collections import OrderedDict
from pathlib import Path, PureWindowsPath
from queue import Empty, Full, Queue
from threading import Event, Thread

from apl_autotraining.contracts.tri_contract import (
    OWNERS,
    atomic_xml,
    comp_key,
    components,
    light_name,
    map_relative,
    safe_child,
)
from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    read,
    sha,
)
from apl_autotraining.nonchiprc.review.aligned_replay import Admission
from apl_autotraining.nonchiprc.review.defect_filter import DefectFilter
from apl_autotraining.nonchiprc.training.training_exclusions import (
    exclude_training_images,
)
from apl_autotraining.tri import tri_result
from apl_autotraining.tri.tri_incremental import Recovery, WorkIndex


class Pending(ValueError):
    pass


class Integration:

    def __init__(
        self,
        root=None,
        *,
        config=None,
        clock=time.time,
        lane=None,
        initialize=True,
    ):
        self.root = Path(root or layout.engine_root()).resolve()
        self.clock = clock
        self.lane = lane
        settings = read(self.root / 'config/deployment.json')
        self.data = Path(settings['data_root']).resolve()
        self.config = config or read(self.root / 'config/tri_integration.json')
        from apl_autotraining.nonchiprc.inference.apl_result_policy import (
            LEGACY,
            validate,
        )

        validate(self.config.get('nonchiprc_result_policy', LEGACY))
        if self.config['merge'].get('window_output', 'empty') not in {
            'empty',
            'xml_names_empty_status',
        }:
            raise ValueError('Unsupported Type2 window output policy')
        self.defect_filter = DefectFilter(self.root, self.config)
        self.aligned_admission = Admission(self.data, self.config)
        self.training_exclusions = set()
        exclusion = self.config.get('training_exclusion')
        if exclusion:
            if not self.config.get('replay_window'):
                raise ValueError(
                    'Training sample exclusion requires an offline replay_window'
                )
            index_path = safe_child(self.data, exclusion['index'])
            if sha(index_path) != exclusion['sha256']:
                raise ValueError(
                    'Training exclusion index changed; verify the experiment configuration'
                )
            index = read(index_path)
            for key in index['images']:
                if (
                    not isinstance(key, list)
                    or len(key) != 5
                    or any(not isinstance(v, str) or not v for v in key)
                ):
                    raise ValueError('Invalid training exclusion identity')
                self.training_exclusions.add(tuple(key))
        self.paths = {
            k: self.path(v, internal=k in {'jobs', 'state', 'staging'})
            for k, v in self.config['paths'].items()
        }
        self.branches = {
            name: {k: self.path(v) for k, v in entry.items()}
            for name, entry in self.config['systems'].items()
        }
        if set(self.branches) != set(OWNERS):
            raise ValueError(
                'Integration requires chiprc and nonchiprc system paths'
            )
        if (
            self.config['merge'].get('component_light_rule', 'any_ng')
            != 'any_ng'
            or self.config['merge'].get('box_name', '') != ''
        ):
            raise ValueError(
                'This component-level adapter supports any_ng and an empty box_name'
            )
        if self.config['merge'].get('incomplete_result_policy', 'wait') not in {
            'wait',
            'omit_unjudged',
        }:
            raise ValueError(
                'incomplete_result_policy must be wait or omit_unjudged'
            )
        timeout = self.config['merge'].get('response_timeout_seconds')
        if timeout is not None and (
            not isinstance(timeout, (int, float)) or timeout < 0
        ):
            raise ValueError(
                'response_timeout_seconds must be nonnegative, or null to disable'
            )
        folders = [
            *self.paths.values(),
            *[v for d in self.branches.values() for v in d.values()],
        ]
        if any(
            a == b or a.is_relative_to(b) or b.is_relative_to(a)
            for i, a in enumerate(folders)
            for b in folders[i + 1 :]
        ):
            raise ValueError(
                'Ingress, staging, jobs, output and system folders must be separate'
            )
        for directory in [
            *self.paths.values(),
            *[v for d in self.branches.values() for v in d.values()],
        ]:
            directory.mkdir(parents=True, exist_ok=True)
        # A sibling staging folder shares the destination filesystem, including
        # external drives and UNC shares. It is outside the watched inbox.
        self.delivery_staging = {}
        for owner, entry in self.branches.items():
            for phase in ('aoi', 'rs'):
                inbox = entry[phase]
                stage = inbox.parent / ('.' + inbox.name + '.tri-staging')
                if any(
                    stage == p
                    or stage.is_relative_to(p)
                    or p.is_relative_to(stage)
                    for p in folders
                ):
                    raise ValueError(
                        'Delivery staging overlaps a configured folder: '
                        + str(stage)
                    )
                self.delivery_staging[owner, phase] = stage
        self.db = sqlite3.connect(
            self.paths['state'] / 'integration.sqlite3', timeout=30
        )
        if initialize:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.executescript("""
          CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, plan TEXT NOT NULL,
            status TEXT NOT NULL, created REAL NOT NULL, deadline REAL, next_check REAL NOT NULL,
            output TEXT, output_sha TEXT, error TEXT);
          CREATE INDEX IF NOT EXISTS due_jobs ON jobs(status,next_check);
          CREATE TABLE IF NOT EXISTS input_files(path TEXT PRIMARY KEY, signature TEXT,
            policy TEXT, retry_at REAL, status TEXT, detail TEXT);
          CREATE TABLE IF NOT EXISTS publications(path TEXT PRIMARY KEY,job_id TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS merge_notifications(job_id TEXT PRIMARY KEY,signature TEXT NOT NULL);
            """)
        self.work = WorkIndex(self.db, self.clock, initialize=initialize)
        exclusion_policy = digest(exclusion)
        stored = self.db.execute(
            "SELECT value FROM tri_control WHERE key='training_exclusion'"
        ).fetchone()
        if (
            stored
            and stored[0] != exclusion_policy
            and self.db.execute('SELECT 1 FROM jobs LIMIT 1').fetchone()
        ):
            self.db.close()
            raise ValueError(
                'Training exclusion policy changed; use a fresh experiment data_root'
            )
        if not stored or stored[0] != exclusion_policy:
            if (
                exclusion
                and self.db.execute('SELECT 1 FROM jobs LIMIT 1').fetchone()
            ):
                self.db.close()
                raise ValueError(
                    'Cannot enable training exclusion after dispatch; use a fresh experiment data_root'
                )
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO tri_control VALUES('training_exclusion',?)",
                    (exclusion_policy,),
                )
        self._rules = None
        self._rules_stamp = None
        self.watchers = {}
        self.recovery = Recovery()
        self._watch_roots = {}
        self._fallback_at = {}
        self._watch_modes = {}
        self._watch_alerts = []
        self._recovery_failed = set()
        self._plans = OrderedDict()
        self._runtime = dict(self.config.get('runtime', {}))
        for key, default in (
            ('plan_cache_entries', 256),
            ('work_budget_ms', 20),
            ('recovery_budget_ms', 2),
            ('recovery_entries_per_tick', 128),
            ('max_retry_attempts', 8),
            ('fallback_recovery_seconds', 30),
        ):
            if float(self._runtime.get(key, default)) <= 0:
                raise ValueError('runtime.' + key + ' must be positive')
        for key, default in (
            ('plan_cache_entries', 256),
            ('recovery_entries_per_tick', 128),
            ('max_retry_attempts', 8),
        ):
            if type(self._runtime.get(key, default)) is not int:
                raise ValueError('runtime.' + key + ' must be an integer')
        from apl_autotraining.tri.tri_archive import Archive

        try:
            self.archive = Archive(self, initialize=initialize)
        except Exception:
            self.db.close()
            raise

    def load_plan(self, path):
        key = str(path)
        if key not in self._plans:
            self._plans[key] = read(path)
            while len(self._plans) > int(
                self._runtime.get('plan_cache_entries', 256)
            ):
                self._plans.popitem(last=False)
        self._plans.move_to_end(key)
        return self._plans[key]

    def path(self, value, *, internal=False):
        value = str(value).replace('{data_root}', str(self.data))
        path = Path(value)
        result = (path if path.is_absolute() else self.data / path).resolve()
        if internal and (
            result == self.data or not result.is_relative_to(self.data)
        ):
            raise ValueError(
                'Internal job/state/staging paths must stay within data_root: '
                + str(result)
            )
        return result

    def rules(self):
        path = self.root / self.config['type_rules']
        info = path.stat()
        stamp = (info.st_size, info.st_mtime_ns)
        if stamp != self._rules_stamp:
            value = read(path)
            if value.get('schema') != 1 or not isinstance(
                value.get('types'), dict
            ):
                raise ValueError(
                    'Type rules require schema=1 and a types object'
                )
            rules = {
                str(k).strip().upper(): v for k, v in value['types'].items()
            }
            if len(rules) != len(value['types']) or any(
                not key or owner not in OWNERS for key, owner in rules.items()
            ):
                raise ValueError(
                    'Every Type must map explicitly to chiprc or nonchiprc'
                )
            self.default_owner = value.get('default_owner')
            if (
                self.default_owner is not None
                and self.default_owner not in OWNERS
            ):
                raise ValueError('Invalid default_owner in Type rules')
            self._rules = rules
            self._rules_stamp = stamp
            self.policy_hash = sha(path)
        return self._rules

    def source_image(self, raw, document):
        raw = str(raw).replace('\\', '/')
        mapping = self.config.get('image_mapping', {})
        # Explicit producer-prefix mappings support different machine drive
        # letters and images stored separately from the incoming XML.
        matches = []
        for entry in mapping.get('prefixes', []):
            prefix = str(entry['xml_prefix']).replace('\\', '/').rstrip('/')
            if not prefix:
                raise ValueError('Image mapping xml_prefix cannot be empty')
            if raw.casefold().startswith(prefix.casefold() + '/'):
                matches.append((len(prefix), entry, raw[len(prefix) + 1 :]))
        if matches:
            length = max(item[0] for item in matches)
            longest = [item for item in matches if item[0] == length]
            roots = {self.path(item[1]['local_root']) for item in longest}
            if len(roots) != 1:
                raise ValueError('Conflicting image prefix mappings')
            _, entry, tail = longest[0]
            candidate = safe_child(self.path(entry['local_root']), tail)
            relative = (
                'MAP/_mapped/' + digest([entry['xml_prefix']]) + '/' + tail
            )
            if not candidate.is_file():
                self.work.wait_image(candidate, document)
                raise Pending('WAITING_IMAGES: ' + str(candidate))
            return candidate, relative, sha(candidate)
        parts = raw.split('/')
        has_map = any(p.casefold() == 'map' for p in parts)
        if has_map:
            relative = map_relative(raw)
        elif (
            not Path(raw).is_absolute()
            and not PureWindowsPath(raw).is_absolute()
        ):
            safe_child(self.paths['aoi_inbox'], raw)
            relative = raw
        else:
            # Absolute PicPath is usable without a mapping only when it points
            # into the explicitly configured AOI inbox.
            candidate = Path(raw).resolve()
            if not candidate.is_relative_to(self.paths['aoi_inbox']):
                raise ValueError(
                    'External absolute PicPath requires image_mapping.prefixes'
                )
            relative = candidate.relative_to(self.paths['aoi_inbox']).as_posix()
        root = self.paths['aoi_inbox']
        candidates = []
        for parent in Path(document).resolve().parents:
            if parent != root and not parent.is_relative_to(root):
                continue
            candidate = safe_child(parent, relative)
            if candidate.is_file():
                candidates.append(candidate)
        if not candidates:
            from apl_autotraining.tri.tri_archive import archived_path

            for parent in Path(document).resolve().parents:
                if parent == root or parent.is_relative_to(root):
                    old = archived_path(
                        self.data,
                        safe_child(parent, relative),
                        state=self.paths['state'],
                    )
                    if old is not None:
                        candidates.append(old)
        if not candidates:
            for parent in Path(document).resolve().parents:
                if parent == root or parent.is_relative_to(root):
                    self.work.wait_image(safe_child(parent, relative), document)
            raise Pending('WAITING_IMAGES: ' + relative)
        hashes = {sha(p) for p in candidates}
        if len(hashes) != 1:
            raise ValueError('Conflicting delivered images for ' + relative)
        delivery_relative = relative if has_map else 'MAP/_relative/' + relative
        return candidates[0], delivery_relative, hashes.pop()

    def barcode(self, root, meta, source):
        policy = self.config.get('identity', {})
        attribute = policy.get('barcode_attribute', 'Barcode')
        value = root.get(attribute, '').strip() if attribute else ''
        match = re.fullmatch(
            re.escape(meta['timestamp']) + r'_(.+)\.[xX][mM][lL]', source.name
        )
        if not value and match:
            value = match[1]
        if not value and policy.get('allow_single_board_sn', True):
            boards = meta['rs_identity']['boards']
            if len(boards) == 1:
                value = next(iter(boards.values()))
        if (
            not value
            or any(c in value for c in '<>:"/\\|?*')
            or value in {'.', '..'}
            or value.endswith(('.', ' '))
        ):
            raise ValueError(
                'No valid barcode; configure identity.barcode_attribute or provide a barcode filename'
            )
        return value

    def report(self, key, status, detail):
        atomic(
            self.paths['state'] / 'reports' / (key + '.json'),
            dict(status=status, detail=detail, at=self.clock()),
        )

    def outside_replay_window(self, day):
        window = self.config.get('replay_window')
        return bool(
            window and not window['start'] <= day < window['end_exclusive']
        )

    def replay_xml(self, raw):
        root = ET.fromstring(raw)
        removed = (
            exclude_training_images(root, self.training_exclusions, self.config)
            if self.training_exclusions
            else 0
        )
        if removed:
            raw = ET.tostring(root, encoding='utf-8', xml_declaration=True)
        return root, raw, removed

    def capture(self, source):
        from apl_autotraining.nonchiprc.receiving.apl_io import header

        source = Path(source).resolve()
        if not source.is_relative_to(self.paths['aoi_inbox']):
            raise ValueError('Capture is outside configured ingress')
        checksum = sha(source)
        raw = source.read_bytes()
        if sha(source) != checksum:
            raise Pending('WAITING_XML: producer is still changing the file')
        root, raw, excluded = self.replay_xml(raw)
        meta = header(root)
        job = meta['delivery_id']
        if not self.aligned_admission.accepts(meta, raw):
            return dict(
                status='SKIPPED_OUTSIDE_ALIGNED_REPLAY', source=str(source)
            )
        if self.outside_replay_window(meta['production_date']):
            return dict(
                status='SKIPPED_OUTSIDE_REPLAY', job_id=job, source=str(source)
            )
        original_name = source.name
        if not components(root):
            if excluded:
                return dict(
                    status='SKIPPED_TRAINING',
                    job_id=job,
                    source=str(source),
                    excluded_training_images=excluded,
                )
            self.report(
                job,
                'SKIPPED_NO_COMPONENTS',
                'XML contains no Component entries',
            )
            return dict(
                status='SKIPPED_NO_COMPONENTS', job_id=job, source=str(source)
            )
        barcode = self.barcode(root, meta, source)
        prior = self.db.execute(
            'SELECT plan,status FROM jobs WHERE job_id=?', (job,)
        ).fetchone()
        if prior:
            saved = self.load_plan(prior[0])
            if (
                saved['xml_sha256'] != checksum
                or saved['source_name'] != original_name
            ):
                raise ValueError(
                    'Same acquisition was modified; original routed XML is immutable'
                )
            if prior[1] != 'PREPARING':
                if prior[1] == 'DISPATCHED':
                    self.work.merge_ready(job)
                self.work.capture_arrived(job)
                return dict(status='ALREADY_DISPATCHED', job_id=job)
            # Resume the original immutable responsibility roster, even if the
            # operator has since updated the Type table for future captures.
            for owner in saved['expected_owners']:
                self.deliver(saved, raw, owner)
            with self.db:
                self.db.execute(
                    "UPDATE jobs SET status='DISPATCHED',next_check=? WHERE job_id=?",
                    (self.clock(), job),
                )
                self.db.execute(
                    'INSERT OR IGNORE INTO tri_merge_work VALUES(?,?)',
                    (job, self.clock()),
                )
            self.work.capture_arrived(job)
            return dict(
                status='DISPATCHED',
                job_id=job,
                owners=saved['expected_owners'],
                resumed=True,
            )
        rules = self.rules()
        if not rules:
            raise Pending(
                'WAITING_TYPE_RULES: the production Type list has not been supplied'
            )
        roster = []
        unknown = []
        started = self.clock()
        for (board, name), comp in components(root).items():
            typecode = comp.get('Type', '').strip()
            owner = (
                rules.get(typecode.upper(), self.default_owner)
                if typecode
                else None
            )
            if owner is None:
                unknown.append(dict(board=board, component=name, type=typecode))
                continue
            reasons = self.defect_filter.reasons(comp)
            if reasons:
                roster.append(
                    dict(
                        board=board,
                        component=name,
                        type=typecode,
                        owner=owner,
                        images=[],
                        excluded=True,
                        exclusion_reason='3D_FILTER',
                        exclusion_details=reasons,
                    )
                )
                continue
            images = []
            lights = set()
            for node in comp.findall('./CompImage/Image'):
                light = light_name(node, self.config)
                if light in lights:
                    raise ValueError('Repeated light for component ' + name)
                lights.add(light)
                image, relative, image_sha = self.source_image(
                    node.get('PicPath', ''), source
                )
                images.append(
                    dict(
                        picpath=node.attrib['PicPath'],
                        relative_path=relative,
                        source=str(image),
                        sha256=image_sha,
                        light=light,
                        roi={
                            k: node.get(k)
                            for k in ('X1', 'Y1', 'X2', 'Y2', 'Angle', 'Camera')
                        },
                    )
                )
            if not images:
                raise Pending(
                    'WAITING_IMAGES: no CompImage/Image references for ' + name
                )
            roster.append(
                dict(
                    board=board,
                    component=name,
                    type=typecode,
                    owner=owner,
                    images=images,
                    window_names=[
                        w.get('Name', '') for w in comp.findall('Window')
                    ],
                )
            )
        if unknown:
            self.report(job, 'UNKNOWN_TYPES', unknown)
            raise Pending(
                'UNKNOWN_TYPES: '
                + ', '.join(sorted({r['type'] for r in unknown}))
            )
        plan = dict(
            schema=1,
            job_id=job,
            identity=meta['rs_identity'],
            product=meta['product'],
            station=meta['station'],
            timestamp=meta['timestamp'],
            barcode=barcode,
            source_name=original_name,
            xml_sha256=checksum,
            type_rules_sha256=self.policy_hash,
            expected_owners=sorted(
                {r['owner'] for r in roster if not r.get('excluded')}
            ),
            components=roster,
            defect_rules_sha256=self.defect_filter.sha256,
            created_at=started,
            box_name='',
            excluded_training_images=excluded,
        )
        # Both policies belong to the immutable acquisition. Changing settings
        # applies to new captures, not old waiting or completed jobs.
        plan['nonchiprc_result_policy'] = self.config.get(
            'nonchiprc_result_policy', 'all_views_required'
        )
        plan['window_output'] = self.config['merge'].get(
            'window_output', 'empty'
        )
        directory = self.paths['jobs'] / job
        directory.mkdir(exist_ok=True)
        atomic_xml(directory / 'source.xml', raw)
        atomic(directory / 'plan.json', plan)
        timeout = self.config['merge'].get('response_timeout_seconds')
        deadline = started + float(timeout) if timeout else None
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',
                (
                    job,
                    str(directory / 'plan.json'),
                    'PREPARING',
                    started,
                    deadline,
                    started,
                    None,
                    None,
                    None,
                ),
            )
        self.archive.record_capture(plan, source)
        for owner in plan['expected_owners']:
            self.deliver(plan, raw, owner)
        if sha(source) != checksum:
            raise ValueError('Capture XML changed during dispatch')
        self.report(
            job,
            'DISPATCHED',
            dict(owners=plan['expected_owners'], components=len(roster)),
        )
        with self.db:
            self.db.execute(
                "UPDATE jobs SET status='DISPATCHED',next_check=? WHERE job_id=?",
                (self.clock(), job),
            )
            self.db.execute(
                'INSERT OR IGNORE INTO tri_merge_work VALUES(?,?)',
                (job, self.clock()),
            )
        self.work.capture_arrived(job)
        return dict(
            status='DISPATCHED',
            job_id=job,
            owners=plan['expected_owners'],
            excluded_training_images=excluded,
        )

    def deliver(self, plan, raw, owner, *, phase='capture'):
        destination = (
            self.branches[owner]['aoi' if phase == 'capture' else 'rs']
            / plan['job_id']
        )
        checksum = hashlib.sha256(raw).hexdigest()
        name = plan['source_name']
        task = dict(plan, owner=owner, phase=phase, xml_sha256=checksum)
        if destination.exists():
            xml = destination / 'XML' / name
            existing = read(xml.with_name(xml.name + '.task.json'))
            if phase == 'review' and isinstance(existing, dict):
                # Accept already-delivered tasks from the previous adapter.
                # Source trust now follows the configured RS inbox, as in v15.
                existing = dict(existing)
                existing.pop('review_provenance', None)
            if not xml.is_file() or sha(xml) != checksum or existing != task:
                raise ValueError('Conflicting existing branch delivery')
            return
        stage_root = self.delivery_staging[
            owner, 'aoi' if phase == 'capture' else 'rs'
        ]
        stage_root.mkdir(parents=True, exist_ok=True)
        stage = stage_root / uuid.uuid4().hex
        stage.mkdir()
        try:
            if phase == 'capture':
                copied = set()
                for comp in plan['components']:
                    if comp['owner'] != owner:
                        continue
                    for image in comp['images']:
                        target = safe_child(stage, image['relative_path'])
                        if target in copied:
                            if sha(target) != image['sha256']:
                                raise ValueError(
                                    'Shared image reference has conflicting bytes'
                                )
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            shutil.copy2(image['source'], target)
                        except FileNotFoundError:
                            # Another completed job can retire a shared original
                            # after this capture resolved it. The pinned archive
                            # index is published before retirement.
                            from apl_autotraining.tri.tri_archive import (
                                archived_path,
                            )

                            saved = archived_path(
                                self.data,
                                image['source'],
                                state=self.paths['state'],
                            )
                            if saved is None:
                                raise
                            shutil.copy2(saved, target)
                        if sha(target) != image['sha256']:
                            raise Pending(
                                'WAITING_IMAGES: source changed during dispatch'
                            )
                        copied.add(target)
            xml = stage / 'XML' / name
            xml.parent.mkdir(parents=True)
            xml.write_bytes(raw)
            atomic(xml.with_name(name + '.task.json'), task)
            # Stage outside the watched branch; publish only after images and task are ready.
            assert stage.resolve().is_relative_to(stage_root)
            assert destination.resolve().is_relative_to(
                self.branches[owner]['aoi' if phase == 'capture' else 'rs']
            )
            stage.rename(destination)
        finally:
            if stage.exists():
                assert stage.resolve().is_relative_to(stage_root)
                shutil.rmtree(stage)

    def review(self, source):
        if not self.config.get('review_ingress_enabled', True):
            return dict(status='REVIEW_INGRESS_DISABLED', source=str(source))
        from apl_autotraining.nonchiprc.receiving.apl_io import (
            header,
            time_value,
        )

        source = Path(source).resolve()
        if not source.is_relative_to(self.paths['rs_inbox']):
            raise ValueError('Review is outside configured review ingress')
        root, raw, excluded = self.replay_xml(source.read_bytes())
        meta = header(root)
        job = meta['delivery_id']
        if self.outside_replay_window(meta['production_date']):
            return dict(
                status='SKIPPED_OUTSIDE_REPLAY', job_id=job, source=str(source)
            )
        if self.config.get('replay_window') and root.get('ConfirmTime'):
            if self.outside_replay_window(
                time_value(root.attrib['ConfirmTime']).date().isoformat()
            ):
                return dict(
                    status='SKIPPED_OUTSIDE_REPLAY',
                    job_id=job,
                    source=str(source),
                )
        if not components(root):
            if excluded:
                return dict(
                    status='SKIPPED_TRAINING',
                    job_id=job,
                    source=str(source),
                    excluded_training_images=excluded,
                )
            return dict(
                status='SKIPPED_NO_COMPONENTS', job_id=job, source=str(source)
            )
        query = "SELECT plan FROM jobs WHERE job_id=? AND status!='PREPARING'"
        row = self.db.execute(query, (job,)).fetchone()
        if not row:
            with self.db:
                self.db.execute(
                    'INSERT OR IGNORE INTO tri_review_waiters VALUES(?,?)',
                    (job, str(source)),
                )
                row = self.db.execute(query, (job,)).fetchone()
        if not row:
            raise Pending(
                'WAITING_CAPTURE: review has no matching dispatched capture'
            )
        if not root.get('ConfirmTime'):
            raise Pending('WAITING_CONFIRMATION: review has no ConfirmTime')
        plan = self.load_plan(row[0])
        for owner in plan['expected_owners']:
            self.deliver(plan, raw, owner, phase='review')
        return dict(status='REVIEW_DISPATCHED', job_id=job)

    def merge(self, job):
        from apl_autotraining.nonchiprc.receiving.apl_io import header

        row = self.db.execute(
            'SELECT plan,status,deadline,output,output_sha FROM jobs WHERE job_id=?',
            (job,),
        ).fetchone()
        if not row:
            raise ValueError('Unknown merge job')
        if row[1] == 'JSON_READY':
            path = Path(row[3])
            if (path.is_file() and sha(path) != row[4]) or (
                not path.is_file()
                and not self.archive.published_snapshot(job, row[4])
            ):
                raise ValueError('Published machine JSON changed')
            return dict(status='ALREADY_PUBLISHED', path=row[3])
        if row[1] in {'TIMED_OUT', 'CONFLICT', 'NO_AI_RESULTS'}:
            return dict(status=row[1])
        plan = self.load_plan(row[0])
        expired = row[2] is not None and self.clock() >= row[2]
        partial = (
            self.config['merge'].get('incomplete_result_policy', 'wait')
            == 'omit_unjudged'
        )
        if expired and not partial:
            self.set_job(
                job,
                'TIMED_OUT',
                'Machine response deadline passed; preserve manual review',
            )
            return dict(status='TIMED_OUT')
        decisions = {}
        waiting = []
        missing_owners = []
        result_files = []
        for owner in plan['expected_owners']:
            directory = self.branches[owner]['results']
            paths = [
                p
                for p in [
                    directory / job / plan['source_name'],
                    directory / plan['source_name'],
                ]
                if p.is_file()
            ]
            owned = [
                c
                for c in plan['components']
                if c['owner'] == owner and not c.get('excluded')
            ]
            expected = {comp_key(c['board'], c['component']) for c in owned}
            versions = []
            for path in paths:
                try:
                    root = ET.parse(path).getroot()
                    if header(root)['rs_identity'] != plan['identity']:
                        raise ValueError(
                            'Result XML belongs to another product/board/capture: '
                            + str(path)
                        )
                    nodes = components(root)
                    verdicts = {
                        key: nodes[key].get('AI_result', '').strip().upper()
                        for key in expected
                    }
                    if any(
                        v not in {'OK', 'NG', ''} for v in verdicts.values()
                    ):
                        raise ValueError(
                            'Result XML AI_result must be OK, NG or blank'
                        )
                    versions.append(verdicts)
                    result_files.append(
                        dict(owner=owner, path=str(path), sha256=sha(path))
                    )
                except (OSError, ValueError, KeyError, ET.ParseError) as exc:
                    if not partial or not expired:
                        raise
                    # A broken owner's response cannot starve the valid owner's
                    # results past the aggregation deadline. Never use its data.
                    self.report(job + '-' + owner, 'INVALID_RESULT', str(exc))
                    versions = []
                    break
            if versions and any(v != versions[0] for v in versions[1:]):
                self.set_job(
                    job, 'CONFLICT', 'Conflicting result copies from ' + owner
                )
                return dict(status='CONFLICT')
            if not versions:
                missing_owners.append(owner)
                waiting.append(owner)
                continue
            if any(not v for v in versions[0].values()):
                waiting.append(owner)
            decisions.update(
                {key: value for key, value in versions[0].items() if value}
            )
        # A returned XML is the owner's final response. Blank components are
        # unjudged, not a reason to withhold the other components forever.
        # Missing owners still have time to respond until the configured limit.
        if waiting and (not partial or (missing_owners and not expired)):
            self.set_job(
                job, 'WAITING_RESULTS', 'Waiting for ' + ','.join(waiting)
            )
            return dict(status='WAITING_RESULTS', owners=waiting)
        if not decisions and (partial or not plan['expected_owners']):
            status = 'TIMED_OUT' if expired else 'NO_AI_RESULTS'
            self.set_job(
                job,
                status,
                'No judged components; preserve original AOI/manual workflow',
            )
            return dict(status=status)
        if not partial and len(decisions) != sum(
            not c.get('excluded') for c in plan['components']
        ):
            raise ValueError('Merged component roster is incomplete')
        output = self.paths['json_output'] / (
            plan['timestamp'] + '_' + plan['barcode'] + '.json'
        )
        previous = self.db.execute(
            'SELECT job_id FROM publications WHERE path=?', (str(output),)
        ).fetchone()
        if previous and previous[0] != job:
            raise ValueError(
                'TRI filename collision across products/stations; configure separate output roots'
            )
        if output.exists() and not previous:
            raise ValueError(
                'Untracked machine JSON exists; refusing to overwrite'
            )
        payload = tri_result.machine_json(
            plan, decisions, self.config['merge'].get('format', 'type1')
        )
        self.archive.publication_receipt(plan, payload, result_files)
        atomic(output, payload)
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO publications VALUES(?,?)',
                (str(output), job),
            )
            self.db.execute(
                "UPDATE jobs SET status='JSON_READY',output=?,output_sha=?,error=NULL WHERE job_id=?",
                (str(output), sha(output), job),
            )
        unjudged = [
            dict(board=c['board'], component=c['component'], owner=c['owner'])
            for c in plan['components']
            if comp_key(c['board'], c['component']) not in decisions
        ]
        self.report(
            job,
            'JSON_READY',
            dict(
                path=str(output),
                components=len(decisions),
                unjudged_components=unjudged,
            ),
        )
        return dict(
            status='JSON_READY', path=str(output), unjudged_components=unjudged
        )

    def set_job(self, job, status, error):
        prior = self.db.execute(
            'SELECT status,error FROM jobs WHERE job_id=?', (job,)
        ).fetchone()
        if prior == (status, error):
            return
        with self.db:
            self.db.execute(
                'UPDATE jobs SET status=?,error=?,next_check=? WHERE job_id=?',
                (status, error, self.clock() + 1, job),
            )
        self.report(job, status, error)

    def inspect_file(self, path, phase, *, force=False):
        path = Path(path).resolve()
        info = path.stat()
        signature = str((info.st_size, info.st_mtime_ns))
        self.rules()
        policy = digest(
            [self.policy_hash, self.config, self.defect_filter.sha256]
        )
        prior = self.db.execute(
            'SELECT signature,policy,retry_at,status FROM input_files WHERE path=?',
            (str(path),),
        ).fetchone()
        if (
            prior
            and prior[0:2] == (signature, policy)
            and (prior[3] == 'DONE' or (not force and prior[2] > self.clock()))
        ):
            return None
        try:
            result = (
                self.capture(path) if phase == 'capture' else self.review(path)
            )
            status, retry, detail = 'DONE', 0, json.dumps(result)
        except (OSError, ValueError, KeyError, ET.ParseError) as exc:
            status, retry, detail = (
                'WAITING',
                self.clock() + float(self.config.get('retry_seconds', 5)),
                str(exc),
            )
            self.report(
                digest(str(path)), status, dict(path=str(path), error=detail)
            )
            result = dict(status=status, source=str(path), reason=detail)
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO input_files VALUES(?,?,?,?,?,?)',
                (str(path), signature, policy, retry, status, detail),
            )
            if status == 'DONE' and phase == 'capture':
                self.db.execute(
                    'DELETE FROM tri_image_waiters WHERE capture_path=?',
                    (str(path),),
                )
            if status == 'DONE' and phase == 'review':
                self.db.execute(
                    'DELETE FROM tri_review_waiters WHERE path=?', (str(path),)
                )
        return result

    def merge_due(self, limit=16):
        outcomes = []
        # Only configured deadlines and jobs woken by a result/capture event are
        # active. Years of WAITING_RESULTS with no new result cost no polling IO.
        with self.db:
            self.db.execute(
                """INSERT OR IGNORE INTO tri_merge_work
                SELECT job_id,? FROM jobs INDEXED BY tri_deadlines WHERE deadline IS NOT NULL
                AND status IN ('DISPATCHED','WAITING_RESULTS') AND deadline<=?
                ORDER BY deadline LIMIT ?""",
                (self.clock(), self.clock(), limit),
            )
        pending = self.db.execute(
            """SELECT j.job_id,n.signature,j.status,j.error FROM tri_merge_work w
            JOIN jobs j ON j.job_id=w.job_id
            LEFT JOIN merge_notifications n ON n.job_id=j.job_id
            WHERE w.due<=? ORDER BY w.due LIMIT ?""",
            (self.clock(), limit),
        ).fetchall()
        for job, notified, prior_status, prior_error in pending:
            try:
                result = self.merge(job)
            except (OSError, ValueError, KeyError, ET.ParseError) as exc:
                self.set_job(job, 'WAITING_RESULTS', str(exc))
                result = dict(
                    status='WAITING_RESULTS', job_id=job, error=str(exc)
                )
            signature = json.dumps(result, sort_keys=True)
            # Old versions only remembered notifications in RAM. Migrate their
            # existing waiting state silently; restart must not replay every job.
            old_waiting = (
                notified is None
                and prior_status == 'WAITING_RESULTS'
                and result['status'] == 'WAITING_RESULTS'
                and 'error' not in result
                and prior_error
                == 'Waiting for ' + ','.join(result.get('owners', []))
            )
            if notified != signature:
                with self.db:
                    self.db.execute(
                        'INSERT OR REPLACE INTO merge_notifications VALUES(?,?)',
                        (job, signature),
                    )
                    self.db.execute(
                        'DELETE FROM tri_merge_work WHERE job_id=?', (job,)
                    )
                if not old_waiting:
                    outcomes.append(dict(result, job_id=job))
            else:
                with self.db:
                    self.db.execute(
                        'DELETE FROM tri_merge_work WHERE job_id=?', (job,)
                    )
        return outcomes

    def startup_summary(self):
        counts = dict(
            self.db.execute(
                'SELECT status,count FROM tri_job_counts WHERE count>0'
            )
        )
        return dict(
            status='STARTUP_SUMMARY',
            routed_jobs=sum(v for k, v in counts.items() if k != 'PREPARING'),
            preparing_jobs=counts.get('PREPARING', 0),
            waiting_results=counts.get('DISPATCHED', 0)
            + counts.get('WAITING_RESULTS', 0),
            published_json=counts.get('JSON_READY', 0),
        )

    def notify_result(self, path):
        from apl_autotraining.nonchiprc.receiving.apl_io import header

        path = Path(path).resolve()
        before = path.stat()
        signature = str((before.st_size, before.st_mtime_ns))
        prior = self.db.execute(
            'SELECT signature FROM tri_result_inputs WHERE path=?', (str(path),)
        ).fetchone()
        if prior and prior[0] == signature:
            return None
        raw = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise Pending(
                'WAITING_RESULT_XML: producer is still changing the file'
            )
        job = header(ET.fromstring(raw))['delivery_id']
        query = 'SELECT status,plan FROM jobs WHERE job_id=?'
        row = self.db.execute(query, (job,)).fetchone()
        if not row:
            with self.db:
                self.db.execute(
                    'INSERT OR IGNORE INTO tri_result_waiters VALUES(?,?)',
                    (job, str(path)),
                )
                row = self.db.execute(query, (job,)).fetchone()
        if not row:
            raise Pending('WAITING_CAPTURE: result has no matching capture')
        plan = self.load_plan(row[1])
        allowed = {
            p
            for owner in plan['expected_owners']
            for p in (
                self.branches[owner]['results'] / job / plan['source_name'],
                self.branches[owner]['results'] / plan['source_name'],
            )
        }
        if path not in allowed:
            raise ValueError(
                'Result filename/path does not match its assigned task'
            )
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO tri_result_inputs VALUES(?,?)',
                (str(path), signature),
            )
            self.db.execute(
                'DELETE FROM tri_result_waiters WHERE path=?', (str(path),)
            )
            if row[0] in {'DISPATCHED', 'WAITING_RESULTS'}:
                self.db.execute(
                    'INSERT OR IGNORE INTO tri_merge_work VALUES(?,?)',
                    (job, self.clock()),
                )
        return dict(status='RESULT_RECEIVED', job_id=job)

    def _watch_setup(self):
        if self.watchers:
            return
        from apl_autotraining.nonchiprc.receiving.directory_watch import (
            DirectoryWatch,
        )

        specs = {'capture': self.paths['aoi_inbox']}
        if self.config.get('review_ingress_enabled', True):
            specs['review'] = self.paths['rs_inbox']
        specs.update(
            {
                'result:' + owner: self.branches[owner]['results']
                for owner in OWNERS
            }
        )
        for number, entry in enumerate(
            self.config.get('image_mapping', {}).get('prefixes', [])
        ):
            root = self.path(entry['local_root'])
            if not root.is_relative_to(self.paths['aoi_inbox']):
                specs['image:' + str(number)] = root
        for kind, root in specs.items():
            if self.lane is not None and kind.split(':', 1)[0] not in (
                {'capture', 'image'} if self.lane == 'capture' else {self.lane}
            ):
                continue
            self.watchers[kind] = DirectoryWatch(root)
            self._watch_roots[kind] = root
            self._fallback_at[kind] = self.clock() + float(
                self._runtime.get('fallback_recovery_seconds', 30)
            )
            if not kind.startswith('image:'):
                self.recovery.schedule(kind, root)

    def _pump_events(self):
        for kind, watcher in self.watchers.items():
            root = self._watch_roots[kind]
            active = watcher.active
            if not active and self._watch_modes.get(kind) is not False:
                self._watch_alerts.append(
                    dict(status='WATCHER_DEGRADED', kind=kind, source=str(root))
                )
            elif active and self._watch_modes.get(kind) is False:
                self._watch_alerts.append(
                    dict(
                        status='WATCHER_RECOVERED', kind=kind, source=str(root)
                    )
                )
            self._watch_modes[kind] = active
            for path in watcher.drain():
                if path is None:
                    self._watch_alerts.append(
                        dict(
                            status='WATCHER_OVERFLOW',
                            kind=kind,
                            source=str(root),
                            recovery='background_bounded',
                        )
                    )
                    self.recovery.schedule(
                        'capture' if kind.startswith('image:') else kind,
                        self.paths['aoi_inbox']
                        if kind.startswith('image:')
                        else root,
                        again=True,
                    )
                    continue
                path = Path(path)
                if (
                    path.suffix.lower() == '.xml'
                    and path.is_file()
                    and not kind.startswith('image:')
                ):
                    self.work.offer(
                        kind,
                        path,
                        priority=3 if kind.startswith('result') else 2,
                    )
                else:
                    if self.lane in (None, 'capture'):
                        self.work.image_arrived(path)
                    if path.is_dir() and not kind.startswith('image:'):
                        self.recovery.schedule(
                            kind,
                            path if len(self.recovery.walks) < 64 else root,
                        )
            if (
                not active or kind in self._recovery_failed
            ) and self.clock() >= self._fallback_at[kind]:
                # A degraded watcher is recovered explicitly in bounded slices.
                # Native monitoring is required for normal real-time operation.
                self.recovery.schedule(
                    'capture' if kind.startswith('image:') else kind,
                    self.paths['aoi_inbox']
                    if kind.startswith('image:')
                    else root,
                    again=True,
                )
                self._fallback_at[kind] = self.clock() + float(
                    self._runtime.get('fallback_recovery_seconds', 30)
                )
                self._recovery_failed.discard(kind)
                if not active:
                    from apl_autotraining.nonchiprc.receiving.directory_watch import (
                        DirectoryWatch,
                    )

                    watcher.close()
                    self.watchers[kind] = DirectoryWatch(root)

    def _recover_file(self, kind, path):
        try:
            info = path.stat()
            signature = str((info.st_size, info.st_mtime_ns))
        except FileNotFoundError:
            return
        table = (
            'tri_result_inputs' if kind.startswith('result') else 'input_files'
        )
        prior = self.db.execute(
            'SELECT signature FROM ' + table + ' WHERE path=?',
            (str(path.resolve()),),
        ).fetchone()
        if prior and prior[0] == signature:
            if table == 'tri_result_inputs':
                return
            state = self.db.execute(
                'SELECT status FROM input_files WHERE path=?',
                (str(path.resolve()),),
            ).fetchone()
            if state and state[0] == 'DONE':
                return
        self.work.offer(kind, path, priority=1)

    def once(self, limit=128, *, on_event=None):
        if self.lane == 'archive':
            events = self.archive.poll()
            if on_event is not None:
                for event in events:
                    on_event(event)
            return events
        outcomes = []

        def record(events):
            for event in events:
                outcomes.append(event)
                if on_event is not None:
                    on_event(event)

        if self.lane in (None, 'capture', 'review'):
            old_policy = getattr(self, 'policy_hash', None)
            self.rules()
            if (
                self.lane in (None, 'capture')
                and old_policy is not None
                and old_policy != self.policy_hash
            ):
                self.recovery.schedule('capture', self.paths['aoi_inbox'])
        merge_here = self.lane in (None, 'result')
        self._watch_setup()
        self._pump_events()
        record(self._watch_alerts)
        self._watch_alerts.clear()
        if merge_here:
            record(self.merge_due())
        # Real events get serviced before any background history recovery.
        if self.work.next_file(self.lane) is None:
            self.recovery.step(
                self._recover_file,
                budget_ms=float(self._runtime.get('recovery_budget_ms', 2)),
                limit=int(self._runtime.get('recovery_entries_per_tick', 128)),
            )
            while self.recovery.errors:
                kind, folder, reason = self.recovery.errors.popleft()
                self._recovery_failed.add(kind)
                record(
                    [
                        dict(
                            status='RECOVERY_ERROR',
                            kind=kind,
                            source=folder,
                            reason=reason,
                        )
                    ]
                )
        deadline = (
            time.perf_counter()
            + float(self._runtime.get('work_budget_ms', 20)) / 1000
        )
        for _ in range(limit):
            self._pump_events()
            item = self.work.next_file(self.lane)
            if not item:
                break
            kind, path, attempts, revision = item
            if not Path(path).is_file():
                self.work.finish(kind, path, revision=revision)
                continue
            try:
                result = (
                    self.notify_result(path)
                    if kind.startswith('result')
                    else self.inspect_file(path, kind, force=True)
                )
            except (OSError, ValueError, KeyError, ET.ParseError) as exc:
                result = dict(status='WAITING', source=path, reason=str(exc))
            if result and result.get('status') == 'WAITING':
                self.work.retry(
                    kind,
                    path,
                    attempts,
                    delay=float(self.config.get('retry_seconds', 5)),
                    maximum=int(self._runtime.get('max_retry_attempts', 8)),
                    revision=revision,
                )
            else:
                self.work.finish(kind, path, revision=revision)
            if result:
                signature = json.dumps(result, sort_keys=True)
                previous = self.db.execute(
                    'SELECT detail FROM tri_input_notifications WHERE kind=? AND path=?',
                    (kind, path),
                ).fetchone()
                if not previous or previous[0] != signature:
                    with self.db:
                        self.db.execute(
                            'INSERT OR REPLACE INTO tri_input_notifications VALUES(?,?,?)',
                            (kind, path, signature),
                        )
                    record([result])
            if merge_here:
                record(self.merge_due())
            if time.perf_counter() >= deadline:
                break
        if merge_here:
            record(self.merge_due())
        return outcomes

    def close(self):
        for watcher in self.watchers.values():
            watcher.close()
        self.recovery.close()
        self.db.close()


def run_lane(root, config, lane, stop, emit):
    """Own one watch set and one SQLite connection for this work loop."""
    previous_error = None
    poll_seconds = float(config.get('poll_seconds', 0.1))
    while not stop.is_set():
        worker = None
        try:
            worker = Integration(
                root, config=config, lane=lane, initialize=False
            )
            while not stop.is_set():
                worker.once(on_event=emit)
                previous_error = None
                stop.wait(poll_seconds)
        except Exception as exc:
            detail = f'{type(exc).__name__}: {exc}'
            if detail != previous_error:
                emit(dict(status='WORKER_RETRY', lane=lane, reason=detail))
                previous_error = detail
        finally:
            if worker is not None:
                worker.close()
        stop.wait(1)


def format_event(event):
    if not isinstance(event, dict):
        return str(event)
    status = event.get('status', '')
    now_str = time.strftime('%H:%M:%S')
    job = (event.get('job_id') or '')[:8]
    if status == 'DISPATCHED':
        owners = ', '.join(event.get('owners', []))
        return f'[{now_str}] [05_TRI][分流 DISPATCHED] 板子: {job} -> 分送至: {owners}'
    if status == 'JSON_READY':
        out_name = Path(event.get('output', '')).name
        return f'[{now_str}] [05_TRI][完成 JSON_READY] 板子: {job} -> 產出: {out_name}'
    if status == 'ARCHIVED':
        files = event.get('files', 0)
        return f'[{now_str}] [05_TRI][歸檔 ARCHIVED]   板子: {job} -> 封存 {files} 件檔案至 archive'
    if status == 'ALREADY_DISPATCHED':
        return f'[{now_str}] [05_TRI][略過重複] 板子: {job} (先前已分流過)'
    if status == 'WORKERS_STARTED':
        lanes = ', '.join(event.get('lanes', []))
        return f'[{now_str}] [05_TRI][服務啟動] 監聽工作線: {lanes}'
    if status == 'STARTUP_SUMMARY':
        return f"[{now_str}] [05_TRI][系統就緒] 佇列統計: 待推論={event.get('waiting_results', 0)}, 已產出JSON={event.get('published_json', 0)}"
    if status == 'WAITING_RESULTS':
        wait = event.get('reason') or ''
        return f'[{now_str}] [05_TRI][等待結果] 板子: {job} -> {wait}'
    return f'[{now_str}] [05_TRI][{status}] ' + json.dumps(
        event, ensure_ascii=False
    )


def run_continuous(instance):
    stop = Event()
    events = Queue(maxsize=4096)

    def emit(event):
        # Terminal output can pause independently of line processing. Receipts
        # and status changes are already committed by the lane that produced them.
        try:
            events.put_nowait(event)
        except Full:
            pass

    lanes = ['capture', 'result']
    if instance.config.get('review_ingress_enabled', True):
        lanes.insert(1, 'review')
    if instance.archive.enabled:
        lanes.append('archive')
    workers = [
        Thread(
            target=run_lane,
            name='tri-' + lane,
            args=(instance.root, instance.config, lane, stop, emit),
        )
        for lane in lanes
    ]
    print(format_event(dict(status='WORKERS_STARTED', lanes=lanes)), flush=True)
    for worker in workers:
        worker.start()
    try:
        while not stop.is_set():
            try:
                event = events.get(timeout=0.25)
            except Empty:
                continue
            print(format_event(event), flush=True)
    finally:
        stop.set()
        for worker in workers:
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=None)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.root = args.root or layout.engine_root()
    from apl_autotraining.deployment.data_root_bootstrap import file_lock
    from apl_autotraining.nonchiprc.deployment.common import singleton

    data = Path(
        read(args.root / 'config/deployment.json')['data_root']
    ).resolve()
    # Acquire ownership before opening/migrating the durable indexes.
    with file_lock(data / '.active/integration.lock'):
        instance = Integration(args.root)
        try:
            with singleton(instance.paths['state'] / 'integration.lock'):
                print('[05_TRI] TRI 整合服務已啟動；監聽中...', flush=True)
                print(format_event(instance.startup_summary()), flush=True)
                if args.once:
                    instance.once(
                        on_event=lambda event: print(
                            format_event(event), flush=True
                        )
                    )
                else:
                    run_continuous(instance)
        finally:
            instance.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(
            'Stopped. Routed jobs and partial results are retained.', flush=True
        )
