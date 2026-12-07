"""Copy-only human review packets and exact-image label import, outside models."""

import csv
import hashlib
import json
import shutil
import sqlite3
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from apl_autotraining.contracts.tri_contract import safe_child
from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    now,
    read,
    sha,
)
from apl_autotraining.nonchiprc.receiving.apl_io import parse_document

CLASSES = ('待分類', 'OK', 'NG', '無法判定')
FIELDS = (
    'sample_id',
    'phase',
    'product',
    'component',
    'physical_component',
    'board',
    'type',
    'light',
    'capture_time',
    'capture_token',
    'station',
    'production_date',
    'image_sha256',
    'sampling_bucket',
    'score',
    'threshold_at_sampling',
    'decision',
    'backend',
    'model_version',
    'crop_metadata',
    'board_sn',
    'source_image',
    'source_xml',
    'source_xml_sha256',
    'exclusion_reason',
    'file',
)


class ManualReview:

    def __init__(self, context):
        self.context = context
        setting = context.settings.get('manual_review', {})
        value = setting.get('root', '{data_root}/manual_review').replace(
            '{data_root}', context.settings['data_root']
        )
        self.root = Path(value).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = self.root / '.state'
        self.state.mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.state / 'manual.sqlite3', timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS exported(id TEXT PRIMARY KEY,batch TEXT);
          CREATE TABLE IF NOT EXISTS packets(id TEXT PRIMARY KEY,manifest_sha TEXT,items TEXT);
          CREATE TABLE IF NOT EXISTS human_labels(product TEXT,component TEXT,sha TEXT,label TEXT,
            PRIMARY KEY(product,component,sha));
          CREATE TABLE IF NOT EXISTS imported(id TEXT PRIMARY KEY,label TEXT,received_at TEXT);
          CREATE TABLE IF NOT EXISTS classifications(id TEXT PRIMARY KEY,label TEXT);
          CREATE TABLE IF NOT EXISTS initial_candidates(product TEXT,component TEXT,sha TEXT,item TEXT,path TEXT,
            PRIMARY KEY(product,component,sha));
          CREATE TABLE IF NOT EXISTS initial_groups(product TEXT,component TEXT,items TEXT,
            PRIMARY KEY(product,component));
          CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
          CREATE TABLE IF NOT EXISTS open_packets(id TEXT PRIMARY KEY);
          CREATE TABLE IF NOT EXISTS folder_work(id TEXT PRIMARY KEY,due REAL,revision INTEGER DEFAULT 1,attempts INTEGER DEFAULT 0,priority INTEGER DEFAULT 2);
        """)
        if 'priority' not in {
            r[1] for r in self.db.execute('PRAGMA table_info(folder_work)')
        }:
            self.db.execute(
                'ALTER TABLE folder_work ADD COLUMN priority INTEGER DEFAULT 2'
            )
        if not self.db.execute(
            "SELECT 1 FROM settings WHERE key='open_packets_v1'"
        ).fetchone():
            with self.db:
                self.db.execute(
                    'INSERT OR IGNORE INTO open_packets SELECT id FROM packets'
                )
                self.db.execute(
                    "INSERT INTO settings VALUES('open_packets_v1','1')"
                )
        owner = str(Path(context.settings['data_root']).resolve())
        prior = self.db.execute(
            "SELECT value FROM settings WHERE key='experiment'"
        ).fetchone()
        if prior and prior[0] != owner:
            self.db.close()
            raise ValueError('manual_review root belongs to another experiment')
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO settings VALUES('experiment',?)",
                (owner,),
            )
        self.date_layout = None
        if setting.get('layout', 'batch') == 'date_product':
            from apl_autotraining.nonchiprc.review.manual_date_layout import (
                DateLayout,
            )

            self.date_layout = DateLayout(self)

    def packet_path(self, batch):
        return (
            self.date_layout.packet_path(batch)
            if self.date_layout and self.date_layout.dated(batch)
            else self.root / batch
        )

    def review_group(self, path, item):
        if self.date_layout and self.date_layout.dated(Path(path).name):
            return self.date_layout.group(item)
        return safe_child(path, item['product'] + '/' + item['component'])

    def close(self):
        self.db.close()
        from apl_autotraining.nonchiprc.receiving.apl_io import _CROPPERS

        data = Path(self.context.settings['data_root']).resolve()
        for key, processor in list(_CROPPERS.items()):
            if Path(key[0]).resolve().is_relative_to(data):
                processor.close()
                del _CROPPERS[key]

    def allowed(self, item):
        cutoff = (
            self.context.settings.get('rs_adapter_options', {})
            .get('apl_manual', {})
            .get('holdout_start')
        )
        return not cutoff or item['production_date'] < cutoff

    def item(self, meta, image, phase, prediction=None):
        p = prediction or {}
        source = Path(image['source'])
        checksum = image.get('sha256') or sha(source)
        physical = image['physical_component']
        light = image['light']
        identity = (
            phase,
            meta['delivery_id'],
            physical,
            light,
            checksum,
            p.get('backend', ''),
            p.get('model_version', ''),
        )
        sample_id = digest(identity)
        xml = Path(meta['xml'])
        snapshot = (
            self.context.runtime
            / 'batches'
            / str(meta.get('batch_id', ''))
            / 'source.xml'
        )
        if phase == 'review' and snapshot.is_file():
            xml = snapshot
        if phase == 'initial':
            # 05 may archive the delivered XML before the operator finishes
            # sorting initial samples. Preserve the exact capture bytes with
            # the review provenance; sample identity and crop pixels stay the same.
            payload = xml.read_bytes()
            checksum_xml = hashlib.sha256(payload).hexdigest()
            folder = self.state / 'initial_xml'
            folder.mkdir(exist_ok=True)
            saved = folder / (checksum_xml + '.xml')
            if not saved.is_file():
                pending = folder / (
                    checksum_xml + '.' + uuid.uuid4().hex + '.tmp'
                )
                try:
                    pending.write_bytes(payload)
                    pending.replace(saved)
                finally:
                    pending.unlink(missing_ok=True)
            if sha(saved) != checksum_xml:
                raise ValueError('Initial source XML snapshot changed')
            xml = saved
        return dict(
            sample_id=sample_id,
            phase=phase,
            product=meta['product'],
            component=image['component'],
            physical_component=physical,
            board=str(image['board']),
            type=image['type'],
            light=light,
            capture_time=meta['timestamp'],
            capture_token=meta['rs_identity']['capture_token'],
            station=meta['station'],
            production_date=meta['production_date'],
            image_sha256=checksum,
            sampling_bucket=p.get('sampling_bucket', 'initial_unlabeled'),
            score=p.get('score', ''),
            threshold_at_sampling=p.get('threshold_at_sampling', ''),
            decision=p.get('decision', ''),
            backend=p.get('backend', ''),
            model_version=p.get('model_version', ''),
            crop_metadata=json.dumps(
                image.get('crop_metadata', {}),
                ensure_ascii=False,
                sort_keys=True,
            ),
            board_sn=meta['rs_identity']['boards'].get(str(image['board']), ''),
            source_image=str(source),
            source_xml=str(xml),
            source_xml_sha256=sha(xml),
            exclusion_reason='',
            file=f'{sample_id}{source.suffix.lower()}',
        )

    def initial(self):
        """Export up to eight distinct, not-yet-staged samples per missing group."""
        if self.context.settings.get('manual_review', {}).get(
            'fixed_initial_manifest'
        ):
            return dict(
                status='FIXED_INITIAL_READY',
                source=self.context.settings['initial_ok_root'],
                message='Use 02 to train the prepared fixed initial samples; no new initial extraction is needed.',
            )
        source = self.context.source('aoi_source')
        limit = int(
            self.context.settings.get('manual_review', {}).get(
                'initial_images_per_group', 8
            )
        )
        if limit <= 0:
            raise ValueError('initial_images_per_group must be positive')
        counts = Counter()
        seen = set()
        items = []
        for checked, document in enumerate(sorted(source.rglob('*.xml')), 1):
            meta = parse_document(
                document, self.context.settings, exclude_initial=False
            )
            for image in meta['images']:
                group = (meta['product'], image['component'])
                initial = Path(self.context.settings['initial_ok_root'])
                if not initial.is_absolute():
                    initial = self.context.root / initial
                staged = list(
                    (initial / meta['product'] / image['component']).glob(
                        '*.png'
                    )
                )
                if len(staged) >= limit or counts[group] >= limit - len(staged):
                    continue
                item = self.item(meta, image, 'initial')
                if not self.allowed(item):
                    continue
                content = (group, item['image_sha256'])
                if (
                    content in seen
                    or self.db.execute(
                        'SELECT 1 FROM exported WHERE id=?',
                        (item['sample_id'],),
                    ).fetchone()
                ):
                    continue
                seen.add(content)
                counts[group] += 1
                items.append(item)
            if checked % 100 == 0:
                print(
                    f'INITIAL EXPORT: {checked} XML, {len(items)} selected images',
                    flush=True,
                )
        return self.publish(items)

    def samples(self):
        """Export exactly the existing model sampler's selected three buckets."""
        db = self.context.queue.connect()
        items = []
        cached = {}
        # Explicit operator command, not a resident loop. Lookups retain each
        # acquisition's XML, ROI and model-version provenance.
        products = {self.context.product} | {
            r[0] for r in db.execute('SELECT DISTINCT product FROM batches')
        }
        for product in sorted(products):
            production = self.context.for_product(product).production()
            for manifest in sorted(
                (production.review_queue_root / '_manifests').glob('*.csv')
            ):
                with manifest.open(encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        if row.get('sampling_bucket') not in {
                            'near_threshold',
                            'predicted_NG',
                            'predicted_OK',
                        }:
                            continue
                        source = Path(row['source_image_path']).resolve()
                        if not source.is_relative_to(
                            self.context.runtime / 'batches'
                        ):
                            raise ValueError(
                                'Sample is outside immutable acquisition snapshots'
                            )
                        batch = source.relative_to(
                            self.context.runtime / 'batches'
                        ).parts[0]
                        if batch not in cached:
                            cached[batch] = read(
                                self.context.runtime
                                / 'batches'
                                / batch
                                / 'manifest.json'
                            )
                        meta = cached[batch]
                        if not meta:
                            raise ValueError(
                                'Missing sampled acquisition manifest'
                            )
                        images = [
                            image
                            for image in meta['images']
                            if image['component'] == row['component']
                            and image['sha256'] == row['image_sha256']
                        ]
                        if not images:
                            raise ValueError(
                                'Sample does not match its acquisition image'
                            )
                        image = dict(images[0], source=str(source))
                        item = self.item(meta, image, 'review', row)
                        if self.allowed(item):
                            items.append(item)
        return self.publish(items)

    def export_batch(self, batch_id):
        """Read one committed sampler manifest; no historical directory scan."""
        receipt = read(self.context.root / 'results' / (batch_id + '.json'))
        if not receipt:
            raise ValueError(
                'Missing completed inference receipt for automatic review export'
            )
        meta = read(
            self.context.runtime / 'batches' / batch_id / 'manifest.json'
        )
        summary = read(receipt['summary'])
        queue = (
            self.context.for_product(meta['product'])
            .production()
            .review_queue_root
        )
        path = queue / '_manifests' / (summary['run_id'] + '.csv')
        if not path.exists():
            return dict(status='NO_SELECTED_SAMPLES', images=0)
        items = []
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('sampling_bucket') not in {
                    'near_threshold',
                    'predicted_NG',
                    'predicted_OK',
                }:
                    continue
                source = Path(row['source_image_path']).resolve()
                if not source.is_relative_to(
                    self.context.runtime / 'batches' / batch_id
                ):
                    raise ValueError(
                        'Automatic sample belongs to another acquisition'
                    )
                images = [
                    i
                    for i in meta['images']
                    if i['component'] == row['component']
                    and i['sha256'] == row['image_sha256']
                ]
                if len(images) != 1:
                    raise ValueError(
                        'Automatic sample image does not match inference'
                    )
                item = self.item(
                    meta, dict(images[0], source=str(source)), 'review', row
                )
                if self.allowed(item):
                    items.append(item)
        return self.publish(items)

    def holdout(self, source):
        """Export raw heldout images for human truth, without reading ConfirmDefect."""
        return self._holdout(source)

    def _holdout(self, source):
        from apl_autotraining.contracts.tri_contract import light_name
        from apl_autotraining.nonchiprc.receiving.apl_io import (
            crop,
            header,
            model_key,
        )
        from apl_autotraining.nonchiprc.review.defect_filter import DefectFilter

        source = Path(source).resolve()
        if not source.is_dir():
            raise FileNotFoundError(source)
        config = read(self.context.root / 'config/tri_integration.json')
        routes = read(self.context.root / config['type_rules'])
        exclusions = DefectFilter(self.context.root, config)
        cutoff = (
            self.context.settings.get('rs_adapter_options', {})
            .get('apl_manual', {})
            .get('holdout_start')
        )
        if not cutoff:
            raise ValueError(
                'Configure holdout_start before exporting isolated test data'
            )
        items = []
        for xml in sorted(source.rglob('*.xml')):
            root = ET.parse(xml).getroot()
            meta = header(root)
            meta['xml'] = str(xml)
            if meta['production_date'] < cutoff:
                continue
            for board in root.findall('./Board'):
                for component in board.findall('./Component'):
                    typecode = component.get('Type', '').strip()
                    if (
                        not typecode
                        or routes['types'].get(
                            typecode.upper(), routes.get('default_owner')
                        )
                        != 'nonchiprc'
                    ):
                        continue
                    reasons = exclusions.reasons(component)
                    for node in component.findall('./CompImage/Image'):
                        light = light_name(node, config)
                        if light not in self.context.settings['view']:
                            continue
                        image, geometry = crop(
                            xml,
                            node.attrib['PicPath'],
                            component,
                            node,
                            self.context.settings,
                        )
                        physical = component.attrib['CompName']
                        row = dict(
                            source=str(image),
                            component=model_key(
                                physical,
                                light,
                                self.context.settings['grouping'],
                            ),
                            physical_component=physical,
                            board=str(int(board.attrib['imulti'])),
                            type=typecode,
                            light=light,
                            crop_metadata=geometry,
                        )
                        item = self.item(meta, row, 'holdout')
                        if reasons:
                            item['exclusion_reason'] = '3D_FILTER'
                        items.append(item)
        return self.publish(items)

    def publish(self, items):
        if self.date_layout:
            return self.date_layout.publish(items)
        unique = {
            i['sample_id']: i
            for i in items
            if not self.db.execute(
                'SELECT 1 FROM exported WHERE id=?', (i['sample_id'],)
            ).fetchone()
        }
        if not unique:
            return dict(status='NO_NEW_SAMPLES', images=0)
        batch = (
            'batch_'
            + datetime.now().strftime('%Y%m%d_%H%M%S')
            + '_'
            + uuid.uuid4().hex[:6]
        )
        stage = self.state / (batch + '.staging')
        stage.mkdir()
        try:
            for item in unique.values():
                source = Path(item['source_image'])
                if sha(source) != item['image_sha256']:
                    raise ValueError('Acquisition image changed before export')
                group = safe_child(
                    stage, item['product'] + '/' + item['component']
                )
                for category in CLASSES:
                    (group / category).mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, group / '待分類' / item['file'])
                if sha(group / '待分類' / item['file']) != item['image_sha256']:
                    raise ValueError('Review export hash mismatch')
            path = stage / 'manifest.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(unique.values())
            checksum = sha(path)
            # Commit provenance first. An interrupted publish is visible as a
            # staged packet and can be recovered without changing sample IDs.
            with self.db:
                self.db.execute(
                    'INSERT INTO packets VALUES(?,?,?)',
                    (
                        batch,
                        checksum,
                        json.dumps(list(unique.values()), ensure_ascii=False),
                    ),
                )
                self.db.execute(
                    'INSERT OR IGNORE INTO open_packets VALUES(?)', (batch,)
                )
                self.db.executemany(
                    'INSERT INTO exported VALUES(?,?)',
                    [(key, batch) for key in unique],
                )
            stage.rename(self.root / batch)
        except BaseException:
            # Leave staged data for inspection; never remove human-review data.
            raise
        return dict(
            status='EXPORTED',
            batch=str(self.root / batch),
            images=len(unique),
            buckets=dict(
                Counter(i['sampling_bucket'] for i in unique.values())
            ),
        )

    def recover(self):
        if self.date_layout:
            self.date_layout.recover()
        for stage in self.state.glob('batch_*.staging'):
            batch = stage.name[: -len('.staging')]
            target = self.root / batch
            if self.date_layout and self.date_layout.dated(batch):
                continue
            if (
                self.db.execute(
                    'SELECT 1 FROM packets WHERE id=?', (batch,)
                ).fetchone()
                and not target.exists()
            ):
                stage.rename(target)

    def import_packet(self, path):
        path = Path(path).resolve()
        batch = path.name
        if self.date_layout:
            result = self.date_layout.import_scope(path)
            if result is not None:
                return result
        packet = self.db.execute(
            'SELECT manifest_sha,items FROM packets WHERE id=?', (batch,)
        ).fetchone()
        if not packet or sha(path / 'manifest.csv') != packet[0]:
            raise ValueError(
                'Unknown or changed manifest; return the original complete batch'
            )
        items = json.loads(packet[1])
        prepared = []
        counts = Counter()
        deferred = 0
        known_paths = {
            f"{i['product']}/{i['component']}/{category}/{i['file']}"
            for i in items
            for category in CLASSES
        }
        for image in (
            ()
            if self.date_layout and self.date_layout.dated(batch)
            else path.rglob('*')
        ):
            if (
                image.is_file()
                and image.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'}
                and image.relative_to(path).as_posix() not in known_paths
            ):
                raise ValueError(
                    'Unexpected image in returned batch: ' + str(image)
                )
        batch_labels = {}
        for item in items:
            group = self.review_group(path, item)
            copies = [
                (category, group / category / item['file'])
                for category in CLASSES
                if (group / category / item['file']).is_file()
            ]
            if len(copies) != 1:
                raise ValueError(
                    'Each sample must exist in exactly one classification folder: '
                    + item['sample_id']
                )
            label, image = copies[0]
            if sha(image) != item['image_sha256']:
                raise ValueError('Human-review image was modified')
            prior = self.db.execute(
                'SELECT label,received_at FROM imported WHERE id=?',
                (item['sample_id'],),
            ).fetchone()
            if prior and prior[0] != label:
                raise ValueError(
                    'Previously imported label changed; inspect conflict'
                )
            counts[label] += 1
            if label in {'待分類', '無法判定'}:
                continue
            if item['phase'] != 'holdout' and not self.allowed(item):
                raise ValueError(
                    'Held-out image cannot enter training or update feedback'
                )
            conflict = self.db.execute(
                'SELECT label FROM human_labels WHERE product=? AND component=? AND sha=?',
                (item['product'], item['component'], item['image_sha256']),
            ).fetchone()
            if conflict and conflict[0] != label:
                raise ValueError(
                    'Conflicting human labels for identical component/image content'
                )
            key = (item['product'], item['component'], item['image_sha256'])
            if key in batch_labels and batch_labels[key] != label:
                raise ValueError(
                    'Conflicting human labels within the returned batch'
                )
            batch_labels[key] = label
            if item['phase'] != 'holdout':
                from apl_autotraining.nonchiprc.review.defect_filter import (
                    DefectFilter,
                )

                config = read(self.context.root / 'config/tri_integration.json')
                filter_ = DefectFilter(self.context.root, config)
                if sha(item['source_xml']) != item['source_xml_sha256']:
                    raise ValueError(
                        'Original acquisition XML changed after export'
                    )
                root = ET.parse(item['source_xml']).getroot()
                comp = [
                    c
                    for c in root.findall('./Board/Component')
                    if c.get('CompName') == item['physical_component']
                ]
                if len(comp) != 1 or filter_.reasons(comp[0]):
                    raise ValueError(
                        'Excluded 3D or missing component cannot enter training/update labels'
                    )
            received = prior[1] if prior else now()
            if item['phase'] == 'review' and self.context.settings.get(
                'aligned_replay'
            ):
                from apl_autotraining.nonchiprc.review.historical_review_folders import (
                    Reference,
                )

                if not hasattr(self, '_historical_reference'):
                    self._historical_reference = Reference(self.context)
                historical = self._historical_reference.lookup(item)
                if not self._historical_reference.available(historical):
                    deferred += 1
                    continue
                received = prior[1] if prior else historical['confirmed_at']
            prepared.append((item, label, image, received))
        # Validate all entries before writing any truth records or initial OK.
        records = []
        for item, label, image, received in prepared:
            if item['phase'] == 'initial' and label == 'OK':
                self.stage_initial(item, image)
            if item['phase'] == 'review':
                meta = dict(
                    product=item['product'],
                    station=item['station'],
                    timestamp=item['capture_time'],
                    capture_token=item['capture_token'],
                )
                entry = dict(
                    physical_component=item['physical_component'],
                    board=item['board'],
                    type=item['type'],
                    light=item['light'],
                    image_sha256=item['image_sha256'],
                    label=label,
                    sample_id=item['sample_id'],
                )
                records.append(
                    dict(
                        meta,
                        record_id=digest(
                            ['manual-human-v1', item['sample_id'], label]
                        ),
                        labels=[entry],
                        received_at=received,
                        reference_id=batch + '/' + item['sample_id'],
                        label_mode='explicit',
                        label_source='HUMAN',
                        rs_adapter='apl_manual',
                        source=str(path),
                        raw_sha256=item['image_sha256'],
                    )
                )
        # Queue insertion is idempotent across a crash before the local receipt.
        inserted = self.context.queue.insert_rs(records)
        with self.db:
            for item in items:
                group = self.review_group(path, item)
                label = next(
                    category
                    for category in CLASSES
                    if (group / category / item['file']).is_file()
                )
                self.db.execute(
                    'INSERT OR REPLACE INTO classifications VALUES(?,?)',
                    (item['sample_id'], label),
                )
            for item, label, image, received in prepared:
                self.db.execute(
                    'INSERT OR IGNORE INTO human_labels VALUES(?,?,?,?)',
                    (
                        item['product'],
                        item['component'],
                        item['image_sha256'],
                        label,
                    ),
                )
                self.db.execute(
                    'INSERT OR IGNORE INTO imported VALUES(?,?,?)',
                    (item['sample_id'], label, received),
                )
        result = dict(
            status='IMPORTED',
            batch=batch,
            classes=dict(counts),
            feedback_records_inserted=inserted,
            initial_ok=sum(
                i['phase'] == 'initial' and label == 'OK'
                for i, label, _, _ in prepared
            ),
            deferred_historical_images=deferred,
            initial_groups_ready=self.db.execute(
                'SELECT count(*) FROM initial_groups'
            ).fetchone()[0],
        )
        with self.db:
            unresolved = self.db.execute(
                'SELECT count(*) FROM classifications c JOIN json_each(?) i '
                "ON c.id=json_extract(i.value,'$.sample_id') WHERE c.label IN ('待分類','無法判定')",
                (packet[1],),
            ).fetchone()[0]
            if not unresolved and not deferred:
                self.db.execute('DELETE FROM open_packets WHERE id=?', (batch,))
        atomic(self.state / (batch + '.import.json'), dict(result, at=now()))
        return result

    def evaluate(self):
        """Score frozen models using only manually reviewed heldout packets."""
        from apl_autotraining.nonchiprc.deployment.apl_test import metrics
        from apl_autotraining.nonchiprc.inference.current_model_evaluation import (
            Scorer,
            clean_pins,
            snapshot_models,
        )

        rows = []
        for batch, raw in self.db.execute(
            'SELECT id,items FROM packets ORDER BY id'
        ):
            for item in json.loads(raw):
                if item['phase'] != 'holdout':
                    continue
                label = self.db.execute(
                    'SELECT label FROM classifications WHERE id=?',
                    (item['sample_id'],),
                ).fetchone()
                rows.append(
                    dict(
                        item,
                        label=label[0]
                        if label and label[0] in {'OK', 'NG'}
                        else '',
                        capture_id=item['capture_token'],
                        physical_component=item['physical_component'],
                        component=item['physical_component'],
                        model_key=item['component'],
                        status='UNDETERMINED'
                        if label and label[0] == '無法判定'
                        else 'PENDING_HUMAN',
                        decision='',
                        score='',
                        threshold='',
                    )
                )
        if not rows:
            raise ValueError(
                'Use 08 to export isolated test images, then classify and import with 07'
            )
        report = (
            self.context.root
            / 'reports/manual_evaluation'
            / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        )
        report.mkdir(parents=True)
        from apl_autotraining.nonchiprc.review.defect_filter import DefectFilter

        filter_ = DefectFilter(
            self.context.root,
            read(self.context.root / 'config/tri_integration.json'),
        )
        xml_cache = {}
        for row in rows:
            source = row['source_xml']
            if source not in xml_cache:
                if sha(source) != row['source_xml_sha256']:
                    raise ValueError('Heldout source XML changed')
                root = ET.parse(source).getroot()
                xml_cache[source] = {
                    c.get('CompName'): filter_.reasons(c)
                    for c in root.findall('./Board/Component')
                }
            if xml_cache[source].get(row['physical_component']):
                row['exclusion_reason'] = '3D_FILTER'
        scorer = Scorer(
            self.context.settings, self.context.production().backbone
        )
        provenance = {}
        for product in sorted({r['product'] for r in rows}):
            group = [r for r in rows if r['product'] == product]
            self.context.for_product(product)
            folder = report / product
            folder.mkdir()
            routes, failures, meta = snapshot_models(
                self.context.root,
                self.context.settings,
                product,
                {r['model_key'] for r in group},
                folder,
            )
            provenance[product] = meta
            try:
                ready = defaultdict(list)
                for row in group:
                    if row['exclusion_reason']:
                        row['status'] = 'EXCLUDED_3D'
                        continue
                    if row['label'] not in {'OK', 'NG'}:
                        continue
                    route = routes.get(row['model_key'])
                    if not route:
                        row['status'] = 'NO_MODEL'
                        continue
                    path = Path(row['source_image'])
                    if sha(path) != row['image_sha256']:
                        raise ValueError('Frozen heldout crop changed')
                    ready[row['model_key']].append(row)
                for key, images in sorted(ready.items()):
                    scores = scorer.score(
                        [Path(row['source_image']) for row in images],
                        routes[key],
                    )
                    if len(scores) != len(images):
                        raise ValueError('Incomplete heldout scores')
                    for row, (score, threshold, decision) in zip(
                        images, scores
                    ):
                        row.update(
                            status='SCORED',
                            score=score,
                            threshold=threshold,
                            decision=decision,
                        )
                    print(
                        f'EVALUATE {product} {key}: {len(images)} images',
                        flush=True,
                    )
            finally:
                clean_pins(folder)
        # Different light visibility can produce different human labels. Component
        # truth is NG if any view was explicitly NG, OK only if all were reviewed OK.
        groups = defaultdict(list)
        for row in rows:
            groups[
                (
                    row['product'],
                    row['capture_id'],
                    row['board'],
                    row['component'],
                )
            ].append(row)
        components = []
        from apl_autotraining.nonchiprc.inference.apl_result_policy import (
            combine,
            configured,
        )

        for key, images in groups.items():
            label = (
                'NG'
                if any(i['label'] == 'NG' for i in images)
                else 'OK'
                if all(i['label'] == 'OK' for i in images)
                else ''
            )
            result = combine(
                [i['light'] for i in images],
                images,
                configured(self.context.settings),
            )
            scored = result['covered'] and label in {'OK', 'NG'}
            decision = result['decision']
            components.append(
                dict(
                    product=key[0],
                    capture_id=key[1],
                    board=key[2],
                    component=key[3],
                    label=label,
                    status='SCORED' if scored else 'INCOMPLETE',
                    decision=decision,
                    lights=len(images),
                    reason=result['reason'],
                    coverage=result['coverage'],
                )
            )
        overall = metrics(rows)
        component_metrics = {
            k.replace('images', 'components'): v
            for k, v in metrics(components).items()
        }
        summary = dict(
            overall=overall,
            overall_by_component=component_metrics,
            statuses=dict(Counter(r['status'] for r in rows)),
            products={
                p: metrics([r for r in rows if r['product'] == p])
                for p in sorted({r['product'] for r in rows})
            },
            truth_source='HUMAN_FOLDER_CLASSIFICATION',
            heldout_used_for_training=False,
            model_snapshots=provenance,
        )
        summary['defect_rules_sha256'] = filter_.sha256
        cfg = read(self.context.root / 'config/apl_test.json', {})
        summary['estimated_combined_effective_accuracy'] = (
            1 - cfg.get('chiprc_share', 0.2)
        ) * overall['effective_accuracy'] + cfg.get(
            'chiprc_share', 0.2
        ) * cfg.get(
            'chiprc_accuracy', 0.94
        )
        for filename, items in [
            ('predictions.csv', rows),
            ('component_predictions.csv', components),
        ]:
            with (report / filename).open(
                'w', encoding='utf-8-sig', newline=''
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)
        atomic(report / 'results.json', summary)
        atomic(
            self.context.root / 'reports/manual_evaluation/latest.json',
            dict(report=str(report)),
        )
        return dict(report=str(report), **summary)

    def stage_initial(self, item, image):
        if self.context.settings.get('manual_review', {}).get(
            'fixed_initial_manifest'
        ):
            raise ValueError(
                'Fixed initial samples are read-only; this experiment cannot replace them'
            )
        from PIL import Image

        root = Path(self.context.settings['initial_ok_root'])
        if not root.is_absolute():
            root = self.context.root / root
        group = safe_child(root, item['product'] + '/' + item['component'])
        pool = safe_child(
            self.state / 'initial_pool',
            item['product'] + '/' + item['component'],
        )
        pool.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as frame:
            if frame.format != 'PNG':
                raise ValueError('Initial APL crop must be PNG')
        target = pool / (item['image_sha256'] + '.png')
        if target.exists() and sha(target) != item['image_sha256']:
            raise ValueError('Initial pool hash conflict')
        if not target.exists():
            shutil.copy2(image, target)
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO initial_candidates VALUES(?,?,?,?,?)',
                (
                    item['product'],
                    item['component'],
                    item['image_sha256'],
                    json.dumps(item, ensure_ascii=False),
                    str(target),
                ),
            )
        saved = self.db.execute(
            'SELECT items FROM initial_groups WHERE product=? AND component=?',
            (item['product'], item['component']),
        ).fetchone()
        limit = int(
            self.context.settings.get('manual_review', {}).get(
                'initial_images_per_group', 8
            )
        )
        if saved:
            selected = json.loads(saved[0])
        else:
            candidates = [
                json.loads(r[0])
                for r in self.db.execute(
                    'SELECT item FROM initial_candidates WHERE product=? AND component=?',
                    (item['product'], item['component']),
                )
            ]
            if len(candidates) < limit:
                return
            selected = sorted(
                candidates, key=lambda r: (r['capture_time'], r['sample_id'])
            )[:limit]
            with self.db:
                self.db.execute(
                    'INSERT INTO initial_groups VALUES(?,?,?)',
                    (
                        item['product'],
                        item['component'],
                        json.dumps(selected, ensure_ascii=False),
                    ),
                )
        group.mkdir(parents=True, exist_ok=True)
        for entry in selected:
            source = pool / (entry['image_sha256'] + '.png')
            if sha(source) != entry['image_sha256']:
                raise ValueError('Initial pool image changed')
            target = group / (
                entry['physical_component']
                + '__'
                + entry['light']
                + '__OK-'
                + entry['image_sha256']
                + '.png'
            )
            if target.exists() and sha(target) != entry['image_sha256']:
                raise ValueError('Initial OK hash conflict')
            if not target.exists():
                shutil.copy2(source, target)
        # Track exact acquisition/light identities so the same selected initial
        # sample cannot later enter inference when a raw capture is resent.
        with self.context.queue.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS manual_initial_exclusions(
                product TEXT,station TEXT,stamp TEXT,physical TEXT,light TEXT,
                PRIMARY KEY(product,station,stamp,physical,light))""")
            db.executemany(
                'INSERT OR IGNORE INTO manual_initial_exclusions VALUES(?,?,?,?,?)',
                [
                    (
                        entry['product'],
                        entry['station'],
                        entry['capture_time'],
                        entry['physical_component'],
                        entry['light'],
                    )
                    for entry in selected
                ],
            )
