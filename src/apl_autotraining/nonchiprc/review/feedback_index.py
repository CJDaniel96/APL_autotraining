"""Durable RS joins. Only changed acquisitions reopen immutable source receipts.

The current view is materialized incrementally. Explicit historical cutoffs can
rebuild the old join from cached facts without reopening the historical files.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import TAIPEI, now, read

IDENTITY = (
    'product',
    'component',
    'production_date',
    'sha256',
    'backend',
    'version',
)


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def joined(
    meta,
    state,
    predictions,
    records,
    *,
    cutoff=None,
    clock=None,
    lights=None,
    excluded=frozenset(),
    on_error=None,
):
    """The original join and conflict rules, with already decoded source facts."""
    if state.get('status') != 'COMPLETED':
        return [], False
    if cutoff is not None and seconds(state['completed_at']) > cutoff:
        return [], False
    from apl_autotraining.nonchiprc.receiving.rs_evidence import accepted, truth

    asof = min(clock, cutoff) if cutoff is not None else clock
    matches = [
        r
        for r in accepted(meta, records, asof=asof)
        if seconds(r['received_at']) <= clock
        and (cutoff is None or seconds(r['received_at']) <= cutoff)
    ]
    if not matches:
        return [], True
    if len(matches) != 1:
        raise ValueError(
            f"Conflicting RS evidence for {(meta['product'],meta['rs_station'],meta['timestamp'])}"
        )
    evidence = matches[0]
    lookup = {
        (r['component'], r['image_sha256']): r
        for r in predictions['predictions']
    }
    rows = []
    for order, image in enumerate(meta['images']):
        component = image['component']
        key = (meta['product'], component, image['sha256'])
        if lights is not None and component.rsplit('__', 1)[-1] not in lights:
            continue
        if key in excluded:
            continue
        label = truth(
            evidence,
            image['physical_component'],
            image['board'],
            meta=dict(meta, _review_image=image),
        )
        if label is None:
            continue
        prediction = lookup.get((component, image['sha256']))
        if prediction is None:
            if on_error is not None:
                on_error(
                    component,
                    image['sha256'],
                    'Confirmed image is missing original inference evidence',
                )
                continue
            raise ValueError(
                'Confirmed image is missing original inference evidence'
            )
        payload = dict(
            product=meta['product'],
            component=component,
            production_date=meta['production_date'],
            sha256=image['sha256'],
            ground_truth=label,
            label_source=evidence.get('label_source', 'RS'),
            reference_id=evidence['reference_id'],
            available_at=evidence['received_at'],
            rs_timestamp=evidence['timestamp'],
            prediction=prediction,
        )
        if evidence.get('label_mode') == 'explicit':
            payload['explicit_label'] = True
        rows.append((order, payload))
    return rows, False


class FeedbackIndex:

    def __init__(self, context):
        self.context = getattr(context, '_owner', context)
        from apl_autotraining.nonchiprc.review.rs_feedback import FeedbackLedger

        FeedbackLedger(context)
        self.stats = dict(source_reads=0, refreshed_batches=0)
        self.complete = False
        with self.db:
            self.db.executescript("""
              CREATE TABLE IF NOT EXISTS feedback_sources(batch_id TEXT PRIMARY KEY,product TEXT,
                acquired TEXT,station TEXT,capture TEXT,completed REAL,matched INTEGER,
                meta TEXT,state TEXT,predictions TEXT,records TEXT);
              CREATE INDEX IF NOT EXISTS feedback_sources_pending ON feedback_sources(product,matched,acquired,batch_id);
              CREATE TABLE IF NOT EXISTS feedback_rows(batch_id TEXT,image_order INTEGER,product TEXT,
                component TEXT,production_date TEXT,sha256 TEXT,backend TEXT,version TEXT,
                item_id TEXT,label TEXT,available TEXT,acquired TEXT,payload TEXT,
                PRIMARY KEY(batch_id,image_order));
              CREATE INDEX IF NOT EXISTS feedback_row_identity ON feedback_rows(
                product,component,production_date,sha256,backend,version,available,acquired,batch_id,image_order);
              CREATE INDEX IF NOT EXISTS feedback_row_content ON feedback_rows(product,component,sha256,label);
              CREATE TABLE IF NOT EXISTS feedback_effective(product TEXT,component TEXT,production_date TEXT,
                sha256 TEXT,backend TEXT,version TEXT,item_id TEXT,light TEXT,pending INTEGER,
                first_acquired TEXT,first_batch TEXT,first_image INTEGER,payload TEXT,
                PRIMARY KEY(product,component,production_date,sha256,backend,version));
              CREATE INDEX IF NOT EXISTS feedback_effective_pending ON feedback_effective(product,pending,light,item_id);
              CREATE INDEX IF NOT EXISTS feedback_effective_item ON feedback_effective(product,item_id);
              CREATE TABLE IF NOT EXISTS feedback_problems(batch_id TEXT,component TEXT,sha256 TEXT,product TEXT,message TEXT,
                PRIMARY KEY(batch_id,component,sha256));
              CREATE TABLE IF NOT EXISTS feedback_conflicts(product TEXT,component TEXT,sha256 TEXT,
                PRIMARY KEY(product,component,sha256));
              CREATE TABLE IF NOT EXISTS feedback_wakes(batch_id TEXT PRIMARY KEY,due REAL);
              CREATE INDEX IF NOT EXISTS feedback_wakes_due ON feedback_wakes(due,batch_id);
              CREATE TABLE IF NOT EXISTS feedback_revision(product TEXT PRIMARY KEY,value INTEGER NOT NULL);
              CREATE INDEX IF NOT EXISTS feedback_consumed_watermark ON feedback_consumed(product,applied_date);
              CREATE INDEX IF NOT EXISTS feedback_deferred_watermark ON feedback_deferred(product,applied_date);
            """)
            for table in ['feedback_consumed', 'feedback_deferred']:
                self.db.executescript(f"""
                  CREATE TRIGGER IF NOT EXISTS index_{table}_insert AFTER INSERT ON {table}
                    BEGIN UPDATE feedback_effective SET pending=0
                      WHERE product=new.product AND item_id=new.item_id; END;
                  CREATE TRIGGER IF NOT EXISTS index_{table}_delete AFTER DELETE ON {table}
                    BEGIN UPDATE feedback_effective SET pending=1
                      WHERE product=old.product AND item_id=old.item_id
                      AND NOT EXISTS(SELECT 1 FROM feedback_consumed c WHERE c.product=old.product AND c.item_id=old.item_id)
                      AND NOT EXISTS(SELECT 1 FROM feedback_deferred d WHERE d.product=old.product AND d.item_id=old.item_id); END;
                """)
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='feedback_index_v1'"
            ).fetchone():
                self.db.execute(
                    'INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM batches'
                )
                self.db.execute(
                    "INSERT INTO metadata VALUES('feedback_index_v1','1')"
                )
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='explicit_rs_v1'"
            ).fetchone():
                self.db.execute(
                    'INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM batches'
                )
                self.db.execute(
                    "INSERT INTO metadata VALUES('explicit_rs_v1','1')"
                )
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='rs_fusion_v1'"
            ).fetchone():
                # Revisit only cached, unmatched acquisitions with >=2 Bak
                # records. No full-history source/model scan and no repeated
                # polling of ambiguous records after this one-time migration.
                self.db.execute("""INSERT OR IGNORE INTO feedback_changes
                    SELECT f.batch_id FROM feedback_sources f WHERE f.matched=0 AND
                    (SELECT count(*) FROM rs_records r WHERE r.product=f.product
                     AND json_extract(r.payload,'$.station')=f.station
                     AND json_extract(r.payload,'$.timestamp')=f.capture
                     AND json_extract(r.payload,'$.rs_adapter')='bak')>=2""")
                self.db.execute(
                    "INSERT INTO metadata VALUES('rs_fusion_v1','1')"
                )
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='rs_partial_direct_v2'"
            ).fetchone():
                # An old matched=1 may represent only the first physical block.
                # Rejoin only cached acquisitions with multiple Bak records,
                # once; retain consumption identities and event-driven wakes.
                self.db.execute("""INSERT OR IGNORE INTO feedback_changes
                    SELECT f.batch_id FROM feedback_sources f WHERE
                    (SELECT count(*) FROM rs_records r WHERE r.product=f.product
                     AND json_extract(r.payload,'$.station')=f.station
                     AND json_extract(r.payload,'$.timestamp')=f.capture
                     AND json_extract(r.payload,'$.rs_adapter')='bak')>=2""")
                self.db.execute(
                    "INSERT INTO metadata VALUES('rs_partial_direct_v2','1')"
                )
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='rs_explicit_rows_v3'"
            ).fetchone():
                # Reuse already indexed facts once, including a lone shifted
                # fragment. Consumed sample identities and all model state stay
                # intact; later RS arrivals use the existing event triggers.
                self.db.execute("""INSERT OR IGNORE INTO feedback_changes
                    SELECT f.batch_id FROM feedback_sources f WHERE f.matched>=0 AND
                    (f.matched<>1 OR coalesce(json_array_length(f.meta,'$.images'),0)>
                     (SELECT count(*) FROM feedback_rows b WHERE b.batch_id=f.batch_id)) AND EXISTS
                    (SELECT 1 FROM rs_records r WHERE r.product=f.product
                     AND json_extract(r.payload,'$.station')=f.station
                     AND json_extract(r.payload,'$.timestamp')=f.capture
                     AND json_extract(r.payload,'$.rs_adapter')='bak')""")
                self.db.execute(
                    "INSERT INTO metadata VALUES('rs_explicit_rows_v3','1')"
                )
        self.cutoff = now()

    @property
    def db(self):
        return self.context.queue.connect()

    def _read(self, path, default=None):
        self.stats['source_reads'] += 1
        return read(path, default)

    def _replace_effective(self, keys):
        for key in keys:
            condition = ' AND '.join(name + '=?' for name in IDENTITY)
            winner = self.db.execute(
                'SELECT payload,item_id FROM feedback_rows WHERE '
                + condition
                + ' ORDER BY available,acquired,batch_id,image_order LIMIT 1',
                key,
            ).fetchone()
            if winner is None:
                self.db.execute(
                    'DELETE FROM feedback_effective WHERE ' + condition, key
                )
                continue
            first = self.db.execute(
                'SELECT acquired,batch_id,image_order FROM feedback_rows WHERE '
                + condition
                + ' ORDER BY acquired,batch_id,image_order LIMIT 1',
                key,
            ).fetchone()
            pending = not (
                self.db.execute(
                    'SELECT 1 FROM feedback_consumed WHERE product=? AND item_id=?',
                    (key[0], winner[1]),
                ).fetchone()
                or self.db.execute(
                    'SELECT 1 FROM feedback_deferred WHERE product=? AND item_id=?',
                    (key[0], winner[1]),
                ).fetchone()
            )
            self.db.execute(
                'INSERT OR REPLACE INTO feedback_effective VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (
                    *key,
                    winner[1],
                    key[1].rsplit('__', 1)[-1],
                    int(pending),
                    *first,
                    winner[0],
                ),
            )
        for product, component, sha in {(k[0], k[1], k[3]) for k in keys}:
            values = self.db.execute(
                'SELECT DISTINCT label FROM feedback_rows WHERE product=? AND component=? AND sha256=?',
                (product, component, sha),
            ).fetchall()
            if len(values) > 1:
                self.db.execute(
                    'INSERT OR IGNORE INTO feedback_conflicts VALUES(?,?,?)',
                    (product, component, sha),
                )
            else:
                self.db.execute(
                    'DELETE FROM feedback_conflicts WHERE product=? AND component=? AND sha256=?',
                    (product, component, sha),
                )

    def _refresh(self, batch_id, asof):
        oldkeys = {
            tuple(r)
            for r in self.db.execute(
                'SELECT DISTINCT '
                + ','.join(IDENTITY)
                + ' FROM feedback_rows WHERE batch_id=?',
                (batch_id,),
            )
        }
        old = self.db.execute(
            'SELECT product FROM feedback_sources WHERE batch_id=?', (batch_id,)
        ).fetchone()
        for table in ['feedback_rows', 'feedback_problems', 'feedback_wakes']:
            self.db.execute(
                'DELETE FROM ' + table + ' WHERE batch_id=?', (batch_id,)
            )
        source = self.db.execute(
            'SELECT product,acquired,manifest FROM batches WHERE batch_id=?',
            (batch_id,),
        ).fetchone()
        newkeys = set()
        products = {old[0]} if old else set()
        if source is None:
            self.db.execute(
                'DELETE FROM feedback_sources WHERE batch_id=?', (batch_id,)
            )
        else:
            meta = self._read(Path(source[2]))
            state = self._read(
                self.context.state / 'jobs' / (batch_id + '.json'), {}
            )
            if meta is None:
                raise ValueError(
                    'Missing immutable batch manifest: ' + batch_id
                )
            products.add(meta['product'])
            records = [
                json.loads(row[0])
                for row in self.db.execute(
                    """SELECT payload FROM rs_records WHERE product=?
                AND json_extract(payload,'$.station')=? AND json_extract(payload,'$.timestamp')=? ORDER BY rowid""",
                    (meta['product'], meta['rs_station'], meta['timestamp']),
                )
            ]
            from apl_autotraining.nonchiprc.receiving.rs_evidence import (
                accepted,
            )

            acquisition_count = self.db.execute(
                'SELECT count(*) FROM batches WHERE product=? AND acquired=?',
                (meta['product'], meta['timestamp']),
            ).fetchone()[0]
            if acquisition_count > 1:
                meta['_rs_fusion_allowed'] = False
            snapshot = Path(source[2]).parent / 'source.xml'
            all_records = records
            # Prepare XML identity once; store source records so historical
            # cutoffs can resolve using only evidence available at that time.
            accepted(meta, all_records, snapshot)
            completed = (
                seconds(state['completed_at'])
                if state.get('status') == 'COMPLETED'
                else None
            )
            eligible = accepted(meta, all_records, snapshot, asof=asof)
            matched = (
                len(eligible)
                if completed is not None and completed <= asof
                else -1
            )
            predictions = None
            rows = []
            try:
                if matched == 1:
                    predictions = self._read(
                        self.context.root / 'results' / (batch_id + '.json')
                    )

                    def problem(component, sha, message):
                        self.db.execute(
                            'INSERT OR REPLACE INTO feedback_problems VALUES(?,?,?,?,?)',
                            (
                                batch_id,
                                component,
                                sha,
                                meta['product'],
                                message,
                            ),
                        )

                    rows, _ = joined(
                        meta,
                        state,
                        predictions,
                        records,
                        cutoff=asof,
                        clock=asof,
                        on_error=problem,
                    )
                elif matched > 1:
                    raise ValueError(
                        f"Conflicting RS evidence for {(meta['product'],meta['rs_station'],meta['timestamp'])}"
                    )
            except (KeyError, TypeError, ValueError) as exc:
                self.db.execute(
                    'INSERT OR REPLACE INTO feedback_problems VALUES(?,?,?,?,?)',
                    (batch_id, '', '', meta['product'], str(exc)),
                )
            self.db.execute(
                'INSERT OR REPLACE INTO feedback_sources VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (
                    batch_id,
                    meta['product'],
                    source[1],
                    meta['rs_station'],
                    meta['timestamp'],
                    completed,
                    matched,
                    json.dumps(meta, ensure_ascii=False),
                    json.dumps(state, ensure_ascii=False),
                    json.dumps(predictions, ensure_ascii=False)
                    if predictions is not None
                    else None,
                    json.dumps(records, ensure_ascii=False),
                ),
            )
            future = [
                seconds(r['received_at'])
                for r in records
                if seconds(r['received_at']) > asof
            ]
            if completed is not None and completed > asof:
                future.append(completed)
            if future:
                self.db.execute(
                    'INSERT OR REPLACE INTO feedback_wakes VALUES(?,?)',
                    (batch_id, min(future)),
                )
            for order, row in rows:
                prediction = row['prediction']
                key = tuple(
                    row[k]
                    for k in [
                        'product',
                        'component',
                        'production_date',
                        'sha256',
                    ]
                ) + (prediction['backend'], prediction['model_version'])
                # Both date policies are derived later; item identity ignores review_date.
                row['review_date'] = (
                    datetime.strptime(row['rs_timestamp'], '%Y%m%d%H%M%S')
                    .date()
                    .isoformat()
                )
                row['review_date_source'] = 'rs_timestamp'
                from apl_autotraining.nonchiprc.review.rs_feedback import (
                    item_id,
                )

                self.db.execute(
                    'INSERT INTO feedback_rows VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (
                        batch_id,
                        order,
                        *key,
                        item_id(row),
                        row['ground_truth'],
                        row['available_at'],
                        source[1],
                        json.dumps(row, ensure_ascii=False),
                    ),
                )
                newkeys.add(key)
        self._replace_effective(oldkeys | newkeys)
        for product in products:
            self.db.execute(
                'INSERT INTO feedback_revision VALUES(?,1) ON CONFLICT(product) DO UPDATE SET value=value+1',
                (product,),
            )
        self.stats['refreshed_batches'] += 1

    def sync(self, *, limit=None, budget=None):
        self.cutoff = now()
        asof = seconds(self.cutoff)
        started = time.monotonic()
        count = 0
        with self.db:
            self.db.execute(
                'INSERT OR IGNORE INTO feedback_changes SELECT batch_id FROM feedback_wakes WHERE due<=?',
                (asof,),
            )
            self.db.execute('DELETE FROM feedback_wakes WHERE due<=?', (asof,))
        while limit is None or count < limit:
            row = self.db.execute(
                'SELECT batch_id FROM feedback_changes ORDER BY batch_id LIMIT 1'
            ).fetchone()
            if row is None:
                self.complete = True
                return True
            with self.db:
                self._refresh(row[0], asof)
                self.db.execute(
                    'DELETE FROM feedback_changes WHERE batch_id=?', (row[0],)
                )
            count += 1
            if budget is not None and time.monotonic() - started >= budget:
                break
        self.complete = not bool(
            self.db.execute('SELECT 1 FROM feedback_changes LIMIT 1').fetchone()
        )
        return self.complete

    def products(self):
        return [
            row[0]
            for row in self.db.execute(
                'SELECT product FROM feedback_revision ORDER BY product'
            )
        ]

    def _policy(self, context):
        from apl_autotraining.nonchiprc.inference.light_policy import selected
        from apl_autotraining.nonchiprc.review.fixed_holdout import (
            excluded_keys,
        )

        return selected(context.settings), excluded_keys(context.production())

    def _convert(self, row, context):
        source = context.settings.get('review_date_source', 'received_at')
        row['review_date_source'] = source
        row['review_date'] = (
            datetime.strptime(row['rs_timestamp'], '%Y%m%d%H%M%S')
            .date()
            .isoformat()
            if source == 'rs_timestamp'
            else row['available_at'][:10]
        )
        return row

    def _problems(self, context, lights, excluded):
        for component, sha, message in self.db.execute(
            'SELECT component,sha256,message FROM feedback_problems WHERE product=?',
            (context.product,),
        ):
            if not component or (
                component.rsplit('__', 1)[-1] in lights
                and (context.product, component, sha) not in excluded
            ):
                raise ValueError(message)
        for product, component, sha in self.db.execute(
            'SELECT product,component,sha256 FROM feedback_conflicts WHERE product=?',
            (context.product,),
        ):
            if (
                component.rsplit('__', 1)[-1] in lights
                and (product, component, sha) not in excluded
            ):
                raise ValueError(
                    'Same component/image content has conflicting confirmed labels'
                )

    def rows(self, context, *, pending_only=False):
        if not context.settings['rs_unlisted_components_are_ok']:
            # The original NG-only mode discards OK before conflict and identity
            # deduplication. Rebuild from indexed source facts to retain that order.
            labels, _ = self._cached_confirmed(context, self.cutoff)
            if pending_only:
                from apl_autotraining.nonchiprc.review.rs_feedback import (
                    item_id,
                )

                acknowledged = {
                    row[0]
                    for row in self.db.execute(
                        """
                    SELECT item_id FROM feedback_consumed WHERE product=? UNION
                    SELECT item_id FROM feedback_deferred WHERE product=?""",
                        (context.product, context.product),
                    )
                }
                labels = [
                    row for row in labels if item_id(row) not in acknowledged
                ]
            return labels
        lights, excluded = self._policy(context)
        self._problems(context, lights, excluded)
        query = (
            'SELECT payload FROM feedback_effective WHERE product=? AND light IN ('
            + ','.join('?' for _ in lights)
            + ')'
        )
        if pending_only:
            query += ' AND pending=1'
        query += ' ORDER BY first_acquired,first_batch,first_image'
        output = []
        for (payload,) in self.db.execute(query, (context.product, *lights)):
            row = json.loads(payload)
            if (row['product'], row['component'], row['sha256']) in excluded:
                continue
            from apl_autotraining.nonchiprc.receiving.rs_evidence import (
                include_ok,
            )

            if not include_ok(row, context.settings):
                continue
            output.append(self._convert(row, context))
        return output

    def preview(self, context):
        if not self.complete:
            raise ValueError(
                'RS index initialization is incomplete; no partial update plan allowed'
            )
        from apl_autotraining.nonchiprc.review.rs_feedback import build_plan

        fresh = self.rows(context, pending_only=True)
        if not fresh:
            return None
        watermark = self.db.execute(
            """SELECT max(value) FROM (
            SELECT max(applied_date) value FROM feedback_consumed WHERE product=? UNION ALL
            SELECT max(applied_date) value FROM feedback_deferred WHERE product=?)""",
            (context.product, context.product),
        ).fetchone()[0]
        consumed = (
            {'index_watermark': dict(applied_date=watermark)}
            if watermark
            else {}
        )
        return build_plan(
            context.product, fresh, [], consumed, cutoff=self.cutoff
        )

    def snapshot(self, context):
        if not self.complete:
            raise ValueError(
                'RS index initialization is incomplete; no partial update snapshot allowed'
            )
        labels = self.rows(context)
        pending = [
            row[0]
            for row in self.db.execute(
                """SELECT batch_id FROM feedback_sources
            WHERE product=? AND matched=0 ORDER BY acquired,batch_id""",
                (context.product,),
            )
        ]
        return labels, pending

    def confirmed(self, context, cutoff=None):
        self.sync()
        if cutoff == self.cutoff:
            return self.snapshot(context)
        # Explicit old cutoffs retain the exact old time filtering and ordering.
        return self._cached_confirmed(context, cutoff)

    def _cached_confirmed(self, context, cutoff):
        lights, excluded = self._policy(context)
        clock = datetime.now(TAIPEI).timestamp()
        boundary = seconds(cutoff) if cutoff else None
        pending = []
        used = {}
        unique = {}
        for bid, meta, state, predictions, records in self.db.execute(
            """SELECT batch_id,meta,state,predictions,records
                FROM feedback_sources WHERE product=? ORDER BY acquired,batch_id""",
            (context.product,),
        ):
            meta, state, records = (
                json.loads(meta),
                json.loads(state),
                json.loads(records),
            )
            predictions = json.loads(predictions) if predictions else None
            eligible = [
                r
                for r in records
                if seconds(r['received_at']) <= clock
                and (boundary is None or seconds(r['received_at']) <= boundary)
            ]
            if (
                state.get('status') == 'COMPLETED'
                and (
                    boundary is None
                    or seconds(state['completed_at']) <= boundary
                )
                and len(eligible) == 1
                and predictions is None
            ):
                predictions = self._read(
                    self.context.root / 'results' / (bid + '.json')
                )
            rows, waiting = joined(
                meta,
                state,
                predictions,
                records,
                cutoff=boundary,
                clock=clock,
                lights=lights,
                excluded=excluded,
            )
            if waiting:
                pending.append(bid)
            for order, row in rows:
                from apl_autotraining.nonchiprc.receiving.rs_evidence import (
                    include_ok,
                )

                if not include_ok(row, context.settings):
                    continue
                row = self._convert(row, context)
                key = (row['product'], row['component'], row['sha256'])
                if key in used and used[key] != row['ground_truth']:
                    raise ValueError(
                        'Same component/image content has conflicting confirmed labels'
                    )
                used[key] = row['ground_truth']
                key = tuple(
                    row[k]
                    for k in [
                        'product',
                        'component',
                        'production_date',
                        'sha256',
                    ]
                ) + (
                    row['prediction']['backend'],
                    row['prediction']['model_version'],
                )
                if (
                    key not in unique
                    or row['available_at'] < unique[key]['available_at']
                ):
                    unique[key] = row
        return list(unique.values()), pending


def for_context(context):
    owner = getattr(context, '_owner', context)
    if not hasattr(owner, '_feedback_index'):
        owner._feedback_index = FeedbackIndex(owner)
    return owner._feedback_index
