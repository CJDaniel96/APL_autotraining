"""Re-score received history with one current published model snapshot.

No image staging, queue writes, RS imports, sampling, calibration or delivery.
Only evaluation reports and temporary model hard links are written. The launcher
does not sync/change an engine already serving 10/20/25.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import sys
import time
import traceback
import uuid
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def read(path):
    from apl_autotraining.storage.storage_io import read as shared_read

    value = shared_read(Path(path))
    if not isinstance(value, dict):
        raise ValueError('Missing/invalid JSON: ' + str(path))
    return value


def dump(path, value):
    from apl_autotraining.nonchiprc.deployment.common import atomic

    atomic(Path(path), value)


def readonly(root):
    path = root / 'runtime/state/work_queue.sqlite3'
    if not path.is_file():
        raise FileNotFoundError('Received AOI/RS index not found: ' + str(path))
    connection = sqlite3.connect(
        path.as_uri() + '?mode=ro', uri=True, timeout=10
    )
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA query_only=ON')
    return connection


def clean_pins(folder):
    """Remove only this tool's exact hard-link names, never source artifacts."""
    folder = Path(folder).resolve()
    weights = folder / 'w'
    removed = 0
    if weights.is_dir() and not weights.is_symlink():
        for path in weights.iterdir():
            if (
                re.fullmatch(r'[a-f0-9]{20}\.(bicov|pt)', path.name)
                and path.parent.resolve() == weights
            ):
                if not path.is_symlink():
                    path.unlink(missing_ok=True)
                    removed += 1
    return removed


def recover_old_evaluations(reports):
    from apl_autotraining.nonchiprc.deployment.common import (
        LockBusy,
        now,
        singleton,
    )

    if not reports.is_dir():
        return
    for receipt in reports.glob('*/evaluation.json'):
        try:
            state = read(receipt)
            if state.get('tool') != 'current_model_evaluation' or state.get(
                'status'
            ) not in ('RUNNING', 'INTERRUPTED', 'CLEANUP_PENDING'):
                continue
            with singleton(receipt.parent / 'evaluation.lock'):
                removed = clean_pins(receipt.parent)
                state.update(
                    status='INTERRUPTED',
                    recovered_at=now(),
                    recovered_model_links=removed,
                )
                dump(receipt, state)
        except LockBusy:
            continue  # Another live 32 owns this evaluation, not a stale PID guess.
        except (OSError, ValueError) as exc:
            print(
                '[32] Previous evaluation cleanup deferred: ' + str(exc),
                flush=True,
            )


def acquisition_key(meta):
    return (
        meta['product'],
        meta.get('rs_station', ''),
        meta['timestamp'],
        meta.get('delivery_id', ''),
    )


def collect(root, product, start, end, views, grouping, limit=None):
    from apl_autotraining.nonchiprc.receiving.line_adapter import (
        NoViewReferences,
        load,
    )
    from apl_autotraining.nonchiprc.review.offline_txt_results import (
        skipped_deliveries,
    )
    from apl_autotraining.nonchiprc.review.offline_xml_rs_report import (
        batch_rows,
    )

    adapter = load(read(root / 'config/deployment.json'))
    panels, issues, evidence = [], [], defaultdict(list)
    with closing(readonly(root)) as connection:
        connection.execute(
            'BEGIN'
        )  # Close before GPU work; never keep a long WAL reader.
        batches = batch_rows(connection, product, start, end)
        for batch in batches:
            try:
                meta = read(
                    root
                    / 'runtime/batches'
                    / batch['batch_id']
                    / 'manifest.json'
                )
                if (
                    meta['batch_id'] != batch['batch_id']
                    or meta['product'] != product
                ):
                    raise ValueError('Batch/manifest identity mismatch')
                meta['_saved_xml'] = str(
                    root / 'runtime/batches' / batch['batch_id'] / 'source.xml'
                )
                meta['_batch_folder'] = str(
                    root / 'runtime/batches' / batch['batch_id']
                )
                panels.append(meta)
            except (OSError, KeyError, ValueError) as exc:
                issues.append(
                    dict(
                        product=product,
                        production_date=batch['acquired'][:8],
                        batch_id=batch['batch_id'],
                        reason='INVALID_ACQUISITION',
                        detail=str(exc),
                    )
                )
        for row, _payload, meta in skipped_deliveries(
            connection, product, start, end
        ):
            value = copy.deepcopy(meta)
            value.setdefault(
                'batch_id',
                'skip_' + hashlib.sha256(row['path'].encode()).hexdigest()[:20],
            )
            panels.append(value)
        query = """SELECT payload FROM rs_records WHERE product=?
          AND json_extract(payload,'$.timestamp')>=? AND json_extract(payload,'$.timestamp')<=?"""
        for item in connection.execute(
            query,
            (
                product,
                start.replace('-', '') + '000000',
                end.replace('-', '') + '235959',
            ),
        ):
            rs = json.loads(item['payload'])
            evidence[(rs['station'], rs['timestamp'])].append(rs)
    panels.sort(key=lambda m: (m.get('timestamp', ''), m.get('batch_id', '')))
    # Report evaluation must use the same unique-acquisition requirement as
    # collection and feedback. Count the full received cohort before a panel
    # limit, including unmodeled deliveries, so a sample cannot hide ambiguity.
    acquisition_counts = defaultdict(int)
    for candidate in panels:
        acquisition_counts[
            (
                candidate.get('product'),
                candidate.get(
                    'rs_station',
                    re.sub(r'-[TB]$', '', candidate.get('station', '')),
                ),
                candidate.get('timestamp'),
            )
        ] += 1
    if limit is not None:
        panels = panels[:limit]
    seen, entries = {}, []
    for meta in panels:
        meta.setdefault(
            'rs_station', re.sub(r'-[TB]$', '', meta.get('station', ''))
        )
        if (
            acquisition_counts[
                (meta.get('product'), meta['rs_station'], meta.get('timestamp'))
            ]
            > 1
        ):
            meta['_rs_fusion_allowed'] = False
        key = acquisition_key(meta)
        if key in seen:
            issues.append(
                dict(
                    product=product,
                    production_date=meta.get('production_date', ''),
                    batch_id=meta['batch_id'],
                    reason='DUPLICATE_ACQUISITION',
                    detail=str(key),
                )
            )
            seen[key]['_ambiguous'] = True
            continue
        seen[key] = meta
        if 'rs_station' not in meta:
            meta['rs_station'] = re.sub(r'-[TB]$', '', meta.get('station', ''))
        from apl_autotraining.nonchiprc.receiving.rs_evidence import accepted

        matches = accepted(
            meta,
            evidence.get((meta['rs_station'], meta['timestamp']), []),
            meta.get('_saved_xml'),
        )
        if len(matches) == 1:
            meta['_rs'] = matches[0]
        meta['_rs_status'] = (
            'RS_CONFLICT'
            if len(matches) > 1
            else 'NO_RS'
            if not matches
            else ''
        )
        original = Path(meta.get('xml', ''))
        saved = Path(meta.get('_saved_xml', ''))
        xml = saved if saved.is_file() else original
        try:
            if not xml.is_file():
                raise FileNotFoundError(
                    'Neither received nor original acquisition XML exists'
                )
            try:
                parsed = adapter.parse_panel(xml, product, views, grouping)
            except NoViewReferences as exc:
                parsed = exc.meta
                issues.append(
                    dict(
                        product=product,
                        production_date=meta.get('production_date', ''),
                        batch_id=meta['batch_id'],
                        reason='NO_SELECTED_VIEW',
                        detail=','.join(views),
                    )
                )
            if parsed is None or parsed['product'] != product:
                raise ValueError(
                    'Acquisition XML belongs to a different product'
                )
            for field in ('timestamp', 'delivery_id'):
                if meta.get(field) and parsed.get(field) != meta[field]:
                    raise ValueError('Acquisition identity changed: ' + field)
            meta['_parsed'] = parsed
            old = {
                r.get('original_name'): r
                for r in (
                    *meta.get('images', []),
                    *meta.get('skipped_images', []),
                )
                if isinstance(r, dict)
            }
            current = []
            for index, image in enumerate(parsed.get('images', [])):
                image = dict(image)
                known = old.get(image['original_name'], {})
                candidates = []
                if meta.get('_batch_folder') and known.get('snapshot_relative'):
                    historical = (
                        Path(meta['_batch_folder']) / known['snapshot_relative']
                    ).resolve()
                    if not historical.is_relative_to(root / 'runtime/batches'):
                        raise ValueError(
                            'Historical image escapes received batch storage'
                        )
                    candidates.append(historical)
                if known.get('source'):
                    candidates.append(Path(known['source']))
                if meta.get('xml'):
                    candidates.append(
                        Path(meta['xml']).parent / image['original_name']
                    )
                if original.is_file():
                    candidates.append(Path(image['source']))
                image.update(
                    _candidates=list(
                        dict.fromkeys(str(p.resolve()) for p in candidates)
                    ),
                    _expected_sha=known.get('sha256', ''),
                    _index=index,
                )
                current.append(image)
            meta['_images'] = current
            entries.append(meta)
        except Exception as exc:
            # Report one unscorable XML; never turn a parser failure into a good prediction.
            issues.append(
                dict(
                    product=product,
                    production_date=meta.get('production_date', ''),
                    batch_id=meta['batch_id'],
                    reason='INVALID_ACQUISITION',
                    detail=f'{type(exc).__name__}: {exc}',
                )
            )
    return entries, issues, evidence


def product_config(root, settings, product):
    from apl_autotraining.nonchiprc.deployment.common import inside

    entry = settings.get('products', {}).get(product, {})
    if entry.get('production_config'):
        return inside(root, root / entry['production_config'])
    return root / (
        'config/production_ks.json'
        if product == settings['product']
        else f'config/products/{product}.json'
    )


def snapshot_models(root, settings, product, components, folder):
    """Optimistic atomic reads + zero-payload hard links, no publication lock."""
    from apl_autotraining.nonchiprc.deployment.common import now
    from apl_autotraining.nonchiprc.inference.light_policy import effective
    from apl_autotraining.nonchiprc.inference.production_config import (
        load_production_config,
    )
    from apl_autotraining.nonchiprc.registry.production_registry import (
        identity_dict,
        registry_read_snapshot,
        resolve_component_version,
    )

    config = product_config(root, settings, product)
    records, failures = {}, {}

    def unavailable(reason):
        missing = {c: reason for c in components}
        provenance = dict(
            captured_at=now(),
            source_config=str(config),
            models={},
            unavailable=missing,
            backbone=settings['backbone'],
            publication_locked=False,
        )
        dump(folder / 'models.json', provenance)
        return {}, missing, provenance

    if not config.is_file():
        return unavailable('NO_MODEL: product has no published configuration')
    production = effective(
        load_production_config(config, workspace_root=root), settings
    )
    registry = production.registry_path
    if not registry.is_file():
        return unavailable('NO_MODEL: no published model registry')
    content = registry.read_bytes()
    data = json.loads(content.decode('utf-8-sig'))
    snapshot = copy.deepcopy(data)
    snapshot['models'] = {}
    weights = folder / 'w'
    weights.mkdir()
    original_paths = {}
    for key, unit in data.get('models', {}).items():
        identity = unit.get('identity', {})
        component = identity.get('component')
        if (
            identity.get('product') != product
            or component not in components
            or not unit.get('active_version')
        ):
            continue
        version = next(
            (
                v
                for v in unit.get('versions', [])
                if v['version_id'] == unit['active_version']
            ),
            None,
        )
        if version is None:
            failures[component] = (
                'NO_MODEL: published active version is missing'
            )
            continue
        source = (registry.parent / version['model_path']).resolve()
        if not source.is_relative_to(registry.parent.resolve()):
            raise ValueError('Registered artifact escapes its model root')
        if source.suffix.lower() not in ('.bicov', '.pt'):
            failures[component] = 'UNSUPPORTED_BACKEND: ' + str(
                unit.get('backend')
            )
            continue
        name = (
            hashlib.sha256(
                (key + '\0' + version['version_id']).encode()
            ).hexdigest()[:20]
            + source.suffix.lower()
        )
        target = weights / name
        try:
            info = source.stat()
            os.link(
                source, target
            )  # No model byte copy; a live old payload survives cleanup.
            linked = target.stat()
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (
                linked.st_dev,
                linked.st_ino,
                linked.st_size,
                linked.st_mtime_ns,
            ):
                raise ValueError(
                    'Artifact changed while establishing evaluation reference'
                )
        except FileNotFoundError:
            failures[component] = 'NO_MODEL_FILE: ' + str(source)
            continue
        except OSError as exc:
            raise RuntimeError(
                'Cannot protect current model with a hard link. Keep reports on the model NTFS volume; '
                'no copy fallback is used. ' + str(source)
            ) from exc
        item = copy.deepcopy(unit)
        selected = copy.deepcopy(version)
        selected['model_path'] = target.relative_to(folder).as_posix()
        item.update(versions=[selected], candidate_version=None)
        snapshot['models'][key] = item
        original_paths[(component, unit['backend'], version['version_id'])] = (
            str(source)
        )
    # Metadata is small and independent; no writes to the published registry/config.
    saved_registry = folder / 'model_registry.json'
    dump(saved_registry, snapshot)
    with registry_read_snapshot(saved_registry):
        for component in sorted(components):
            try:
                backend, artifact, version = resolve_component_version(
                    saved_registry,
                    identity_dict(product, component),
                    role='active',
                    preferred_backend=production.backend_for(component),
                )
                records[component] = dict(
                    backend=backend,
                    artifact=str(artifact),
                    version=version,
                    original_artifact=original_paths[
                        (component, backend, version['version_id'])
                    ],
                )
                failures.pop(component, None)
            except (KeyError, ValueError, RuntimeError, OSError) as exc:
                failures[component] = 'NO_MODEL: ' + str(exc)
    provenance = dict(
        captured_at=now(),
        source_config=str(config),
        source_registry=str(registry),
        source_registry_sha256=hashlib.sha256(content).hexdigest(),
        selected_views=settings.get('view', 'side'),
        backbone=str(production.backbone),
        models={
            c: {k: v for k, v in r.items() if k != 'artifact'}
            for c, r in records.items()
        },
        unavailable=failures,
        protection='temporary NTFS hard links; zero copied model/image payload',
        publication_locked=False,
    )
    dump(folder / 'models.json', provenance)
    return records, failures, provenance


def existing_image(image):
    expected = image['_expected_sha']
    from apl_autotraining.nonchiprc.deployment.common import sha

    changed = []
    for text in image['_candidates']:
        path = Path(text)
        if not path.is_file():
            continue
        info = path.stat()
        checksum = sha(path)
        if expected and checksum != expected:
            changed.append(str(path))
            continue
        return path, checksum, (info.st_size, info.st_mtime_ns, info.st_ino)
    if changed:
        raise ValueError('IMAGE_CHANGED: ' + '; '.join(changed))
    raise FileNotFoundError('MISSING_IMAGE: ' + image['original_name'])


class Scorer:
    """Use the same extractor, artifact runtimes and score methods as inference.py."""

    def __init__(self, settings, backbone):
        self.settings, self.backbone = settings, backbone
        self.extractor = None
        from apl_autotraining.nonchiprc.inference.model_cache import (
            DetectorCache,
        )
        # Evaluation should not duplicate a production service's entire 8GB RAM cache.
        options = settings.get('evaluation_runtime') or {}
        self.cache = DetectorCache(
            int(options.get('detector_cache_mb', 256)) * 1024**2,
            reserve_bytes=int(settings.get('system_memory_reserve_mb', 4096))
            * 1024**2,
        )

    def score(self, paths, route):
        backend, version = route['backend'], route['version']
        threshold = version.get('deployment_threshold')
        if backend == 'patchcore':
            from apl_autotraining.nonchiprc.inference.patchcore_runtime import (
                PatchCoreRuntime,
            )

            if threshold is None:
                raise ValueError(
                    'NO_THRESHOLD: PatchCore deployment threshold missing'
                )
            threshold = float(threshold)
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError(
                    'NO_THRESHOLD: PatchCore deployment threshold must be finite and positive'
                )
            runtime = PatchCoreRuntime(
                Path(route['artifact']),
                device=self.settings.get('device', 'auto'),
                trust=True,
            )
            scores = [float(runtime.predict(path).score) for path in paths]
            if any(not math.isfinite(score) for score in scores):
                raise ValueError('Non-finite PatchCore prediction score')
            return [
                (s, float(threshold), 'NG' if s >= float(threshold) else 'OK')
                for s in scores
            ]
        if backend not in ('subspacead', 'bicov_v2_3'):
            raise ValueError('UNSUPPORTED_BACKEND: ' + backend)
        import numpy as np
        from PIL import Image

        from apl_autotraining.nonchiprc.models.subspacead.core.extractor import (
            FeatureExtractor,
        )

        if self.extractor is None:
            self.extractor = FeatureExtractor(str(self.backbone))
        model = self.cache.get(Path(route['artifact']))
        config = model.preprocessing
        field = version.get('score_field', 'decision_score')
        if (
            model.manifest.get('training_backend') == 'subspacead'
            and field != 'global_ratio'
        ):
            raise ValueError('SubspaceAD-only artifact requires global_ratio')
        threshold = (
            model.decision_threshold if threshold is None else float(threshold)
        )
        if threshold is None or not math.isfinite(threshold):
            raise ValueError('NO_THRESHOLD: no finite published threshold')
        layers = [
            int(v.strip())
            for v in str(config['layers']).split(',')
            if v.strip()
        ]
        from apl_autotraining.nonchiprc.inference.inference_options import (
            options,
        )

        stop = options(self.settings)['stop_at_last_feature_layer']
        result = []
        for start in range(0, len(paths), int(self.settings['batch_size'])):
            images = []
            try:
                for path in paths[
                    start : start + int(self.settings['batch_size'])
                ]:
                    with Image.open(path) as opened:
                        images.append(opened.convert('RGB'))
                tokens, _, _ = self.extractor.extract_tokens(
                    images,
                    int(config['image_res']),
                    layers,
                    str(config['agg_method']),
                    config.get('grouped_layers') or [],
                    bool(config.get('docrop', False)),
                    use_clahe=bool(config.get('use_clahe', False)),
                    dino_saliency_layer=int(
                        config.get('dino_saliency_layer', 6)
                    ),
                    return_saliency=False,
                    stop_at_last_feature_layer=field == 'global_ratio' and stop,
                )
                tokens = np.asarray(tokens, dtype=np.float32)
                maps, scores = model.global_maps_and_scores(tokens)
                for token, global_map, global_score in zip(
                    tokens, maps, scores
                ):
                    if field == 'global_ratio':
                        score = float(model.global_ratio(global_score))
                    elif field == 'decision_score':
                        scored, _ = model.score(
                            token,
                            global_map,
                            global_score,
                            map_version='v2.3',
                            decision_threshold=threshold,
                        )
                        score = float(scored['decision_score'])
                    else:
                        raise ValueError(
                            'Unsupported registered score field: ' + str(field)
                        )
                    if not math.isfinite(score):
                        raise ValueError('Non-finite prediction score')
                    result.append(
                        (score, threshold, 'NG' if score >= threshold else 'OK')
                    )
            finally:
                for image in images:
                    image.close()
        if len(result) != len(paths):
            raise ValueError('Incomplete model predictions')
        return result


def evaluate_panels(panels, routes, failures, scorer, views, unlisted_ok):
    from apl_autotraining.nonchiprc.deployment.common import now

    details, images, unmatched = [], [], []
    last_progress = 0
    for number, meta in enumerate(panels, 1):
        base = dict(
            product=meta['product'],
            production_date=meta['production_date'],
            batch_id=meta['batch_id'],
            station=meta['rs_station'],
            capture_time=meta['timestamp'],
            carrier=meta.get('delivery_id', ''),
            xml=meta.get('xml', ''),
            input_format='current_model',
            selected_views=','.join(views),
        )
        grouped = defaultdict(list)
        for image in meta['_images']:
            grouped[image['component']].append(image)
        predictions = defaultdict(list)
        for component, rows in sorted(grouped.items()):
            route = routes.get(component)
            work = []
            for image in rows:
                row = dict(
                    **base,
                    component=component,
                    board=str(image['board']),
                    physical_component=image['physical_component'],
                    view=component.rsplit('__', 1)[-1],
                    filename=image['original_name'],
                    source='',
                    sha256='',
                    score='',
                    threshold='',
                    decision='',
                    model_version=route['version']['version_id']
                    if route
                    else '',
                    backend=route['backend'] if route else '',
                    status='PENDING',
                    detail='',
                )
                images.append(row)
                predictions[(row['board'], row['physical_component'])].append(
                    row
                )
                if meta.get('_ambiguous'):
                    row.update(
                        status='AMBIGUOUS_ACQUISITION',
                        detail='Duplicate acquisition excluded',
                    )
                elif route is None:
                    row.update(
                        status='NO_MODEL',
                        detail=failures.get(
                            component, 'No current published model'
                        ),
                    )
                else:
                    try:
                        path, checksum, stamp = existing_image(image)
                        row.update(source=str(path), sha256=checksum)
                        work.append((row, path, stamp))
                    except (OSError, ValueError) as exc:
                        row.update(
                            status='MISSING_OR_CHANGED_IMAGE', detail=str(exc)
                        )
            if work:
                try:
                    scored = scorer.score([p for _, p, _ in work], route)
                    for (row, path, stamp), (score, threshold, decision) in zip(
                        work, scored
                    ):
                        info = path.stat()
                        if (
                            info.st_size,
                            info.st_mtime_ns,
                            info.st_ino,
                        ) != stamp:
                            raise ValueError(
                                'Image changed during evaluation: ' + str(path)
                            )
                        row.update(
                            score=score,
                            threshold=threshold,
                            decision=decision,
                            status='SCORED',
                        )
                except (OSError, ValueError, RuntimeError) as exc:
                    if 'out of memory' in str(exc).lower():
                        raise
                    for row, _, _ in work:
                        row.update(
                            score='',
                            threshold='',
                            decision='',
                            status='INFERENCE_ERROR',
                            detail=str(exc),
                        )
        missing = {
            (str(v['board']), v['physical_component']): v
            for v in meta['_parsed'].get('missing_views', [])
        }
        for key in sorted(set(predictions) | set(missing)):
            rows = predictions.get(key, [])
            good = [r for r in rows if r['status'] == 'SCORED']
            complete = (
                len(good) == len(rows)
                and bool(rows)
                and set(views) <= {r['view'] for r in good}
                and key not in missing
            )
            coverage = (
                'MODEL' if complete else 'PARTIAL' if good else 'NO_PREDICTION'
            )
            decision = (
                ('NG' if any(r['decision'] == 'NG' for r in good) else 'OK')
                if complete
                else ''
            )
            from apl_autotraining.nonchiprc.receiving.rs_evidence import (
                truth as rs_truth,
            )

            truth = (
                (
                    rs_truth(
                        meta['_rs'],
                        key[1],
                        key[0],
                        unlisted_ok=unlisted_ok,
                        meta=meta,
                    )
                    or ''
                )
                if '_rs' in meta
                else ''
            )
            problem = meta['_rs_status'] or (
                'RS_UNLISTED_UNKNOWN' if not truth else ''
            )
            comparison = (
                'NOT_EVALUATED'
                if not complete
                else problem
                or (
                    'CORRECT'
                    if decision == truth
                    else 'OVERKILL'
                    if truth == 'OK'
                    else 'UNDERKILL'
                )
            )
            reason = '; '.join(
                sorted(
                    {
                        r['status'] + ': ' + r['detail']
                        for r in rows
                        if r['status'] != 'SCORED'
                    }
                )
            )
            if key in missing:
                reason = (
                    reason
                    + '; MISSING_VIEW: '
                    + ','.join(missing[key]['views'])
                ).strip('; ')
            row = dict(
                **base,
                board=key[0],
                component=key[1],
                ai_result=decision,
                rs_result=truth,
                comparison=comparison,
                image_count=len(good),
                coverage=coverage,
                coverage_reason=reason,
                models='; '.join(sorted({r['model_version'] for r in good})),
                scores='; '.join(str(r['score']) for r in good),
                thresholds='; '.join(str(r['threshold']) for r in good),
                light_results='; '.join(
                    f"{r['view']}:{r['decision']}" for r in good
                ),
                rs_record_id=meta.get('_rs', {}).get('record_id', ''),
                output='; '.join(r['source'] for r in rows),
            )
            details.append(row)
            if not complete or problem:
                unmatched.append(
                    dict(
                        **base,
                        board=key[0],
                        component=key[1],
                        reason=reason or problem,
                        detail='Excluded from primary metrics',
                    )
                )
        if (
            number == 1
            or number == len(panels)
            or time.monotonic() - last_progress >= 10
        ):
            print(
                f'[32] {now()} 已重測 {number}/{len(panels)} 板、{len(images)} 張影像',
                flush=True,
            )
            last_progress = time.monotonic()
    return details, images, unmatched


def reports(folder, meta, details, images, unmatched, provenance):
    from apl_autotraining.nonchiprc.review.offline_xml_rs_report import (
        DETAIL_FIELDS,
        SUMMARY_FIELDS,
        UNMATCHED_FIELDS,
        summaries,
        write_csv,
        write_html,
    )

    summary = summaries(details, unmatched)
    write_csv(folder / 'details.csv', DETAIL_FIELDS, details)
    write_csv(folder / 'unmatched.csv', UNMATCHED_FIELDS, unmatched)
    write_csv(folder / 'summary.csv', SUMMARY_FIELDS, summary)
    image_fields = (
        list(images[0])
        if images
        else ['product', 'component', 'filename', 'status', 'detail']
    )
    write_csv(folder / 'images.csv', image_fields, images)
    dump(folder / 'summary.json', dict(meta=meta, summary=summary))
    write_html(folder / 'report.html', meta, summary, details, unmatched)
    path = folder / 'report.html'
    document = path.read_text(encoding='utf-8')
    document = document.replace(
        'AOI XML／TXT × RS 對照', '目前模型 × 歷史資料重測'
    )
    message = (
        '這是目前模型重新推論，不是 31 的歷史實收結果。日期依拍攝時間；只統計有唯一 RS、模型與所選光源完整的元件。'
        '未配對、缺模型、缺光源、缺檔、錯誤另列，不當作 OK。歷史影像可能已參與訓練或校準，此結果不代表未知資料表現。'
        '模型讀取時間：'
        + str(provenance.get('captured_at', '沒有可用模型'))
        + '。'
        f"本日期範圍 RS 已知 NG：{meta.get('known_ng_in_rs', 0)} 筆；已評估 {meta.get('evaluated_ng', 0)} 筆；未能評估 {meta.get('ng_not_evaluated', 0)} 筆。"
        '測試範圍：'
        + (
            '僅小範圍驗證，並非完整日期'
            if meta.get('panel_limit')
            else '指定日期的已收件資料'
        )
        + '。'
    )
    document = re.sub(
        r'<div class="note">.*?</div>',
        '<div class="note">' + html.escape(message) + '</div>',
        document,
        count=1,
        flags=re.S,
    )
    document = document.replace(
        '<a href="summary.csv">',
        '<a href="images.csv">逐影像分數 CSV</a><a href="models.json">使用模型與門檻</a><a href="summary.csv">',
        1,
    )
    document = document.replace(
        '<label>結果<select id="status">',
        '<label>人工標籤<select id="truth"><option value="ALL">全部</option><option value="NG">只看 NG</option><option value="OK">只看 OK</option></select></label><label>結果<select id="status">',
    )
    document = document.replace(
        "'RS_UNLISTED_UNKNOWN']);", "'RS_UNLISTED_UNKNOWN','NOT_EVALUATED']);"
    )
    document = document.replace(
        '&&(!q||r.component.toLowerCase()',
        "&&(byId('truth').value==='ALL'||r.rs_result===byId('truth').value)&&(!q||r.component.toLowerCase()",
    )
    document = document.replace(
        "['product','date','status','coverage','component']",
        "['product','date','status','coverage','component','truth']",
    )
    path.write_text(document, encoding='utf-8')
    return summary


def run(root, product, start, end, limit=None):
    from apl_autotraining.nonchiprc.deployment.common import now, singleton
    from apl_autotraining.nonchiprc.inference.light_policy import selected

    settings = read(root / 'config/deployment.json')
    views = selected(settings)
    reports_root = root / 'reports/current_model_evaluation'
    recover_old_evaluations(reports_root)
    folder = reports_root / (
        now().replace('-', '').replace(':', '').replace('T', '_')[:15]
        + '_'
        + uuid.uuid4().hex[:6]
    )
    folder.mkdir(parents=True, exist_ok=False)
    print('[32] 本次報表／錯誤紀錄：' + str(folder), flush=True)
    receipt = dict(
        tool='current_model_evaluation',
        status='RUNNING',
        started_at=now(),
        root=str(root),
        product=product,
        from_date=start,
        to_date=end,
        panel_limit=limit,
        copied_images=0,
        copied_model_payload_bytes=0,
        production_state_writes=False,
        evaluator_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    )
    path = folder / 'evaluation.json'
    with singleton(folder / 'evaluation.lock'):
        dump(path, receipt)
        try:
            print(
                '[32] 整理指定期間已收件資料與 RS；影像直接讀取，不建立副本。',
                flush=True,
            )
            panels, issues, evidence = collect(
                root,
                product,
                start,
                end,
                views,
                settings.get('grouping', 'shared'),
                limit,
            )
            if not panels and not issues:
                raise ValueError(
                    'No received acquisitions in the selected product/date range'
                )
            components = {
                image['component']
                for panel in panels
                for image in panel['_images']
            }
            routes, failures, provenance = snapshot_models(
                root, settings, product, components, folder
            )
            print(
                f'[32] 已固定 {len(routes)} 個現役模型供本次評估；沒有鎖住 25 更新／發布。',
                flush=True,
            )
            os.environ.update(
                KS_GPU_POLICY=settings.get('background_update', {}).get(
                    'gpu_policy', 'concurrent'
                ),
                KS_WORKLOAD_ROLE='background',
                KS_GPU_SCHEDULER_DIR=str(root / 'runtime/gpu_scheduler'),
                KS_UPDATE_DEADLINE='0',
            )
            scorer = Scorer(
                settings, provenance.get('backbone', settings['backbone'])
            )
            details, images, unmatched = evaluate_panels(
                panels,
                routes,
                failures,
                scorer,
                views,
                settings.get('rs_unlisted_components_are_ok', False),
            )
            unmatched.extend(issues)
            represented = {
                (
                    m['rs_station'],
                    m['timestamp'],
                    r['physical_component'],
                    str(r['board']),
                )
                for m in panels
                for r in m['_images']
            }
            if limit is None:
                for (station, timestamp), matches in evidence.items():
                    if len(matches) != 1:
                        continue
                    for component, board in matches[0].get('ng', []):
                        if (
                            station,
                            timestamp,
                            str(component),
                            str(board),
                        ) not in represented:
                            unmatched.append(
                                dict(
                                    product=product,
                                    production_date=f'{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}',
                                    batch_id='',
                                    board=str(board),
                                    component=str(component),
                                    reason='NG_WITHOUT_SELECTED_IMAGE',
                                    detail='RS contains NG but no matching selected-light acquisition image is indexed',
                                )
                            )
            receipt.update(
                finished_at=now(),
                model_captured_at=provenance.get('captured_at'),
                batch_count=len(panels),
                detail_count=len(details),
                image_count=len(images),
                scored_images=sum(r['status'] == 'SCORED' for r in images),
                unmatched_count=len(unmatched),
                input_format='current_model',
                generated_at=now(),
                note='Historical images re-scored with current published versions; no feedback or machine delivery.',
            )
            known_ng = {
                (station, timestamp, str(component), str(board))
                for (station, timestamp), matches in evidence.items()
                if len(matches) == 1
                for component, board in matches[0].get('ng', [])
            }
            evaluated_ng = {
                (r['station'], r['capture_time'], r['component'], r['board'])
                for r in details
                if r['rs_result'] == 'NG' and r['coverage'] == 'MODEL'
            }
            receipt.update(
                known_ng_in_rs=len(known_ng),
                evaluated_ng=len(evaluated_ng),
                ng_not_evaluated=len(known_ng - evaluated_ng),
            )
            summary = reports(
                folder, receipt, details, images, unmatched, provenance
            )
            receipt.update(
                status='COMPLETED',
                overall=next(
                    (
                        r
                        for r in summary
                        if r['product'] == 'ALL'
                        and r['production_date'] == 'ALL'
                    ),
                    None,
                ),
                report=str(folder / 'report.html'),
            )
        except BaseException as exc:
            receipt.update(
                status='INTERRUPTED'
                if isinstance(exc, KeyboardInterrupt)
                else 'FAILED',
                finished_at=now(),
                error=f'{type(exc).__name__}: {exc}',
            )
            (folder / 'error.log').write_text(
                traceback.format_exc(), encoding='utf-8'
            )
            raise
        finally:
            try:
                receipt['released_model_links'] = clean_pins(folder)
            except OSError as exc:
                receipt['cleanup_error'] = str(exc)
                receipt['status'] = 'CLEANUP_PENDING'
            dump(path, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--product')
    parser.add_argument('--from-date', dest='start')
    parser.add_argument('--to-date', dest='end')
    parser.add_argument('--limit-panels', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        from apl_autotraining.nonchiprc.deployment.common import component_name
        from apl_autotraining.nonchiprc.review.offline_xml_rs_report import (
            available,
            date_arg,
        )

        if args.interactive:
            with closing(readonly(root)) as conn:
                products, days = available(conn)
            if not products or not days:
                raise ValueError('No received products/dates available')
            print('產品：' + '、'.join(products))
            print(
                '日期：' + ', '.join(f'{d[:4]}-{d[4:6]}-{d[6:8]}' for d in days)
            )
            default = products[0] if len(products) == 1 else ''
            args.product = (
                input(
                    f'產品編號（Enter = {default or "請指定一個產品"}）：'
                ).strip()
                or default
            )
            args.start = input('起始日期 YYYY-MM-DD：').strip()
            args.end = (
                input(f'結束日期 YYYY-MM-DD（Enter = {args.start}）：').strip()
                or args.start
            )
        if not args.product or not args.start or not args.end:
            raise ValueError('Specify one product, --from-date and --to-date')
        args.product = component_name(args.product)
        start, end = date_arg(args.start), date_arg(args.end)
        if (
            start > end
            or args.limit_panels is not None
            and args.limit_panels < 1
        ):
            raise ValueError('Invalid date range or test limit')
        result = run(root, args.product, start, end, args.limit_panels)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 0
    except KeyboardInterrupt:
        print(
            '[32] 評估已中止；正式模型、RS 及機台結果未變更。', file=sys.stderr
        )
        return 130
    except Exception as exc:
        print('[32] 評估失敗：' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
