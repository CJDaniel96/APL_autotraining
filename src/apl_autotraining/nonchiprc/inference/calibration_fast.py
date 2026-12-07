"""Original-batch SubspaceAD calibration with bounded CPU/GPU overlap."""

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from apl_autotraining.nonchiprc.inference.calibration_features import (
    FeatureStore,
    batch_key,
    fingerprint,
)
from apl_autotraining.nonchiprc.inference.calibration_options import options


def eligible(jobs):
    valid = [
        job
        for job in jobs
        if not job.error
        and job.model_path is not None
        and job.version is not None
    ]
    return bool(valid) and all(
        job.backend == 'subspacead'
        and job.version.get('score_field') == 'global_ratio'
        for job in valid
    )


class Batches:

    def __init__(self, extractor, config, jobs, hashes, args, store, identity):
        self.extractor, self.config, self.jobs, self.hashes = (
            extractor,
            config,
            jobs,
            hashes,
        )
        self.args, self.store, self.identity = args, store, identity
        self.settings = options(args.calibration_runtime)
        self.overlap = (
            self.settings['cpu_gpu_overlap']
            and hasattr(extractor, 'processor')
            and not config.get('use_clahe', False)
        )
        self.cancelled = threading.Event()
        self.slots = threading.Semaphore(1)
        self.ready = queue.Queue(maxsize=1)
        self.thread = None
        self.proxy = None
        self.stats = dict(
            batches=0,
            cache_hits=0,
            dino_batches=0,
            max_ahead=0,
            wait_seconds=0.0,
            dino_seconds=0.0,
            prepare_seconds=0.0,
        )
        if self.overlap:
            from apl_autotraining.nonchiprc.inference.inference_pipeline import (
                ProcessorProxy,
            )

            self.proxy = ProcessorProxy(extractor.processor)
            extractor.processor = self.proxy
            self.thread = threading.Thread(
                target=self.work, name='ks-calibration-dino', daemon=True
            )
            try:
                self.thread.start()
            except BaseException:
                extractor.processor = self.proxy.real
                raise

    def prepare(self, batch):
        started = time.perf_counter()
        images = []
        try:
            for job in batch:
                with Image.open(job.path) as source:
                    images.append(source.convert('RGB'))
            inputs = kwargs = None
            if self.overlap:
                res = int(self.config['image_res'])
                crop = bool(self.config.get('docrop', False))
                resize = int(res / 0.875) if crop else res
                kwargs = dict(
                    return_tensors='pt',
                    do_resize=True,
                    size={'height': resize, 'width': resize},
                    do_center_crop=crop,
                    crop_size={'height': res, 'width': res},
                )
                inputs = self.proxy.real(images=images, **kwargs)
            self.stats['prepare_seconds'] += time.perf_counter() - started
            return dict(images=images, inputs=inputs, kwargs=kwargs)
        except BaseException:
            self.close_images(images)
            raise

    @staticmethod
    def close_images(images):
        for image in images:
            image.close()

    def keys(self, batch):
        from hashlib import sha256

        for job in batch:
            path = str(job.path)
            if path not in self.hashes:
                self.hashes[path] = sha256(Path(path).read_bytes()).hexdigest()
            if self.store.db is not None:
                # Cache hits must not hide an image changed since review hashing.
                actual = sha256(Path(path).read_bytes()).hexdigest()
                if actual != self.hashes[path]:
                    raise ValueError(
                        'Confirmed review image changed after hashing: ' + path
                    )
        return (
            batch_key(self.identity, self.config, batch, self.hashes)
            if self.store.db is not None
            else None
        )

    def extract(self, key, prepared):
        try:
            if self.overlap:
                self.proxy.local.prepared = prepared
            config = self.config
            started = time.perf_counter()
            tokens, _, _ = self.extractor.extract_tokens(
                prepared['images'],
                int(config['image_res']),
                [
                    int(x.strip())
                    for x in str(config['layers']).split(',')
                    if x.strip()
                ],
                str(config['agg_method']),
                config.get('grouped_layers') or [],
                bool(config.get('docrop', False)),
                use_clahe=bool(config.get('use_clahe', False)),
                dino_saliency_layer=int(config.get('dino_saliency_layer', 6)),
                return_saliency=not self.settings['tokens_only'],
            )
            tokens = np.asarray(tokens, dtype=np.float32)
            self.stats['dino_seconds'] += time.perf_counter() - started
            self.stats['dino_batches'] += 1
            # Candidate writes do not get evicted by an active-pass miss before
            # the matching candidate batches have a chance to be read.
            if getattr(self.args, 'model_role', 'auto') != 'active':
                self.store.put(key, tokens)
            return tokens
        finally:
            if self.overlap:
                del self.proxy.local.prepared
            self.close_images(prepared['images'])

    def run_one(self, batch):
        key = self.keys(batch)
        tokens = self.store.get(key, count=len(batch))
        if tokens is not None:
            self.stats['cache_hits'] += 1
            return tokens
        return self.extract(key, self.prepare(batch))

    def work(self):
        pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='ks-calibration-prepare'
        )
        pending = prepared = None
        try:
            count = (
                len(self.jobs) + self.args.batch_size - 1
            ) // self.args.batch_size
            for index in range(count):
                while not self.cancelled.is_set():
                    if self.slots.acquire(timeout=0.1):
                        break
                if self.cancelled.is_set():
                    break
                batch = self.jobs[
                    index
                    * self.args.batch_size : (index + 1)
                    * self.args.batch_size
                ]
                try:
                    key = self.keys(batch)
                    tokens = self.store.get(key, count=len(batch))
                    if tokens is not None:
                        if pending is not None:
                            prepared = pending.result()
                            self.close_images(prepared['images'])
                            pending = None
                            prepared = None
                        self.stats['cache_hits'] += 1
                    else:
                        prepared = (
                            pending.result()
                            if pending is not None
                            else self.prepare(batch)
                        )
                        pending = None
                        # Prepare the next original batch while this one runs DINO.
                        if index + 1 < count:
                            following = self.jobs[
                                (index + 1)
                                * self.args.batch_size : (index + 2)
                                * self.args.batch_size
                            ]
                            pending = pool.submit(self.prepare, following)
                        tokens = self.extract(key, prepared)
                        prepared = None
                    self.ready.put((batch, tokens, None))
                except Exception as exc:
                    if prepared is not None:
                        self.close_images(prepared['images'])
                        prepared = None
                    if pending is not None:
                        try:
                            self.close_images(pending.result()['images'])
                        except Exception:
                            pass
                        pending = None
                    self.ready.put((batch, None, exc))
                self.stats['max_ahead'] = 1
        except BaseException as exc:
            while not self.cancelled.is_set():
                try:
                    self.ready.put((None, None, exc), timeout=0.1)
                    break
                except queue.Full:
                    pass
        finally:
            if prepared is not None:
                self.close_images(prepared['images'])
            pool.shutdown(wait=True, cancel_futures=True)
            if pending is not None and not pending.cancelled():
                try:
                    self.close_images(pending.result()['images'])
                except BaseException:
                    pass

    def __iter__(self):
        for start in range(0, len(self.jobs), self.args.batch_size):
            batch = self.jobs[start : start + self.args.batch_size]
            started = time.perf_counter()
            if self.overlap:
                actual, tokens, error = self.ready.get()
                self.slots.release()
                if actual is None and error is not None:
                    raise error
                if actual != batch:
                    raise RuntimeError('Calibration batch order changed')
            else:
                try:
                    tokens = self.run_one(batch)
                    error = None
                except Exception as exc:
                    tokens = None
                    error = exc
            self.last_wait_seconds = time.perf_counter() - started
            self.stats['wait_seconds'] += self.last_wait_seconds
            self.stats['batches'] += 1
            yield batch, tokens, error

    def close(self):
        self.cancelled.set()
        if self.thread is not None:
            # Drain a ready result so a worker completing during cancellation
            # can exit; only one extracted batch may be ahead of the scorer.
            while self.thread.is_alive():
                try:
                    self.ready.get(timeout=0.1)
                except queue.Empty:
                    pass
                self.thread.join(timeout=0.1)
            self.extractor.processor = self.proxy.real


def score_jobs(jobs, hashes, args, api):
    settings = options(args.calibration_runtime)
    invalid = [
        job
        for job in jobs
        if job.error or job.model_path is None or job.version is None
    ]
    rows = (
        api['_score_jobs_reference'](invalid, hashes, args) if invalid else []
    )
    groups = {}
    for job in jobs:
        if job.error or job.model_path is None or job.version is None:
            continue
        groups.setdefault(
            (str(job.model_path), str(job.version['version_id'])), []
        ).append(job)
    extractor = getattr(args, 'shared_extractor', None)
    if extractor is None:
        extractor = api['FeatureExtractor'](str(args.backbone))
        args.shared_extractor = extractor
    cache_root = getattr(
        args,
        'feature_cache_root',
        Path(args.output).parent / 'cache/calibration_tokens',
    )
    store = FeatureStore(
        cache_root,
        int(settings['feature_cache_mb'] * 1024**2),
        min_free_bytes=int(settings['min_free_disk_mb'] * 1024**2),
    )
    identity = None
    cache_disabled_reason = ''
    if store.db is not None:
        try:
            identity = fingerprint(
                extractor, args.backbone, tokens_only=settings['tokens_only']
            )
            json.dumps(identity, sort_keys=True)
        except Exception as exc:
            store.close()
            cache_disabled_reason = f'{type(exc).__name__}: {exc}'
    stats = dict(
        enabled=True,
        groups=len(groups),
        images=0,
        subspace_only=True,
        overlap_groups=0,
        dino_batches=0,
        cached_batches=0,
        wait_seconds=0.0,
        scoring_seconds=0.0,
        dino_seconds=0.0,
        prepare_seconds=0.0,
    )
    stats['feature_cache_disabled_reason'] = cache_disabled_reason
    started = time.perf_counter()
    progress_at = started
    try:
        for (model_path, version_id), group in sorted(groups.items()):
            model = api['BiCovDeploymentModel'](Path(model_path))
            version = group[0].version
            threshold = version.get('deployment_threshold')
            threshold_source = version.get('deployment_threshold_source') or ''
            pipeline = Batches(
                extractor,
                model.preprocessing,
                group,
                hashes,
                args,
                store,
                identity,
            )
            stats['overlap_groups'] += int(pipeline.overlap)
            try:
                for batch, tokens, error in pipeline:
                    try:
                        if error is not None:
                            raise error
                        mark = time.perf_counter()
                        global_maps, global_scores = (
                            model.global_maps_and_scores(tokens)
                        )
                        # Attribute foreground feature wait plus PCA time. With
                        # overlap, DINO work already hidden by the prior scorer
                        # is reported separately in calibration_runtime_stats.
                        elapsed = (
                            pipeline.last_wait_seconds
                            + time.perf_counter()
                            - mark
                        ) / len(batch)
                        if len(global_scores) != len(batch):
                            raise ValueError(
                                'Incomplete global calibration scores'
                            )
                        for job, global_score in zip(batch, global_scores):
                            # Exactly the original global_ratio formula.
                            score = model.global_ratio(global_score)
                            rows.append(
                                dict(
                                    timestamp=api['now_text'](),
                                    run_id=args.run_id,
                                    confirm_label=job.label,
                                    **job.identity,
                                    backend=job.backend,
                                    routing_key=api['identity_key'](
                                        job.identity, job.backend
                                    ),
                                    model_version=version_id,
                                    model_sha256=version.get(
                                        'model_sha256', ''
                                    ),
                                    file=job.path.name,
                                    image_path=str(job.path),
                                    image_sha256=hashes[str(job.path)],
                                    score=score,
                                    threshold=''
                                    if threshold is None
                                    else float(threshold),
                                    threshold_source=threshold_source,
                                    prediction=''
                                    if threshold is None
                                    else (
                                        'NG'
                                        if score >= float(threshold)
                                        else 'OK'
                                    ),
                                    model_path=str(Path(model_path)),
                                    infer_time_s=elapsed,
                                    error='',
                                )
                            )
                            stats['images'] += 1
                        stats['scoring_seconds'] += time.perf_counter() - mark
                    except Exception as error:
                        for job in batch:
                            rows.append(
                                dict(
                                    timestamp=api['now_text'](),
                                    run_id=args.run_id,
                                    confirm_label=job.label,
                                    **job.identity,
                                    backend=job.backend,
                                    routing_key=api['identity_key'](
                                        job.identity, job.backend
                                    ),
                                    model_version=version_id,
                                    model_sha256=version.get(
                                        'model_sha256', ''
                                    ),
                                    file=job.path.name,
                                    image_path=str(job.path),
                                    image_sha256=hashes.get(str(job.path), ''),
                                    model_path=str(Path(model_path)),
                                    error=f'scoring_failed:{type(error).__name__}:{error}',
                                )
                            )
                    if time.perf_counter() - progress_at >= 10:
                        api['emit_progress'](
                            '計算校準分數',
                            completed=len(rows),
                            total=len(jobs),
                            scope=args.run_id,
                            unit='張',
                            detail='SubspaceAD專用打分；原批次與順序',
                        )
                        progress_at = time.perf_counter()
            finally:
                pipeline.close()
                stats['dino_batches'] += pipeline.stats['dino_batches']
                stats['cached_batches'] += pipeline.stats['cache_hits']
                stats['wait_seconds'] += pipeline.stats['wait_seconds']
                stats['dino_seconds'] += pipeline.stats['dino_seconds']
                stats['prepare_seconds'] += pipeline.stats['prepare_seconds']
        return rows
    finally:
        store.close()
        stats.update(
            feature_cache=dict(store.stats),
            elapsed_seconds=time.perf_counter() - started,
        )
        args.calibration_runtime_stats = stats
        totals = getattr(args, 'calibration_runtime_totals', None)
        if totals is None:
            totals = dict(
                scoring_calls=0,
                **{
                    key: 0
                    for key, value in stats.items()
                    if type(value) in {int, float}
                },
                feature_cache={key: 0 for key in store.stats},
            )
            args.calibration_runtime_totals = totals
        totals['scoring_calls'] += 1
        for key, value in stats.items():
            if type(value) in {int, float}:
                totals[key] += value
        for key, value in store.stats.items():
            totals['feature_cache'][key] += value
