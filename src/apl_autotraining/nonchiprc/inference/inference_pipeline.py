"""Bounded overlap within one XML, retaining original feature batches and math.

The main thread alone scores/writes/samples. One worker owns DINO, and one
worker prepares the next original batch on CPU. No task survives an XML.
Unsupported routes use the existing serial path for the entire XML.
"""

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

_STATE = ContextVar('inference_xml_pipeline', default=None)


def fingerprint(config):
    keys = (
        'image_res',
        'layers',
        'agg_method',
        'grouped_layers',
        'docrop',
        'use_clahe',
        'dino_saliency_layer',
    )
    return json.dumps({key: config.get(key) for key in keys}, sort_keys=True)


def pipeline_scope(function):
    @wraps(function)
    def call(*args, **kwargs):
        if _STATE.get() is not None:
            raise RuntimeError('Nested XML inference pipeline')
        token = _STATE.set({'pipeline': None, 'report': {'enabled': False}})
        try:
            return function(*args, **kwargs)
        finally:
            try:
                finish_xml(abort=True)
            finally:
                _STATE.reset(token)

    return call


class ProcessorProxy:
    """Feed the original extractor the exact inputs prepared on CPU earlier."""

    def __init__(self, real):
        self.real = real
        self.local = threading.local()

    def __call__(self, *args, **kwargs):
        prepared = getattr(self.local, 'prepared', None)
        if prepared is None:
            return self.real(*args, **kwargs)
        if args or set(kwargs) != {'images', *prepared['kwargs']}:
            raise RuntimeError('Unexpected extractor preprocessing arguments')
        if [id(x) for x in kwargs['images']] != [
            id(x) for x in prepared['images']
        ]:
            raise RuntimeError('Prefetched image identity mismatch')
        if {k: v for k, v in kwargs.items() if k != 'images'} != prepared[
            'kwargs'
        ]:
            raise RuntimeError('Prefetched preprocessing parameters changed')
        return prepared['inputs']

    def __getattr__(self, name):
        return getattr(self.real, name)


def plan_tasks(plan, args, production):
    from apl_autotraining.nonchiprc.inference.inference import list_images
    from apl_autotraining.nonchiprc.registry.production_registry import (
        identity_dict,
        read_bicov_manifest,
        resolve_version,
    )

    if args.batch_size < 1:
        raise ValueError('batch_size must be positive')
    tasks = []
    for route in plan:
        if route['backend'] != 'subspacead' or route['model_role'] != 'active':
            return [], 'serial fallback: backend or shadow route'
        path, version = resolve_version(
            production.registry_path,
            identity_dict(route['product'], route['component']),
            route['backend'],
            role=route['model_role'],
        )
        config = read_bicov_manifest(path)['preprocessing']
        if version.get('score_field') != 'global_ratio' or config.get(
            'use_clahe', False
        ):
            return [], 'serial fallback: score mode or CLAHE preprocessing'
        images = list_images(Path(route['input']), recursive=True)
        for offset in range(0, len(images), args.batch_size):
            tasks.append(
                dict(
                    product=route['product'],
                    component=route['component'],
                    model=str(path.resolve()),
                    version=version['version_id'],
                    config=config,
                    paths=images[offset : offset + args.batch_size],
                )
            )
    return tasks, ''


class Pipeline:

    def __init__(
        self, tasks, extractor, *, stop_at_last_feature_layer=True, max_ahead=1
    ):
        self.tasks = tasks
        self.extractor = extractor
        self.stop_at_last_feature_layer = stop_at_last_feature_layer
        self.proxy = ProcessorProxy(extractor.processor)
        self.futures = {i: Future() for i in range(len(tasks))}
        self.cancelled = threading.Event()
        self.slots = threading.Semaphore(max_ahead)
        self.consumed = self.completed = self.prepared = self.max_ahead = 0
        self.error = None
        self.closed = False
        self.started = time.perf_counter()
        self.wait_seconds = 0.0
        self.thread = threading.Thread(
            target=self.work, name='ks-dino-pipeline', daemon=True
        )
        extractor.processor = self.proxy
        try:
            self.thread.start()
        except BaseException:
            extractor.processor = self.proxy.real
            raise

    @staticmethod
    def close_images(prepared):
        if prepared is not None:
            for image in prepared['images']:
                image.close()

    def prepare(self, index):
        from PIL import Image

        images = []
        try:
            task = self.tasks[index]
            for path in task['paths']:
                with Image.open(path) as opened:
                    images.append(opened.convert('RGB'))
            config = task['config']
            res = int(config['image_res'])
            crop = bool(config.get('docrop', False))
            resize = int(res / 0.875) if crop else res
            kwargs = dict(
                return_tensors='pt',
                do_resize=True,
                size={'height': resize, 'width': resize},
                do_center_crop=crop,
                crop_size={'height': res, 'width': res},
            )
            inputs = self.proxy.real(images=images, **kwargs)
            self.prepared += 1
            return dict(images=images, inputs=inputs, kwargs=kwargs)
        except BaseException:
            self.close_images({'images': images})
            raise

    def before_task(self, index):
        pass

    def features_ready(self, _index, _tokens):
        return {}

    def consumed_task(self, index):
        pass

    def work(self):
        pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='ks-image-prepare'
        )
        pending = prepared = None
        try:
            if self.tasks:
                pending = pool.submit(self.prepare, 0)
            for index, task in enumerate(self.tasks):
                while not self.cancelled.is_set():
                    if self.slots.acquire(timeout=0.1):
                        break
                if self.cancelled.is_set():
                    break
                self.before_task(index)
                prepared = pending.result()
                pending = (
                    pool.submit(self.prepare, index + 1)
                    if index + 1 < len(self.tasks)
                    else None
                )
                config = task['config']
                self.proxy.local.prepared = prepared
                try:
                    # Original extractor retains its no_grad and cooperative GPU lease.
                    tokens, grid, mask = self.extractor.extract_tokens(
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
                        dino_saliency_layer=int(
                            config.get('dino_saliency_layer', 6)
                        ),
                        return_saliency=False,
                        stop_at_last_feature_layer=self.stop_at_last_feature_layer,
                    )
                finally:
                    del self.proxy.local.prepared
                self.completed += 1
                self.max_ahead = max(
                    self.max_ahead, self.completed - self.consumed
                )
                payload = dict(
                    images=prepared['images'],
                    tokens=tokens,
                    grid=grid,
                    mask=mask,
                )
                payload.update(self.features_ready(index, tokens))
                self.futures[index].set_result(payload)
                prepared = (
                    None  # Ownership passes to the main inference thread.
                )
        except BaseException as error:
            self.error = error
            self.cancelled.set()
            for future in list(self.futures.values()):
                if not future.done():
                    future.set_exception(error)
        finally:
            self.close_images(prepared)
            if pending is not None:
                pending.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            if pending is not None and not pending.cancelled():
                try:
                    self.close_images(pending.result())
                except BaseException:
                    pass

    def take(self, args, paths, config):
        index = self.consumed
        if index >= len(self.tasks):
            raise RuntimeError('Unexpected extra feature request')
        task = self.tasks[index]
        if (
            [str(Path(p).resolve()) for p in paths]
            != [str(p) for p in task['paths']]
            or args.product != task['product']
            or args.component != task['component']
            or str(Path(args.model).resolve()) != task['model']
            or args.model_version != task['version']
            or fingerprint(config) != fingerprint(task['config'])
        ):
            raise RuntimeError(
                'Prefetch product/component/model/version/config/order mismatch'
            )
        started = time.perf_counter()
        result = self.futures[index].result()
        self.wait_seconds += time.perf_counter() - started
        del self.futures[index]
        self.consumed += 1
        self.slots.release()
        self.consumed_task(index)
        return result

    def close(self, abort=False):
        if self.closed:
            return
        incomplete = self.consumed != len(self.tasks)
        if abort or incomplete:
            self.cancelled.set()
        # Drain CPU and GPU work before releasing the XML/version/GPU ownership.
        self.thread.join()
        self.extractor.processor = self.proxy.real
        for future in self.futures.values():
            if future.done() and future.exception() is None:
                self.close_images(future.result())
        self.futures.clear()
        self.closed = True
        if not abort:
            if self.error is not None:
                raise self.error
            if incomplete:
                raise RuntimeError(
                    'Unconsumed prefetched batches at XML boundary'
                )
        return dict(
            enabled=True,
            tasks=len(self.tasks),
            consumed=self.consumed,
            max_feature_batches_ahead=self.max_ahead,
            extra_cpu_prepare_batches_limit=1,
            consumer_wait_seconds=self.wait_seconds,
            drained=True,
            aborted=abort,
            elapsed_seconds=time.perf_counter() - self.started,
        )


class ScoredPipeline(Pipeline):
    """Bounded per-XML model loading and one CPU scorer; main thread owns IO."""

    def __init__(
        self, tasks, extractor, cache, *, stop_at_last_feature_layer=True
    ):
        self.tasks = tasks
        self.cache = cache
        self.model_lock = threading.RLock()
        self.models = {}
        self.models_by_path = {}
        self.model_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='ks-model-prefetch'
        )
        self.score_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='ks-cpu-score'
        )
        self.scored_batches = 0
        try:
            super().__init__(
                tasks,
                extractor,
                stop_at_last_feature_layer=stop_at_last_feature_layer,
                max_ahead=2,
            )
        except BaseException:
            self.score_pool.shutdown(wait=True, cancel_futures=True)
            self.model_pool.shutdown(wait=True, cancel_futures=True)
            raise

    def model_future(self, index):
        with self.model_lock:
            # Only current/next model batches are submitted. Consumed references
            # are released, so a large XML cannot pin its entire model library.
            for selected in range(index, min(index + 2, len(self.tasks))):
                if selected in self.models:
                    continue
                path = self.tasks[selected]['model']
                if path not in self.models_by_path:
                    self.models_by_path[path] = self.model_pool.submit(
                        self.cache.get, path
                    )
                self.models[selected] = self.models_by_path[path]
            return self.models[index]

    def before_task(self, index):
        self.model_future(index)

    def detector(self, path, product, component, version):
        index = self.consumed
        if index >= len(self.tasks):
            raise RuntimeError(
                'Unexpected detector request after XML completion'
            )
        task = self.tasks[index]
        if (
            str(Path(path).resolve()) != task['model']
            or product != task['product']
            or component != task['component']
            or version != task['version']
        ):
            raise RuntimeError(
                'Prefetched detector product/component/version mismatch'
            )
        return self.model_future(index).result()

    def features_ready(self, index, tokens):
        model = self.model_future(index)

        def calculate():
            return model.result().global_maps_and_scores(tokens)

        self.scored_batches += 1
        return {
            'global_scores_future': self.score_pool.submit(calculate),
            'detector_path': self.tasks[index]['model'],
        }

    def consumed_task(self, index):
        with self.model_lock:
            self.models.pop(index, None)
            referenced = {
                self.tasks[selected]['model'] for selected in self.models
            }
            for path in list(self.models_by_path):
                if path not in referenced:
                    del self.models_by_path[path]

    def close(self, abort=False):
        try:
            result = super().close(abort=abort)
            if result is not None:
                result.update(
                    model_prefetch_batches=2,
                    cpu_score_workers=1,
                    scored_batches=self.scored_batches,
                    stop_at_last_feature_layer=self.stop_at_last_feature_layer,
                )
            return result
        finally:
            self.score_pool.shutdown(wait=True, cancel_futures=True)
            self.model_pool.shutdown(wait=True, cancel_futures=True)
            self.models.clear()
            self.models_by_path.clear()


def begin_xml(plan, args, production, extractor):
    state = _STATE.get()
    if state is None or not getattr(args, 'cpu_gpu_overlap', False):
        return
    try:
        tasks, reason = plan_tasks(plan, args, production)
    except Exception as error:
        tasks, reason = [], f'serial fallback: {type(error).__name__}: {error}'
    if not tasks:
        state['report'] = dict(
            enabled=False, reason=reason or 'no eligible images'
        )
        print('CPU/GPU overlap:', state['report']['reason'], flush=True)
        return
    stop = bool(getattr(args, 'stop_at_last_feature_layer', True))
    cache = getattr(args, 'detector_cache', None)
    if (
        bool(getattr(args, 'prefetch_model_and_scores', True))
        and cache is not None
    ):
        state['pipeline'] = ScoredPipeline(
            tasks, extractor, cache, stop_at_last_feature_layer=stop
        )
    else:
        state['pipeline'] = Pipeline(
            tasks, extractor, stop_at_last_feature_layer=stop
        )


def prefetched_detector(path, product, component, version):
    state = _STATE.get()
    pipeline = None if state is None else state['pipeline']
    if isinstance(pipeline, ScoredPipeline):
        return pipeline.detector(path, product, component, version)
    return None


def take_batch(args, paths, config):
    state = _STATE.get()
    pipeline = None if state is None else state['pipeline']
    return None if pipeline is None else pipeline.take(args, paths, config)


def finish_xml(abort=False):
    state = _STATE.get()
    if state is not None and state['pipeline'] is not None:
        pipeline, state['pipeline'] = state['pipeline'], None
        state['report'] = pipeline.close(abort=abort)


def result():
    state = _STATE.get()
    return {'enabled': False} if state is None else dict(state['report'])
