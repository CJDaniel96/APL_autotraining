"""Local deployment IO for the versioned KS engine and its policy updates."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from apl_autotraining.deployment import layout

TAIPEI = timezone(timedelta(hours=8))


def now():
    return datetime.now(TAIPEI).isoformat(timespec='seconds')


def read(path, default=None):
    # Observers (01/20/25) must allow the owner to atomically replace metadata.
    from apl_autotraining.storage.storage_io import read as shared_read

    return shared_read(path, default)


def file_access_busy(exc):
    return isinstance(exc, OSError) and getattr(exc, 'winerror', None) in {
        5,
        32,
        33,
    }


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')
    ).hexdigest()


def inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'Output must be below deployment root: {path}')
    return path


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(10):
            try:
                os.replace(temp, path)
                break
            except OSError as exc:
                if not file_access_busy(exc) or attempt == 9:
                    raise
                time.sleep(min(0.16, 0.01 * 2**attempt))
        # Local owners need a notification when a settled update is reactivated.
        # Child processes are observed through their small active-job list.
        listener = sys.modules.get(
            'apl_autotraining.nonchiprc.training.update_job_index'
        )
        if listener is not None and path.suffix == '.json':
            try:
                listener.changed(path)
            except (OSError, ValueError):
                pass  # Source commit is authoritative; startup stats bridge missed hints.
    finally:
        try:
            temp.unlink()
        except OSError:
            pass  # The prior complete receipt remains authoritative on failure.


def component_name(value):
    value = str(value).strip()
    if (
        not value
        or value in {'.', '..'}
        or any(c in value for c in '<>:"/\\|?*')
    ):
        raise ValueError(f'Invalid component identity: {value!r}')
    return value


def gpu_policy(settings):
    options = settings.get('background_update') or {}
    if not isinstance(options, dict):
        raise ValueError('background_update must be a JSON object')
    policy = options.get('gpu_policy', 'concurrent')
    if policy not in {'concurrent', 'cooperative'}:
        raise ValueError(
            'background_update.gpu_policy must be concurrent or cooperative'
        )
    return policy


class Context:

    def __init__(self, root=None):
        self.root = Path(root or layout.engine_root()).resolve()
        self.settings = read(self.root / 'config/deployment.json')
        if not isinstance(self.settings, dict):
            raise ValueError('Missing config/deployment.json')
        gpu_policy(self.settings)
        from apl_autotraining.nonchiprc.registry.candidate_control import (
            options as candidate_options,
        )

        candidate_options(self.settings)
        from apl_autotraining.nonchiprc.inference.inference_options import (
            options as inference_options,
        )

        inference_options(self.settings)
        from apl_autotraining.nonchiprc.registry.model_admission import (
            policy as admission_policy,
        )

        admission_policy(self)
        from apl_autotraining.nonchiprc.registry.model_retention import (
            options as retention_options,
        )

        retention_options(self)
        from apl_autotraining.nonchiprc.review.rs_feedback import (
            options as feedback_options,
        )

        feedback_options(self.settings)
        if self.settings.get('source_mode', 'explicit_paths') not in {
            'ks_package',
            'explicit_paths',
        }:
            raise ValueError('source_mode must be ks_package or explicit_paths')
        from apl_autotraining.nonchiprc.receiving.line_adapter import (
            load as line_adapter,
        )

        adapter = line_adapter(self.settings)
        from apl_autotraining.nonchiprc.receiving.rs_adapter import (
            load as review_adapter,
        )

        review_adapter(self.settings)
        initial_root = self.settings.get('initial_ok_root')
        if initial_root is not None and (
            not isinstance(initial_root, str) or not initial_root.strip()
        ):
            raise ValueError('initial_ok_root must be a nonempty path or null')
        self._sources_resolved = False
        self._initial_ok_override = None
        self.product = component_name(self.settings['product'])
        self.config = self.root / 'config/production_ks.json'
        self.runtime = inside(self.root, self.root / 'runtime')
        self.state = self.runtime / 'state'
        supported_groupings = getattr(
            adapter, 'supported_groupings', ('shared',)
        )
        if self.settings.get('grouping') not in supported_groupings:
            raise ValueError(
                f"Adapter {self.settings.get('line_adapter', 'ks')} requires grouping in {supported_groupings}"
            )
        from apl_autotraining.nonchiprc.inference.light_policy import (
            receiver_options,
            selected,
        )

        selected(self.settings)
        receiver_options(self.settings)
        if float(self.settings['poll_seconds']) <= 0:
            raise ValueError('poll_seconds must be positive')
        if float(self.settings['stable_seconds']) < 0:
            raise ValueError('stable_seconds must be non-negative')
        if int(self.settings['batch_size']) < 1:
            raise ValueError('batch_size must be positive')
        if self.settings.get('update_time'):
            datetime.strptime(self.settings['update_time'], '%H:%M')
        days_ago = self.settings.get('update_review_days_ago', 0)
        if type(days_ago) is not int or days_ago < 0:
            raise ValueError(
                'update_review_days_ago must be a non-negative integer'
            )
        review_date_source = self.settings.get(
            'review_date_source', 'received_at'
        )
        if review_date_source not in {'received_at', 'rs_timestamp'}:
            raise ValueError(
                'review_date_source must be received_at or rs_timestamp'
            )
        if review_date_source == 'rs_timestamp' and days_ago:
            raise ValueError(
                'RS replay uses update_review_days_ago=0; select an older date with --review-date'
            )

    def _source_path(self, value):
        value = Path(value)
        path = (value if value.is_absolute() else self.root / value).resolve()
        if (
            path == self.root
            or self.root.is_relative_to(path)
            or path.is_relative_to(self.runtime)
        ):
            raise ValueError(f'Source would overlap deployment outputs: {path}')
        return path

    def resolve_sources(self):
        """Resolve once per process; explicit independent paths remain supported."""
        if self._sources_resolved:
            return
        if self.settings.get('source_mode', 'explicit_paths') == 'ks_package':
            if not self.settings.get('ks_source_root'):
                raise ValueError(
                    'ks_package mode requires ks_source_root in config/deployment.json'
                )
            from apl_autotraining.nonchiprc.receiving.line_adapter import (
                load as line_adapter,
            )

            paths = line_adapter(self).discover(
                self._source_path(self.settings['ks_source_root']), self.product
            )
            for key in ('ok_source', 'aoi_source', 'rs_source'):
                self._source_path(paths[key])
            self.settings.update(
                ks_source_root=paths['ks_source_root'],
                initial_ok_source=paths['ok_source'],
                aoi_source=paths['aoi_source'],
                rs_source=paths['rs_source'],
            )
        elif self.settings.get('initial_ok_root'):
            # Resolve one product only. Do not inspect initial training data when
            # the receiver merely needs AOI/RS paths during continuous production.
            self.settings['initial_ok_source'] = getattr(
                self, '_initial_ok_override', None
            ) or str(
                self._source_path(self.settings['initial_ok_root'])
                / self.product
            )
        self._sources_resolved = True

    def source(self, key):
        self.resolve_sources()
        if key == 'initial_ok_source':
            from apl_autotraining.nonchiprc.training.initial_setup import (
                product_folder,
            )

            return product_folder(self, self.settings[key])
        return self._source_path(self.settings[key])

    @property
    def queue(self):
        owner = getattr(self, '_owner', self)
        if getattr(owner, '_queue', None) is None:
            from apl_autotraining.nonchiprc.receiving.work_queue import (
                WorkQueue,
            )

            owner._queue = WorkQueue(owner.runtime)
            owner._queue.import_existing()
        return owner._queue

    @property
    def update_state_path(self):
        if not self.settings.get(
            'multi_product', False
        ) or self.product == self.settings.get('product'):
            return self.state / 'update.json'
        return self.state / 'updates' / (component_name(self.product) + '.json')

    def config_for(self, product):
        product = component_name(product)
        if not self.settings.get('multi_product', False):
            if product != self.product:
                raise ValueError('Multi-product routing is disabled')
            return self.config
        owner = getattr(self, '_owner', self)
        entry = self.settings.get('products', {}).get(product, {})
        if entry.get('production_config'):
            return inside(self.root, self.root / entry['production_config'])
        if product == owner.product:
            return owner.config
        path = self.root / 'config/products' / (product + '.json')
        if not path.exists():
            template = read(
                self.root / 'config/product_template.json', read(owner.config)
            )
            template['product'] = product
            base = self.runtime / 'products' / product
            names = dict(
                train_root='train',
                normalized_input_root='normalized_input',
                ingestion_quarantine_root='quarantine',
                review_root='review',
                review_queue_root='review_queue',
                model_root='models',
                calibration_root='calibration',
                inference_history_root='inference_history',
            )
            for key, folder in names.items():
                template['paths'][key] = str(base / folder)
            template['paths']['production_input_root'] = str(
                self.runtime / 'batches'
            )
            template['paths']['product_runs_root'] = str(
                self.runtime / 'product_runs'
            )
            from apl_autotraining.nonchiprc.inference.light_policy import (
                selected,
            )

            template['capture_channels'] = {
                product: list(selected(self.settings))
            }
            template['ng_monitor']['output_root'] = str(base / 'ng_monitor')
            template['experiment_root'] = str(self.root)
            atomic(path, template)
        return path

    def for_product(self, product):
        product = component_name(product)
        owner = getattr(self, '_owner', self)
        if product == owner.product:
            return owner
        if not self.settings.get('multi_product', False):
            raise ValueError(f'Unexpected product {product}')
        cached = getattr(owner, '_product_contexts', None)
        if cached is None:
            cached = owner._product_contexts = {}
        if product not in cached:
            child = Context.__new__(Context)
            child.__dict__.update(owner.__dict__)
            child._owner = owner
            child.product, child.config = product, self.config_for(product)
            child.settings = dict(owner.settings)
            child.settings['initial_ok_source'] = (
                self.settings.get('products', {})
                .get(product, {})
                .get('initial_ok_source')
            )
            child.settings['initial_ok_policy'] = (
                self.settings.get('products', {})
                .get(product, {})
                .get(
                    'initial_ok_policy',
                    owner.settings.get('initial_ok_policy', 'filename_ok'),
                )
            )
            if child.settings.get('initial_ok_root'):
                child._sources_resolved = False
                child._initial_ok_override = None
            cached[product] = child
        return cached[product]

    def production(self):
        from apl_autotraining.nonchiprc.inference.production_config import (
            load_production_config,
        )

        production = load_production_config(
            self.config, workspace_root=self.root
        )
        from apl_autotraining.nonchiprc.inference.light_policy import effective

        production = effective(production, self.settings)
        if production.product != self.product:
            raise ValueError(
                'Product mismatch between deployment and production configuration'
            )
        for key, value in production.raw['paths'].items():
            if key == 'backbone':
                continue
            inside(self.root, self.config.parent / value)
        monitor = production.raw.get('ng_monitor') or {}
        inside(self.root, self.config.parent / monitor['output_root'])
        if (
            production.raw.get('continuous_update', {}).get('policy')
            != 'fastv9'
        ):
            raise ValueError('Deployment requires fastv9 policy')
        return production

    def command(self, script, *arguments):
        from apl_autotraining.nonchiprc.inference.light_policy import (
            engine_config,
        )

        return layout.module_command(
            layout.module_name(f'autotraining/{script}'),
            '--config',
            engine_config(self),
            *arguments,
        )

    def execute(self, command, label):
        log = inside(self.root, self.runtime / 'logs' / (label + '.log'))
        log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(
            layout.child_environment(self.root),
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUTF8='1',
            PYTHONIOENCODING='utf-8',
        )
        if not getattr(getattr(self, '_owner', self), '_status_console', None):
            print(f'Running {label}; log: {log}', flush=True)
        if (
            command[5:7]
            == ['-m', layout.module_name('autotraining/production_runner.py')]
            and '--input' in command
        ):
            from apl_autotraining.nonchiprc.inference.inference_session import (
                InferenceSession,
            )

            owner = getattr(self, '_owner', self)
            if getattr(owner, '_inference_session', None) is None:
                owner._inference_session = InferenceSession(self.root)
            with log.open('a', encoding='utf-8') as stream:
                stream.write(
                    '\n' + now() + ' ' + subprocess.list2cmdline(command) + '\n'
                )
            owner._inference_session.execute(command, log)
            return
        # Update/bootstrap runs in a separate process. Release inference CUDA memory
        # first; the next batch starts a clean session and reads updated routing.
        self.close_inference_session()
        with log.open('a', encoding='utf-8') as stream:
            stream.write(
                '\n' + now() + ' ' + subprocess.list2cmdline(command) + '\n'
            )
            stream.flush()
            result = subprocess.run(
                command,
                cwd=self.root / 'autotraining',
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if result.returncode:
            raise RuntimeError(
                f'{label} failed with exit {result.returncode}; inspect {log}'
            )

    def close_inference_session(self):
        owner = getattr(self, '_owner', self)
        session = getattr(owner, '_inference_session', None)
        if session is not None:
            session.close()
            owner._inference_session = None


class LockBusy(RuntimeError):
    pass


@contextlib.contextmanager
def singleton(path):
    """OS-held lock: process exit releases it; stage receipts retain failure state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if path.stat().st_size == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise LockBusy(
                f'Another deployment process owns {path.name}'
            ) from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
