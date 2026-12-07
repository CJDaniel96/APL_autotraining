"""Job-local exact-batch token storage. Cache failures always recompute features."""

import io
import json
import re
import shutil
import sqlite3
import threading
import time
import uuid
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from apl_autotraining.deployment import layout


def fingerprint(extractor, backbone, *, tokens_only):
    root = Path(backbone).resolve()
    files = []
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if path.is_file() and (
                path.suffix in {'.json', '.safetensors', '.bin', '.model'}
            ):
                stat = path.stat()
                files.append(
                    [path.name, stat.st_size, stat.st_mtime_ns, stat.st_ino]
                )
    import torch

    config = getattr(getattr(extractor, 'model', None), 'config', None)
    parameter = (
        next(iter(extractor.model.parameters()), None)
        if hasattr(getattr(extractor, 'model', None), 'parameters')
        else None
    )
    device = getattr(parameter, 'device', None)
    hardware = None
    if device is not None and device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        hardware = dict(
            name=props.name,
            major=props.major,
            minor=props.minor,
            total_memory=props.total_memory,
        )
    processor = getattr(extractor, 'processor', None)
    versions = {}
    for name in ['transformers', 'Pillow', 'opencv-python']:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    code = {
        name: sha256(
            (
                layout.PACKAGE_ROOT
                / layout.engine_modules()[f'autotraining/{name}']
            ).read_bytes()
        ).hexdigest()
        for name in [
            'subspacead/core/extractor.py',
            'inference_pipeline.py',
            'calibration_fast.py',
            'calibration_features.py',
        ]
    }
    return dict(
        schema=2,
        backbone=str(root),
        files=files,
        feature_code=code,
        extractor_type=type(extractor).__module__
        + '.'
        + type(extractor).__qualname__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        numpy=np.__version__,
        device=str(device),
        hardware=hardware,
        preprocessing_libraries=versions,
        processor=getattr(processor, 'to_dict', lambda: {})(),
        dtype=str(
            getattr(getattr(extractor, 'model', None), 'dtype', 'unknown')
        ),
        attention=getattr(config, '_attn_implementation', None),
        tokens_only=bool(tokens_only),
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
    )


def batch_key(backbone, config, jobs, hashes):
    parameters = {
        key: config.get(key)
        for key in (
            'image_res',
            'layers',
            'agg_method',
            'grouped_layers',
            'docrop',
            'use_clahe',
            'dino_saliency_layer',
        )
    }
    identities = [
        (
            job.identity['product'],
            job.identity['component'],
            hashes[str(job.path)],
        )
        for job in jobs
    ]
    # Batch membership/order is intentional: reusing a token from a differently
    # sized/ordered GEMM could change its floating-point rounding.
    return sha256(
        json.dumps([backbone, parameters, identities], sort_keys=True).encode(
            'utf-8'
        )
    ).hexdigest()


class FeatureStore:

    def __init__(self, root, max_bytes, *, min_free_bytes=0):
        self.root = Path(root).resolve()
        self.limit = int(max_bytes)
        self.minimum = int(min_free_bytes)
        self.db = None
        self.lock = threading.RLock()
        self.stats = dict(
            hits=0,
            misses=0,
            writes=0,
            evicted=0,
            corrupt=0,
            skipped=0,
            read_seconds=0.0,
            write_seconds=0.0,
        )
        if self.limit:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                self.db = sqlite3.connect(
                    self.root / 'index.sqlite3',
                    timeout=10,
                    check_same_thread=False,
                )
                self.db.execute(
                    'CREATE TABLE IF NOT EXISTS features(key TEXT PRIMARY KEY,bytes INTEGER,checksum TEXT,used REAL)'
                )
                self.db.commit()
            except (OSError, sqlite3.Error):
                self.close()

    def _path(self, key):
        if (
            not isinstance(key, str)
            or re.fullmatch('[0-9a-f]{64}', key) is None
        ):
            raise ValueError('Invalid feature-cache key')
        return self.root / (key + '.npy')

    def _drop(self, key):
        self._path(key).unlink(missing_ok=True)
        self.db.execute('DELETE FROM features WHERE key=?', (key,))
        self.db.commit()

    def get(self, key, *, count=None):
        if self.db is None:
            self.stats['misses'] += 1
            return None
        with self.lock:
            started = time.perf_counter()
            try:
                row = self.db.execute(
                    'SELECT bytes,checksum FROM features WHERE key=?', (key,)
                ).fetchone()
                if row is None:
                    self.stats['misses'] += 1
                    return None
                path = self._path(key)
                if path.stat().st_size != row[0]:
                    raise ValueError('feature cache size changed')
                data = path.read_bytes()
                if sha256(data).hexdigest() != row[1]:
                    raise ValueError('feature cache checksum changed')
                tokens = np.load(io.BytesIO(data), allow_pickle=False)
                if (
                    tokens.dtype != np.float32
                    or tokens.ndim != 4
                    or not tokens.flags.c_contiguous
                ):
                    raise ValueError('feature cache layout changed')
                if count is not None and len(tokens) != count:
                    raise ValueError('feature cache batch count changed')
                self.db.execute(
                    'UPDATE features SET used=? WHERE key=?', (time.time(), key)
                )
                self.db.commit()
                self.stats['hits'] += 1
                return tokens
            except (OSError, ValueError, EOFError, sqlite3.Error):
                self.stats['corrupt'] += 1
                self.stats['misses'] += 1
                try:
                    self._drop(key)
                except (OSError, sqlite3.Error):
                    pass
                return None
            finally:
                self.stats['read_seconds'] += time.perf_counter() - started

    def put(self, key, tokens, *, evict=True):
        if (
            self.db is None
            or tokens.dtype != np.float32
            or not tokens.flags.c_contiguous
            or tokens.ndim != 4
        ):
            self.stats['skipped'] += 1
            return
        with self.lock:
            started = time.perf_counter()
            temporary = None
            try:
                destination = self._path(key)
                size = tokens.nbytes + 512
                if (
                    size > self.limit
                    or shutil.disk_usage(self.root).free < self.minimum + size
                ):
                    self.stats['skipped'] += 1
                    return
                used = self.db.execute(
                    'SELECT coalesce(sum(bytes),0) FROM features'
                ).fetchone()[0]
                while used + size > self.limit:
                    if not evict:
                        self.stats['skipped'] += 1
                        return
                    oldest = self.db.execute(
                        'SELECT key,bytes FROM features ORDER BY used,key LIMIT 1'
                    ).fetchone()
                    if oldest is None:
                        break
                    self._drop(oldest[0])
                    used -= oldest[1]
                    self.stats['evicted'] += 1
                buffer = io.BytesIO()
                np.save(buffer, tokens, allow_pickle=False)
                data = buffer.getvalue()
                temporary = self.root / (key + '.' + uuid.uuid4().hex + '.tmp')
                temporary.write_bytes(data)
                temporary.replace(destination)
                self.db.execute(
                    'INSERT OR REPLACE INTO features VALUES(?,?,?,?)',
                    (key, len(data), sha256(data).hexdigest(), time.time()),
                )
                self.db.commit()
                self.stats['writes'] += 1
            except (OSError, ValueError, sqlite3.Error):
                self.stats['skipped'] += 1
            finally:
                if temporary:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
                self.stats['write_seconds'] += time.perf_counter() - started

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None


def cleanup(root, boundary, *, max_files=64, budget_seconds=0.15):
    """Only this job's disposable token directory; never weights, CSV or photos."""
    original = Path(root)
    root = original.resolve()
    boundary = Path(boundary).resolve()
    if (
        not root.is_relative_to(boundary)
        or root.name != 'calibration_tokens'
        or root.parent.name != 'cache'
        or original.is_symlink()
    ):
        raise ValueError('Unsafe calibration feature-cache cleanup path')
    if not root.exists():
        return True
    started = time.monotonic()
    count = 0
    for path in root.iterdir():
        if count >= max_files or time.monotonic() - started >= budget_seconds:
            return False
        if (
            path.is_symlink()
            or path.is_dir()
            or path.resolve().parent != root
            or not (
                path.suffix in {'.npy', '.tmp'}
                or path.name
                in {
                    'index.sqlite3',
                    'index.sqlite3-wal',
                    'index.sqlite3-shm',
                    'index.sqlite3-journal',
                }
            )
        ):
            raise ValueError(
                'Unexpected file in disposable calibration cache: ' + str(path)
            )
        path.unlink()
        count += 1
    root.rmdir()
    return True
