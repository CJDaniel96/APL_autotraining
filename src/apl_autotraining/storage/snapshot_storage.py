"""Private metadata and shared immutable payloads for update generations.

The engine treats acquired images and published versioned .bicov files as
immutable. Renaming/removing a generation's hard link changes only that name.
Writers must create new versions or atomically replace a destination; never
open an existing shared payload for in-place modification. Mutable metadata,
unknown artifact formats and unsupported filesystems always use private copies.
"""

import os
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path

IMAGES = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}
IMAGE_ROLES = {'train_root', 'review_root', 'review_queue_root'}


def transient(path):
    return Path(path).suffix.lower() in {'.tmp', '.lock'}


def signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def private_copy(source, target):
    """Atomic destination replacement also detaches an existing hard link."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('Snapshot source and destination are identical')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.snapshot-' + uuid.uuid4().hex + '.tmp')
    try:
        for attempt in range(3):
            before = source.stat()
            shutil.copy2(source, temporary)
            if signature(before) == signature(source.stat()):
                os.replace(temporary, target)
                return before.st_size
            time.sleep(0.02 * (attempt + 1))
        raise RuntimeError(f'Snapshot input kept changing: {source}')
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def stable_link(source, target):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError('Snapshot source and destination are identical')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.snapshot-' + uuid.uuid4().hex + '.tmp')
    try:
        for attempt in range(3):
            before = source.stat()
            os.link(source, temporary)
            linked = temporary.stat()
            after = source.stat()
            if signature(before) == signature(after) == signature(linked):
                os.replace(temporary, target)
                return linked.st_size
            temporary.unlink()
            time.sleep(0.02 * (attempt + 1))
        raise RuntimeError(f'Snapshot input kept changing: {source}')
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class SnapshotCopier:

    def __init__(self, mode='copy'):
        if mode not in {'copy', 'auto'}:
            raise ValueError(
                'background_update.snapshot_storage must be copy or auto'
            )
        self.mode = mode
        self.roles = {}
        self.started = time.perf_counter()
        self.fallbacks = Counter()

    def transfer(self, source, target, role):
        source = Path(source)
        if transient(source):
            self.roles.setdefault(role, Counter())[
                'transient_files_skipped'
            ] += 1
            return
        stats = self.roles.setdefault(role, Counter())
        immutable = (
            role in IMAGE_ROLES and source.suffix.lower() in IMAGES
        ) or (role == 'model_root' and source.suffix.lower() == '.bicov')
        started = time.perf_counter()
        if self.mode == 'auto' and immutable:
            try:
                size = stable_link(source, target)
            except OSError as exc:
                # Cross-volume, non-NTFS, permissions and link-count limits
                # preserve behavior by making an ordinary private copy.
                self.fallbacks[
                    str(getattr(exc, 'winerror', None) or exc.errno)
                ] += 1
            else:
                stats['shared_files'] += 1
                stats['shared_bytes'] += size
                stats['transfer_seconds'] += time.perf_counter() - started
                return
        size = private_copy(source, target)
        stats['copied_files'] += 1
        stats['copied_bytes'] += size
        stats['transfer_seconds'] += time.perf_counter() - started

    def report(self):
        totals = Counter()
        for stats in self.roles.values():
            totals.update(stats)
        return dict(
            schema_version=1,
            mode=self.mode,
            elapsed_seconds=time.perf_counter() - self.started,
            totals=dict(totals),
            roles={k: dict(v) for k, v in self.roles.items()},
            hardlink_fallbacks=dict(self.fallbacks),
            note='Shared bytes are logical references, not newly copied payload bytes. '
            'Metadata is private; new model versions use new paths.',
        )
