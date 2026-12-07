"""Share verified, immutable internal acquisitions; never link a live AOI source."""

import hashlib
import os
import shutil
import uuid
from pathlib import Path


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def enabled(production, source):
    if not production.raw.get('storage', {}).get('share_review_images', False):
        return False
    source = Path(source)
    if source.is_symlink():
        return False
    source = source.resolve()
    trusted = production.production_input_root.resolve()
    # Receiver publishes this snapshot only after validating the complete delivery.
    if source == trusted or not source.is_relative_to(trusted):
        return False
    relative = source.relative_to(trusted)
    return (
        len(relative.parts) >= 3
        and (trusted / relative.parts[0] / 'manifest.json').is_file()
    )


def store(source, destination, expected_sha256):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Image source and destination must differ')
    before = source.stat()
    if checksum(source) != expected_sha256:
        raise ValueError('Immutable review source checksum changed')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name('.review-' + uuid.uuid4().hex + '.tmp')
    mode = 'hardlink'
    try:
        try:
            os.link(source, temporary)
        except OSError:
            mode = 'copy'
            shutil.copy2(source, temporary)
        after = source.stat()
        signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        if (
            signature(before) != signature(after)
            or checksum(temporary) != expected_sha256
        ):
            raise ValueError('Immutable review image changed while storing')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return mode
