"""Durable route checkpoints for one immutable resident XML acquisition."""

from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def transaction_lock(path):
    """A surviving old inference child must finish before a replacement can write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if not path.stat().st_size:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def recoverable_batch(function):
    @wraps(function)
    def wrapped(args, production, **kwargs):
        key = getattr(args, 'recovery_key', '')
        if not key:
            return function(args, production, **kwargs)
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', key):
            raise ValueError('Invalid inference recovery identity')
        root = Path(kwargs['output_root']).resolve()
        with transaction_lock(root / 'inference_recovery.lock'):
            path = root / 'inference_recovery.json'
            identity = dict(
                key=key,
                product=kwargs['product'],
                date=kwargs['date'],
                input=str(Path(kwargs['input_root']).resolve()),
                config_sha256=checksum(args.config),
                registry_sha256=checksum(production.registry_path),
                batch_size=args.batch_size,
                map_version=args.map_version,
                device=args.device,
            )
            state = (
                json.loads(path.read_text(encoding='utf-8'))
                if path.exists()
                else {}
            )
            if state and state.get('identity') != identity:
                raise ValueError(
                    'Inference recovery inputs/model/configuration changed'
                )
            if not state:
                state = dict(
                    schema_version=1, identity=identity, completed_routes=[]
                )
                atomic_json(path, state)
            args._recovery_state, args._recovery_path = state, path
            try:
                return function(args, production, **kwargs)
            finally:
                args._recovery_state = None

    return wrapped


def save(args, **changes):
    state = getattr(args, '_recovery_state', None)
    if state is not None:
        state.update(changes)
        atomic_json(args._recovery_path, state)


def routes(args):
    state = getattr(args, '_recovery_state', None) or {}
    saved = {}
    for record in state.get('completed_routes', []):
        output = Path(record['result']['output']).resolve()
        output.relative_to(args._recovery_path.parent.resolve())
        for name, expected in record['files'].items():
            if checksum(output / name) != expected:
                raise ValueError(
                    'Completed inference checkpoint changed: '
                    + str(output / name)
                )
        saved[record['key']] = record['result']
    return saved


def route_key(item):
    return '|'.join(
        str(item[k]) for k in ('product', 'component', 'backend', 'model_role')
    )


def complete_route(args, item, result):
    state = getattr(args, '_recovery_state', None)
    if state is None:
        return
    output = Path(result['output'])
    record = dict(
        key=route_key(item),
        result=result,
        files={
            name: checksum(output / name)
            for name in ('predictions.csv', 'summary.json')
        },
    )
    save(args, completed_routes=state['completed_routes'] + [record])
