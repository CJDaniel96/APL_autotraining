"""Short publication handoff; training never holds the inference batch boundary."""

from contextlib import contextmanager
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    LockBusy,
    atomic,
    inside,
    now,
    read,
    singleton,
)


class PublicationBusy(LockBusy):
    pass


def pending_path(context):
    return context.state / 'publication_pending.json'


def recovery_pending(context, product):
    """Old-generation review writes must finish before the queue handoff."""
    with context.queue.connect() as db:
        batches = db.execute(
            "SELECT batch_id FROM batches WHERE product=? AND status IN ('RUNNING','FAILED','QUEUED')",
            (product,),
        ).fetchall()
    for (batch_id,) in batches:
        job = read(context.state / 'jobs' / (batch_id + '.json'), {})
        if job.get('status') in {'RUNNING', 'RECOVERY_QUEUED'} or (
            job.get('status') == 'FAILED' and job.get('recoverable')
        ):
            return True
    return False


def publication_waiting(context):
    pending = read(pending_path(context), {})
    if not pending:
        return False
    path = inside(context.root, pending['job'])
    job = read(path, {})
    if job.get('status') == 'PUBLISHING':
        return True  # Complete an interrupted pointer/queue commit before more input.
    if job.get('status') != 'READY':
        return False
    if recovery_pending(context, job['product']):
        return False  # Let 20 finish its frozen old-generation XML first.
    try:
        with singleton(context.state / 'update.process.lock'):
            return False  # A stopped updater must not block inference on a READY job.
    except LockBusy:
        return True  # Yield the next batch boundary to the live publisher.


@contextmanager
def publishing(context, job_path):
    marker = pending_path(context)
    atomic(
        marker,
        dict(
            job=str(Path(job_path).resolve()), product=context.product, at=now()
        ),
    )
    try:
        with singleton(context.state / 'generation_boundary.lock'):
            if recovery_pending(context, context.product):
                if read(marker, {}).get('job') == str(Path(job_path).resolve()):
                    marker.unlink(missing_ok=True)
                raise PublicationBusy('Waiting for interrupted XML recovery')
            yield
    except PublicationBusy:
        raise
    except LockBusy as exc:
        raise PublicationBusy('Waiting for current XML to finish') from exc
    else:
        if read(marker, {}).get('job') == str(Path(job_path).resolve()):
            marker.unlink(missing_ok=True)
