"""Publish configured per-acquisition outputs before closing the work queue item."""

from apl_autotraining.nonchiprc.receiving.line_adapter import (
    load as line_adapter,
)


def publish_completed(context, manifest_path, dry_run=False):
    result = line_adapter(context).export_completed(
        context, manifest_path, dry_run=dry_run
    )
    if result['status'] == 'WAITING_INFERENCE':
        return result
    if not dry_run and context.settings.get('multi_product'):
        context.queue.mark_exported(manifest_path.parent.name)
    return result
