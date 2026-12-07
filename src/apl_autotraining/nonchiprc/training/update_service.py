"""Independent owner of initial training, updates and fixed evaluation."""

import os
import time
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import atomic, now, read


def replay_control(context):
    """Optional orchestration barrier; normal standalone 25 remains unchanged."""
    filename = os.environ.get('APL_REPLAY_PHASE_FILE')
    if not filename:
        return None
    path = Path(filename).resolve()
    if path != (context.state / 'auto_replay_phase.json').resolve():
        raise ValueError(
            'Replay control must use the private runtime state folder'
        )
    value = read(path)
    if (
        not isinstance(value, dict)
        or value.get('schema') != 1
        or not value.get('token')
        or value.get('phase')
        not in {'HOLD', 'INFERENCE', 'IMPORT', 'UPDATE', 'ACTIVATE'}
    ):
        raise ValueError('Missing or invalid replay phase; no update may start')
    return value


def finish_cycle(context, outcomes, evaluations_busy, control):
    heartbeat = dict(
        at=now(),
        outcomes=outcomes,
        automatic_update_time=context.settings.get('update_time'),
        fixed_test_running=evaluations_busy,
    )
    if control is not None:
        heartbeat['replay_control'] = control
    atomic(context.state / 'updater_heartbeat.json', heartbeat)
    from apl_autotraining.nonchiprc.deployment.runtime_console import notify

    notify(context, 'updater_cycle', outcomes)
    return outcomes


def work_once(context, dry_run=False):
    if dry_run:
        return [
            dict(
                status='PLANNED',
                service='updater',
                note='No jobs started or published',
            )
        ]
    control = replay_control(context)
    folder_events = []
    if context.settings.get('manual_review', {}).get(
        'automatic_folders', False
    ):
        if getattr(context, '_manual_folders', None) is None:
            from apl_autotraining.nonchiprc.review.manual_folder_service import (
                FolderReceiver,
            )

            context._manual_folders = FolderReceiver(context)
        folder_events = context._manual_folders.poll()
    # Imports and exports still use the normal 25 functions. No manager poll,
    # scheduling or approval may run until all daily labels have been imported.
    if control is not None and control['phase'] in {
        'HOLD',
        'INFERENCE',
        'IMPORT',
    }:
        return finish_cycle(context, folder_events, False, control)
    from apl_autotraining.nonchiprc.training.background_updates import (
        UpdateManager,
    )

    if getattr(context, '_updates', None) is None:
        context._updates = UpdateManager(context)
    manager = context._updates
    from apl_autotraining.nonchiprc.inference.fixed_evaluation import (
        FixedTestManager,
    )

    if getattr(context, '_fixed_tests', None) is None:
        context._fixed_tests = FixedTestManager(context)
    evaluations = context._fixed_tests
    outcomes = folder_events + evaluations.poll()
    outcomes.extend(manager.poll(publish=not dry_run))
    from apl_autotraining.nonchiprc.registry.candidate_control import (
        process_approvals,
    )

    if control is None or control['phase'] == 'ACTIVATE':
        outcomes.extend(process_approvals(context, manager))
    from apl_autotraining.nonchiprc.registry.model_retention import maintain

    outcomes.extend(
        maintain(
            context, manager, evaluation_busy=evaluations.busy, events=outcomes
        )
    )
    if not dry_run and not manager.processes and control is None:
        outcomes.extend(evaluations.start_next())
    if (
        not dry_run
        and not evaluations.busy
        and (control is None or control['phase'] == 'UPDATE')
    ):
        from apl_autotraining.nonchiprc.training.bootstrap_requests import (
            process_requests as bootstrap,
        )
        from apl_autotraining.nonchiprc.training.update_requests import (
            process_requests as requests,
        )

        if control is None:
            outcomes.extend(bootstrap(context, manager))
        outcomes.extend(requests(context, manager))
        from apl_autotraining.nonchiprc.review.rs_feedback import (
            FeedbackScheduler,
            options,
        )

        feedback_enabled = options(context.settings)['enabled']
        if feedback_enabled and time.time() >= getattr(
            context, '_update_retry_after', 0
        ):
            try:
                if feedback_enabled:
                    if getattr(context, '_rs_feedback', None) is None:
                        context._rs_feedback = FeedbackScheduler(context)
                    outcomes.extend(context._rs_feedback.schedule(manager))
                else:
                    outcomes.extend(manager.schedule())
            except Exception as exc:
                context._update_retry_after = time.time() + 30
                outcomes.append(dict(status='UPDATE_REJECTED', error=str(exc)))
    return finish_cycle(context, outcomes, evaluations.busy, control)
