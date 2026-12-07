"""Inspect archive status and explicitly requeue a failed archive operation."""

import argparse
import contextlib
import json
import sqlite3

from apl_autotraining.cli import deployment_status
from apl_autotraining.deployment import layout


def main(argv: list[str] | None = None) -> None:
    """Print archive status, optionally requeuing failed jobs first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args(argv)
    database, settings = deployment_status.load_tri_status(layout.bundle_root())

    if not database.is_file():
        print(
            "Archive has no tasks yet. Start 05 and run the normal test flow."
        )
        return
    database_path = (
        str(database) if args.retry_errors else database.as_uri() + "?mode=ro"
    )
    with contextlib.closing(
        sqlite3.connect(database_path, uri=not args.retry_errors)
    ) as connection:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name='tri_archive_queue'"
        ).fetchone():
            print("Archive not initialized. Restart the updated 05.")
            return
        requeued_count = 0
        if args.retry_errors:
            failed_jobs = connection.execute(
                "SELECT job_id FROM tri_archive_queue "
                "WHERE due IS NULL AND error IS NOT NULL LIMIT 256"
            ).fetchall()
            with connection:
                connection.executemany(
                    "UPDATE tri_archive_queue SET due=0,attempts=0,error=NULL "
                    "WHERE job_id=?",
                    failed_jobs,
                )
            requeued_count = len(failed_jobs)
        archive_settings = settings.get("archive", {})
        report = dict(
            enabled=archive_settings.get("enabled", False),
            archive_root=archive_settings.get("root"),
            jobs_in_progress=connection.execute(
                "SELECT count(*) FROM tri_archive_queue WHERE due IS NOT NULL"
            ).fetchone()[0],
            shared_inputs_waiting=connection.execute(
                "SELECT count(*) FROM tri_archive_queue "
                "WHERE due IS NULL AND error IS NULL"
            ).fetchone()[0],
            errors=connection.execute(
                "SELECT job_id,error FROM tri_archive_queue "
                "WHERE error IS NOT NULL LIMIT 20"
            ).fetchall(),
            error_jobs_requeued=requeued_count,
            retry_help=(
                "After resolving a reported problem: run 34_Archive_Status.bat "
                "--retry-errors (up to 256 errors per call)."
            ),
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
