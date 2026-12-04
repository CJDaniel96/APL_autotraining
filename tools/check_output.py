"""Inspect the production output queue without writing to it."""

import contextlib
import json
import pathlib
import sqlite3
from typing import Any

import deployment_status


def read_output_status(bundle_root: pathlib.Path) -> dict[str, Any]:
    """Summarize TRI output and the ten most recent jobs."""
    database, settings = deployment_status.load_tri_status(bundle_root)
    if not database.is_file():
        return dict(
            status="NO_INPUT_YET",
            message="Start 05 to receive production XML/images.",
        )
    with contextlib.closing(
        sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    ) as connection:
        counts = dict(
            connection.execute(
                "SELECT status,count(*) FROM jobs GROUP BY status"
            )
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(jobs)")
        }
        fields = [
            name
            for name in ("job_id", "status", "output", "error")
            if name in columns
        ]
        recent = [
            dict(zip(fields, row))
            for row in connection.execute(
                "SELECT "
                + ",".join(fields)
                + " FROM jobs ORDER BY rowid DESC LIMIT 10"
            )
        ]
    return dict(
        status="READ_ONLY_STATUS",
        job_counts=counts,
        recent_jobs=recent,
        json_output=settings["paths"]["json_output"],
    )


def main() -> None:
    """Print the current output status as JSON."""
    status = read_output_status(deployment_status.BUNDLE_ROOT)
    options = {} if status["status"] == "NO_INPUT_YET" else {"indent": 2}
    print(json.dumps(status, ensure_ascii=False, **options))


if __name__ == "__main__":
    main()
