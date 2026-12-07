"""Reset all APL TRI queues, outputs, and job state for a clean test rerun."""

import json
import shutil
import sqlite3
from pathlib import Path

from apl_autotraining.deployment import layout

ROOT = layout.bundle_root()
DATA = ROOT / "data"


def clean_folder_contents(path: Path):
    if not path.is_dir():
        return 0
    count = 0
    for child in path.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            count += 1
        except Exception as e:
            print(f"Warning: could not delete {child}: {e}")
    return count


def reset_sqlite(path: Path, statements: list[str]):
    if not path.is_file():
        return
    conn = sqlite3.connect(path, timeout=30)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        with conn:
            for sql in statements:
                parts = sql.split()
                if (
                    len(parts) >= 3
                    and parts[0].upper() == "DELETE"
                    and parts[1].upper() == "FROM"
                ):
                    tbl = parts[2]
                    if tbl not in tables:
                        continue
                conn.execute(sql)
    finally:
        conn.close()


def main():
    print("=" * 60)
    print("Resetting APL TRI Full System Test Environment...")
    print("=" * 60)

    # 1. Clean data folders
    folders_to_clean = [
        DATA / "tri/inbox/aoi",
        DATA / "tri/inbox/rs",
        DATA / "tri/output",
        DATA / "tri/jobs",
        DATA / "tri/staging",
        DATA / "tri/results/chiprc",
        DATA / "tri/results/nonchiprc",
        DATA / "tri/branches/chiprc/aoi",
        DATA / "tri/branches/chiprc/rs",
        DATA / "tri/branches/chiprc/results",
        DATA / "archive/tri_completed",
        DATA / "chiprc/archive",
        DATA / "engine/inbox/aoi",
        DATA / "engine/inbox/rs",
        DATA / "engine/results",
        DATA / "engine/runtime/batches",
        DATA / "engine/runtime/product_runs",
        DATA / "engine/runtime/background_updates",
        DATA / "engine/runtime/apl_output",
        DATA / "engine/runtime/effective_configs",
        DATA / "engine/runtime/ng_monitor",
        DATA / "engine/runtime/review_queue",
        DATA / "engine/runtime/products",
        DATA / "engine/runtime/logs",
        DATA / "engine/runtime/state/jobs",
        DATA / "engine/runtime/state/inference_context",
        DATA / "engine/runtime/state/candidate_heads",
        DATA / "engine/runtime/state/candidate_configs",
        DATA / "engine/runtime/state/activation_requests",
        DATA / "engine/runtime/state/rs_feedback",
        DATA / "engine/runtime/state/update_admission",
        DATA / "engine/runtime/state/updates",
        DATA / "engine/runtime/state/update_requests",
        DATA / "engine/runtime/state/bootstrap_requests",
        DATA / "engine/runtime/state/model_retention_publications",
        DATA / "engine/runtime/state/receiver_skips",
        DATA / "engine/runtime/state/calibration_cache_gc",
        DATA / "engine/config/inference_recovery",
        DATA / "chiprc/logs",
        DATA / "live_crop_cache",
        DATA / "manual_review",
    ]

    for folder in folders_to_clean:
        if folder.exists():
            cleaned = clean_folder_contents(folder)
            if cleaned > 0:
                print(f"Cleaned {folder.relative_to(ROOT)} ({cleaned} items)")

    # Clean stale state files & restore baseline product configs from nonchiprc/config
    stale_files = [
        DATA / "engine/runtime/state/model_retention.sqlite3",
        DATA / "engine/runtime/state/model_retention.sqlite3-wal",
        DATA / "engine/runtime/state/model_retention.sqlite3-shm",
        DATA / "engine/runtime/state/update.json",
        DATA / "engine/runtime/state/receiver.json",
        DATA / "engine/runtime/state/manual_folder_status.json",
        DATA / "engine/runtime/state/updater_heartbeat.json",
        DATA / "engine/runtime/state/worker_heartbeat.json",
    ]
    for sf in stale_files:
        if sf.exists():
            try:
                sf.unlink()
                print(f"Removed {sf.relative_to(ROOT)}")
            except Exception as e:
                print(f"Warning: could not remove {sf}: {e}")

    src_cfg = ROOT / "nonchiprc/config"
    dst_cfg = DATA / "engine/config"
    if (src_cfg / "production_ks.json").is_file() and dst_cfg.is_dir():
        shutil.copy2(
            src_cfg / "production_ks.json", dst_cfg / "production_ks.json"
        )
        print("Restored engine/config/production_ks.json to clean baseline.")
    if (src_cfg / "products").is_dir() and (dst_cfg / "products").is_dir():
        clean_folder_contents(dst_cfg / "products")
        for pjson in (src_cfg / "products").glob("*.json"):
            shutil.copy2(pjson, dst_cfg / "products" / pjson.name)
        print("Restored engine/config/products/*.json to clean baseline.")

    # 2. Reset integration.sqlite3
    int_db = DATA / "tri/state/integration.sqlite3"
    if int_db.is_file():
        reset_sqlite(
            int_db,
            [
                "DELETE FROM jobs",
                "DELETE FROM input_files",
                "DELETE FROM publications",
                "DELETE FROM merge_notifications",
                "DELETE FROM tri_file_work",
                "DELETE FROM tri_merge_work",
                "DELETE FROM tri_result_inputs",
                "DELETE FROM tri_image_waiters",
                "DELETE FROM tri_review_waiters",
                "DELETE FROM tri_result_waiters",
                "DELETE FROM tri_input_notifications",
                "DELETE FROM tri_archive_queue",
                "DELETE FROM tri_archive_jobs",
                "DELETE FROM tri_archive_resources",
                "DELETE FROM tri_archive_files",
                "DELETE FROM tri_archived_sources",
            ],
        )
        print("Reset integration.sqlite3 tables.")

    # 3. Reset chiprc jobs.sqlite3
    chiprc_db = DATA / "chiprc/runtime/jobs.sqlite3"
    if chiprc_db.is_file():
        reset_sqlite(
            chiprc_db,
            [
                "DELETE FROM jobs",
            ],
        )
        print("Reset chiprc jobs.sqlite3.")

    # 4. Reset engine work_queue.sqlite3 (wait briefly if receiver is processing file removals)
    import time

    time.sleep(1.0)
    work_db = DATA / "engine/runtime/state/work_queue.sqlite3"
    if work_db.is_file():
        reset_sqlite(
            work_db,
            [
                "DELETE FROM deliveries",
                "DELETE FROM batches",
                "DELETE FROM batch_outbox",
                "DELETE FROM receive_directories",
                "DELETE FROM receive_events",
                "DELETE FROM feedback_sources",
                "DELETE FROM feedback_changes",
                "DELETE FROM feedback_rows",
                "DELETE FROM feedback_effective",
                "DELETE FROM rs_records",
                "DELETE FROM feedback_consumed",
                "DELETE FROM feedback_publications",
                "DELETE FROM feedback_deferred",
                "DELETE FROM feedback_wakes",
                "DELETE FROM feedback_revision",
                "DELETE FROM feedback_problems",
                "DELETE FROM feedback_conflicts",
                "DELETE FROM manual_auto_exports",
                "DELETE FROM update_job_index",
                "DELETE FROM metadata WHERE key='manual_export_cursor'",
            ],
        )
        print("Reset work_queue.sqlite3 tables.")

    # 5. Reset manual_review .state/manual.sqlite3 and packets
    packets_dir = DATA / "manual_review/.state/packets"
    if packets_dir.exists():
        clean_folder_contents(packets_dir)
        print("Cleaned manual_review/.state/packets.")
    manual_db = DATA / "manual_review/.state/manual.sqlite3"
    if manual_db.is_file():
        reset_sqlite(
            manual_db,
            [
                "DELETE FROM packets",
                "DELETE FROM exported",
                "DELETE FROM human_labels",
                "DELETE FROM imported",
                "DELETE FROM classifications",
                "DELETE FROM open_packets",
                "DELETE FROM folder_work",
                "DELETE FROM date_packets",
                "DELETE FROM date_locations",
            ],
        )
        print("Reset manual_review/.state/manual.sqlite3.")

    # 6. Reset production_cutover marker
    marker_dir = DATA / "engine/runtime/state/production_cutovers"
    if marker_dir.is_dir():
        for p in marker_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                data["mode"] = "include_existing"
                data["skipped_old_xml"] = 0
                data["scanned_xml"] = 0
                p.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"Updated cutover marker {p.name} to include_existing.")
            except Exception as e:
                print(f"Warning: could not update marker {p}: {e}")

    print("=" * 60)
    print("Environment reset complete! Ready for fresh test run.")
    print("=" * 60)


if __name__ == "__main__":
    main()
