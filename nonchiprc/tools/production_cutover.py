"""Remember the first-use decision for each AOI source folder.

The existing receiver is deliberately left unchanged. A terminal delivery receipt
for each pre-cutover XML lets its normal incremental discovery ignore old boards,
while later arrivals and a restart after an outage still enter the usual queue.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment"))

from common import Context, singleton  # noqa: E402
from light_policy import selected  # noqa: E402
from line_adapter import load as line_adapter  # noqa: E402

MARKER_DIR = "production_cutovers"
LEGACY_MARKER = "production_cutover.json"
LEGACY_FLAG = "production_cutover_complete.flag"


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def _read_marker(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _source_identity(source):
    info = source.stat()
    return json.dumps(
        [str(source).casefold(), info.st_dev, info.st_ino or None],
        ensure_ascii=False,
    )


def _marker_path(context, source_id):
    digest = hashlib.sha256(source_id.encode("utf-8")).hexdigest()
    return context.state / MARKER_DIR / (digest + ".json")


def _first_use_choice(source, input_fn):
    print(f"首次使用 AOI 來源資料夾：{source}", flush=True)
    print("1. 補收資料夾目前已有的 XML（有模型的元件才會推論）", flush=True)
    print("2. 略過目前已有的 XML，只收這次啟用後的新資料", flush=True)
    print("Q. 取消，不啟動 10", flush=True)
    while True:
        try:
            answer = input_fn("請選 1、2 或 Q：").strip().casefold()
        except EOFError as exc:
            raise RuntimeError(
                "首次使用新 AOI 資料夾需要在互動視窗選擇 1 或 2"
            ) from exc
        if answer == "1":
            return "include_existing"
        if answer == "2":
            return "skip_existing"
        if answer == "q":
            raise RuntimeError("使用者取消，10 未啟動")
        print("請輸入 1、2 或 Q。", flush=True)


def _activate_source(queue, source, source_id):
    """Reset only the directory discovery index when switching source roots."""
    with queue.connect() as db:
        previous = db.execute(
            "SELECT value FROM metadata WHERE key='production_active_aoi_source'"
        ).fetchone()
        if previous and previous[0] == source_id:
            return
        for table in ("receive_directories", "receive_events"):
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if exists:
                db.execute(f"DELETE FROM {table}")
        db.execute(
            "DELETE FROM metadata WHERE key IN ('receive_reconcile_cursor','receive_reconcile_again')"
        )
        db.execute(
            "INSERT OR REPLACE INTO metadata(key,value) VALUES('production_active_aoi_source',?)",
            (source_id,),
        )
    if previous:
        print(f"AOI 來源已切換：{source}", flush=True)


def _retire_reused_path(queue, source, source_id):
    """Archive old delivery receipts if a different folder now uses one path."""
    with queue.connect() as db:
        previous = db.execute(
            "SELECT value FROM metadata WHERE key='production_active_aoi_source'"
        ).fetchone()
        if not previous or previous[0] == source_id:
            return 0
        try:
            old_source = json.loads(previous[0])[0]
        except (ValueError, TypeError, IndexError):
            old_source = previous[0]
        if old_source.casefold() != str(source).casefold():
            return 0
        db.execute("""CREATE TABLE IF NOT EXISTS retired_deliveries(
                source_id TEXT NOT NULL, path TEXT NOT NULL, payload TEXT NOT NULL,
                pending INTEGER NOT NULL, status TEXT NOT NULL, retry_at REAL NOT NULL,
                retired_at REAL NOT NULL, PRIMARY KEY(source_id,path))""")
        rows = db.execute(
            "SELECT path,payload,pending,status,retry_at FROM deliveries"
        ).fetchall()
        prior = [row for row in rows if Path(row[0]).is_relative_to(source)]
        if prior:
            timestamp = time.time()
            db.executemany(
                "INSERT OR IGNORE INTO retired_deliveries VALUES(?,?,?,?,?,?,?)",
                [(previous[0], *row, timestamp) for row in prior],
            )
            db.executemany(
                "DELETE FROM deliveries WHERE path=?",
                [(row[0],) for row in prior],
            )
        print(
            f"同一路徑已換實體資料夾：封存 {len(prior)} 筆舊收件紀錄",
            flush=True,
        )
        return len(prior)


def _legacy_for_source(context, source, new_path):
    """Carry forward the earlier single-source candidate's completed decision."""
    old = _read_marker(context.state / LEGACY_MARKER)
    if old and old.get("aoi_source", "").casefold() == str(source).casefold():
        if (
            old.get("status") == "COMPLETE"
            and not (context.state / LEGACY_FLAG).is_file()
        ):
            return None
        _atomic_json(new_path, old)
        return old
    return None


def seed_existing(
    root, queue, cutoff_ns, views, *, chunk_size=500, adapter=None
):
    """Store terminal receipts only for XML already present at the cutover time."""
    adapter = adapter or line_adapter({"line_adapter": "ks"})
    added = scanned = 0
    batch = []
    for folder, _dirs, files in os.walk(root):
        for name in files:
            if not adapter.is_acquisition_file(name):
                continue
            xml = Path(folder, name)
            info = xml.stat()
            scanned += 1
            # Windows creation and modification times both must predate cutover.
            # A board copied while this inventory runs remains eligible for 10.
            if max(info.st_ctime_ns, info.st_mtime_ns) > cutoff_ns:
                continue
            key = str(xml.resolve())
            receipt = {
                "status": "PRE_CUTOVER",
                "xml_identity": [info.st_size, info.st_mtime_ns, info.st_ino],
                "views": list(views),
                "first_seen": cutoff_ns / 1_000_000_000,
                "retry_at": 0,
            }
            payload = json.dumps({"receipt": receipt}, ensure_ascii=False)
            batch.append((key, payload, 0, "PRE_CUTOVER", 0))
            if len(batch) >= chunk_size:
                with queue.connect() as db:
                    added += db.executemany(
                        "INSERT OR IGNORE INTO deliveries(path,payload,pending,status,retry_at) "
                        "VALUES(?,?,?,?,?)",
                        batch,
                    ).rowcount
                batch.clear()
    if batch:
        with queue.connect() as db:
            added += db.executemany(
                "INSERT OR IGNORE INTO deliveries(path,payload,pending,status,retry_at) "
                "VALUES(?,?,?,?,?)",
                batch,
            ).rowcount
    return scanned, added


def run(root=ROOT, *, check=False, mode=None, input_fn=input):
    context = Context(root)
    from line_adapter import document_source

    source = document_source(context).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"AOI source is unavailable: {source}")
    source_id = _source_identity(source)
    marker_path = _marker_path(context, source_id)
    if mode not in (None, "include_existing", "skip_existing"):
        raise ValueError(f"Unknown source mode: {mode}")
    with singleton(context.state / "receiver.process.lock"):
        marker = _read_marker(marker_path) or _legacy_for_source(
            context, source, marker_path
        )
        if check:
            if not marker or marker.get("status") != "COMPLETE":
                raise RuntimeError(
                    "AOI 來源尚未選擇；在視窗啟動 10 並選 1 或 2"
                )
            print(f"AOI 來源已記錄：{marker['mode']}；{source}", flush=True)
            return marker
        if marker and marker.get("status") == "COMPLETE":
            _activate_source(context.queue, source, source_id)
            print(
                f"AOI 來源已記錄：{marker['mode']}；接續收件：{source}",
                flush=True,
            )
            return marker
        if marker:
            if mode and mode != marker.get("mode"):
                raise RuntimeError("上次首次收件尚未完成；請以原先選擇接續")
            mode = marker["mode"]
            print(f"接續尚未完成的來源設定：{mode}；{source}", flush=True)
        else:
            mode = mode or _first_use_choice(source, input_fn)
            marker = {
                "status": "IN_PROGRESS",
                "mode": mode,
                "aoi_source": str(source),
                "aoi_source_identity": source_id,
                "cutoff_ns": time.time_ns(),
                "selected_views": list(selected(context.settings)),
            }
            _atomic_json(marker_path, marker)
        _retire_reused_path(context.queue, source, source_id)
        if mode == "include_existing":
            scanned = added = 0
        else:
            scanned, added = seed_existing(
                source,
                context.queue,
                marker["cutoff_ns"],
                marker["selected_views"],
                adapter=line_adapter(context),
            )
        marker.update(
            status="COMPLETE", scanned_xml=scanned, skipped_old_xml=added
        )
        _atomic_json(marker_path, marker)
        _activate_source(context.queue, source, source_id)
        print(
            f"AOI 來源設定完成：{mode}；檢查 {scanned} 份 XML；"
            f"略過 {added} 份舊 XML；{source}",
            flush=True,
        )
        return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include-existing", action="store_true")
    group.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if args.check and (args.include_existing or args.skip_existing):
        parser.error("--check cannot be combined with a first-use decision")
    try:
        mode = (
            "include_existing"
            if args.include_existing
            else "skip_existing"
            if args.skip_existing
            else None
        )
        run(check=args.check, mode=mode)
    except Exception as exc:
        print(f"Cutover failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
