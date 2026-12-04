"""Explicit operator status/retry; no model work and no file deletion."""
from pathlib import Path
import argparse
import json
import sqlite3

p=argparse.ArgumentParser();p.add_argument('--retry-errors',action='store_true');args=p.parse_args()
root=Path(__file__).resolve().parents[1]
settings=json.loads((root/'nonchiprc/config/deployment.json').read_text(encoding='utf-8-sig'))
config=json.loads((root/'nonchiprc/config/tri_integration.json').read_text(encoding='utf-8-sig'))
data=Path(settings['data_root']);state=str(config['paths']['state']).replace('{data_root}',str(data))
state=Path(state) if Path(state).is_absolute() else data/state;dbfile=state/'integration.sqlite3'
if not dbfile.is_file():
    print('Archive has no tasks yet. Start 05 and run the normal test flow.');raise SystemExit(0)
db=sqlite3.connect(str(dbfile) if args.retry_errors else dbfile.as_uri()+'?mode=ro',uri=not args.retry_errors)
try:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='tri_archive_queue'").fetchone():
        print('Archive not initialized. Restart the updated 05.');raise SystemExit(0)
    retried=0
    if args.retry_errors:
        rows=db.execute('SELECT job_id FROM tri_archive_queue WHERE due IS NULL AND error IS NOT NULL LIMIT 256').fetchall()
        with db:
            db.executemany('UPDATE tri_archive_queue SET due=0,attempts=0,error=NULL WHERE job_id=?',rows)
        retried=len(rows)
    report=dict(enabled=config.get('archive',{}).get('enabled',False),archive_root=config.get('archive',{}).get('root'),
        jobs_in_progress=db.execute('SELECT count(*) FROM tri_archive_queue WHERE due IS NOT NULL').fetchone()[0],
        shared_inputs_waiting=db.execute('SELECT count(*) FROM tri_archive_queue WHERE due IS NULL AND error IS NULL').fetchone()[0],
        errors=db.execute('SELECT job_id,error FROM tri_archive_queue WHERE error IS NOT NULL LIMIT 20').fetchall(),
        error_jobs_requeued=retried,
        retry_help='After resolving a reported problem: run 34_Archive_Status.bat --retry-errors (up to 256 errors per call).')
    print(json.dumps(report,ensure_ascii=False,indent=2))
finally:db.close()
