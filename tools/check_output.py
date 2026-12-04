"""Explicit production status inspection, independent of simulation test inputs."""
from pathlib import Path
import json
import sqlite3

B=Path(__file__).resolve().parents[1]
settings=json.loads((B/'nonchiprc/config/deployment.json').read_text(encoding='utf-8-sig'))
config=json.loads((B/'nonchiprc/config/tri_integration.json').read_text(encoding='utf-8-sig'))
data=Path(settings['data_root'])
state=Path(config['paths']['state'].replace('{data_root}',str(data)))
database=(state if state.is_absolute() else data/state)/'integration.sqlite3'
if not database.is_file():
    print(json.dumps(dict(status='NO_INPUT_YET',message='Start 05 to receive production XML/images.'),ensure_ascii=False))
    raise SystemExit(0)
with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
    counts=dict(db.execute('SELECT status,count(*) FROM jobs GROUP BY status'))
    columns={row[1] for row in db.execute('PRAGMA table_info(jobs)')}
    fields=[name for name in ['job_id','status','output','error'] if name in columns]
    recent=[dict(zip(fields,row)) for row in db.execute('SELECT '+','.join(fields)+' FROM jobs ORDER BY rowid DESC LIMIT 10')]
print(json.dumps(dict(status='READ_ONLY_STATUS',job_counts=counts,recent_jobs=recent,
    json_output=config['paths']['json_output']),ensure_ascii=False,indent=2))
