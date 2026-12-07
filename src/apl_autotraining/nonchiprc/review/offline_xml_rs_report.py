"""Read-only comparison of published XML or KS TXT results against normalized RS.

This program never opens the inference engine or writes to runtime.  Its only
outputs are new files under reports/offline_evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from apl_autotraining.deployment import layout

DETAIL_FIELDS = [
    'product',
    'production_date',
    'batch_id',
    'station',
    'capture_time',
    'board',
    'component',
    'ai_result',
    'rs_result',
    'comparison',
    'image_count',
    'models',
    'scores',
    'thresholds',
    'xml',
    'rs_record_id',
    'input_format',
    'carrier',
    'coverage',
    'coverage_reason',
    'selected_views',
    'light_results',
    'output',
]
UNMATCHED_FIELDS = [
    'product',
    'production_date',
    'batch_id',
    'board',
    'component',
    'reason',
    'detail',
    'xml',
    'input_format',
    'carrier',
    'output',
]
SUMMARY_FIELDS = [
    'product',
    'production_date',
    'evaluated',
    'correct',
    'accuracy_percent',
    'rs_ok',
    'overkill',
    'overkill_percent',
    'rs_ng',
    'underkill',
    'underkill_percent',
    'ai_rows_without_rs',
    'unmatched_items',
    'uncovered_components',
    'partial_components',
    'delivered_evaluated',
    'delivered_correct',
    'delivered_accuracy_percent',
    'delivered_rs_ok',
    'delivered_overkill',
    'delivered_overkill_percent',
    'delivered_rs_ng',
    'delivered_underkill',
    'delivered_underkill_percent',
]


def read_json(path):
    with path.open('r', encoding='utf-8-sig') as stream:
        return json.load(stream)


def under(path, parent):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise ValueError(f'Path is outside deployment: {path}')
    return resolved


def connect_read_only(root):
    db = root / 'runtime' / 'state' / 'work_queue.sqlite3'
    if not db.is_file():
        raise FileNotFoundError(f'RS/batch index missing: {db}')
    conn = sqlite3.connect(
        db.resolve().as_uri() + '?mode=ro', uri=True, timeout=10
    )
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA query_only=ON')
    return conn


def options_for(root):
    settings = read_json(root / 'config' / 'deployment.json')
    export = settings.get('xml_export') or {}
    values = {
        'OK': export.get('ok_value', 'OK'),
        'NG': export.get('ng_value', 'NG'),
    }
    return settings, values


def resolve_input_format(settings, requested='auto'):
    if requested not in {'auto', 'xml', 'txt'}:
        raise ValueError('input_format must be auto, xml or txt')
    if requested != 'auto':
        return requested
    if (settings.get('xml_export') or {}).get('enabled'):
        return 'xml'
    if (settings.get('txt_export') or {}).get('enabled'):
        return 'txt'
    raise ValueError(
        'No enabled result output; select --input-format xml or txt for historical publications'
    )


def ask_input_format(settings):
    try:
        default = resolve_input_format(settings)
    except ValueError:
        default = 'txt'
    answer = (
        input(f'結果來源：1=回填 XML，2=TXT（Enter={default.upper()}）：')
        .strip()
        .lower()
    )
    if answer not in {'', '1', '2', 'xml', 'txt'}:
        raise ValueError('Choose 1/XML or 2/TXT')
    return {'1': 'xml', '2': 'txt'}.get(answer, answer or default)


def available(conn):
    rows = conn.execute(
        'SELECT DISTINCT product, substr(acquired,1,8) day '
        'FROM batches WHERE length(acquired)>=8 ORDER BY product,day'
    ).fetchall()
    products, days = {r['product'] for r in rows}, {r['day'] for r in rows}
    from apl_autotraining.nonchiprc.review.offline_txt_results import (
        skipped_deliveries,
    )

    for _row, _payload, meta in skipped_deliveries(conn, None, None, None):
        if meta.get('product') and meta.get('production_date'):
            products.add(meta['product'])
            days.add(meta['production_date'].replace('-', ''))
    return sorted(products), sorted(days)


def ask_filters(conn):
    products, days = available(conn)
    if not products or not days:
        raise ValueError('No received batches are available')
    print('產品：' + '、'.join(products))
    print('日期：' + ', '.join(f'{d[:4]}-{d[4:6]}-{d[6:8]}' for d in days))
    product = input('產品編號（Enter = 全部）：').strip() or None
    latest = f'{days[-1][:4]}-{days[-1][4:6]}-{days[-1][6:8]}'
    start = (
        input(f'起始日期 YYYY-MM-DD（Enter = {latest}）：').strip() or latest
    )
    end = input(f'結束日期 YYYY-MM-DD（Enter = {start}）：').strip() or start
    return product, start, end


def date_arg(value):
    if value is None:
        return None
    try:
        return datetime.strptime(value, '%Y-%m-%d').date().isoformat()
    except ValueError as exc:
        raise ValueError(f'Invalid date {value!r}; use YYYY-MM-DD') from exc


def batch_rows(conn, product, start, end):
    columns = {row[1] for row in conn.execute('PRAGMA table_info(batches)')}
    exported = 'exported' if 'exported' in columns else 'NULL AS exported'
    query = (
        'SELECT batch_id,product,manifest,status,acquired,'
        + exported
        + ' FROM batches WHERE 1=1'
    )
    args = []
    if product:
        query += ' AND product=?'
        args.append(product)
    if start:
        query += ' AND substr(acquired,1,8)>=?'
        args.append(start.replace('-', ''))
    if end:
        query += ' AND substr(acquired,1,8)<=?'
        args.append(end.replace('-', ''))
    query += ' ORDER BY acquired,batch_id'
    return conn.execute(query, args).fetchall()


def xml_ai_values(path, wanted):
    """Return only the Component identities actually predicted in this batch."""
    root = ET.parse(path).getroot()
    found = {}
    for board in root.iter('Board'):
        number = board.attrib.get('imulti', '')
        if not number.isdigit():
            continue
        number = str(int(number))
        for component in board.iter('Component'):
            key = (number, component.attrib.get('CompName', ''))
            if key not in wanted:
                continue
            if key in found:
                raise ValueError(f'Duplicate exported XML Component: {key}')
            fields = [
                v
                for k, v in component.attrib.items()
                if k.lower() == 'ai_result'
            ]
            if len(fields) != 1:
                raise ValueError(f'Missing/ambiguous AI_result for {key}')
            found[key] = fields[0]
    if set(found) != set(wanted):
        raise ValueError(
            f'Exported XML lacks {len(set(wanted)-set(found))} predicted components'
        )
    return found


def predicted_components(manifest, receipt):
    """Verify image predictions and apply the production any-NG aggregation rule."""
    if receipt.get('batch_id') != manifest['batch_id']:
        raise ValueError('Inference receipt belongs to a different batch')
    indexed = {}
    expected = {
        (image['component'], image['sha256']) for image in manifest['images']
    }
    for prediction in receipt['predictions']:
        key = (prediction['component'], prediction['image_sha256'])
        if (
            key not in expected
            or prediction.get('product') != manifest['product']
        ):
            raise ValueError('Inference receipt has a foreign image')
        if key in indexed or prediction.get('decision') not in ('OK', 'NG'):
            raise ValueError('Duplicate or invalid image prediction')
        indexed[key] = prediction
    if set(indexed) != expected:
        raise ValueError('Incomplete image predictions')
    groups = defaultdict(list)
    for image in manifest['images']:
        groups[(str(image['board']), image['physical_component'])].append(
            indexed[(image['component'], image['sha256'])]
        )
    return groups


def matching_rs(conn, manifest):
    from apl_autotraining.nonchiprc.receiving.rs_evidence import from_connection

    return from_connection(conn, manifest)


def issue(manifest, reason, detail='', board='', component='', xml=''):
    return dict(
        product=manifest.get('product', ''),
        production_date=manifest.get('production_date', ''),
        batch_id=manifest.get('batch_id', ''),
        board=board,
        component=component,
        reason=reason,
        detail=str(detail),
        xml=str(xml),
    )


def evaluate_batch(root, conn, batch, values, unlisted_ok):
    """Return (detail rows, unmatched rows) without changing any source file."""
    basic = dict(
        batch_id=batch['batch_id'],
        product=batch['product'],
        production_date=f"{batch['acquired'][:4]}-{batch['acquired'][4:6]}-{batch['acquired'][6:8]}",
    )
    if batch['status'] != 'COMPLETED':
        return [], [issue(basic, 'INFERENCE_PENDING', batch['status'])]
    try:
        # The queue stores a display path that older Windows code pages may
        # have mangled. The immutable batch ID gives the canonical local path.
        manifest_path = under(
            root / 'runtime' / 'batches' / basic['batch_id'] / 'manifest.json',
            root,
        )
        manifest = read_json(manifest_path)
        if (
            manifest['batch_id'] != basic['batch_id']
            or manifest['product'] != basic['product']
        ):
            raise ValueError('Batch/manifest identity mismatch')
        job = read_json(
            root / 'runtime' / 'state' / 'jobs' / (basic['batch_id'] + '.json')
        )
        if job.get('status') != 'COMPLETED':
            raise ValueError('Job is not completed')
        export = read_json(
            root
            / 'runtime'
            / 'state'
            / 'xml_exports'
            / (basic['batch_id'] + '.json')
        )
        if (
            export.get('status') != 'COMPLETED'
            or export.get('batch_id') != basic['batch_id']
        ):
            raise ValueError('XML export is not completed')
        xml_path = under(export['xml'], root)
        if (
            hashlib.sha256(xml_path.read_bytes()).hexdigest()
            != export['xml_sha256']
        ):
            raise ValueError('Published XML hash differs from export receipt')
        inference = read_json(root / 'results' / (basic['batch_id'] + '.json'))
        groups = predicted_components(manifest, inference)
        actual = xml_ai_values(xml_path, groups)
        exported = {
            (str(row['board']), row['physical_component']): row['decision']
            for row in export['results']
        }
        if set(exported) != set(groups):
            raise ValueError('Export receipt/component list mismatch')
        rs = matching_rs(conn, manifest)
        details = []
        unmatched = []
        for (board, component), predictions in sorted(groups.items()):
            decision = (
                'NG'
                if any(p['decision'] == 'NG' for p in predictions)
                else 'OK'
            )
            if (
                exported[(board, component)] != decision
                or actual[(board, component)] != values[decision]
            ):
                raise ValueError(
                    f'Published AI_result disagrees with inference: {board}/{component}'
                )
            truth = ''
            if len(rs) == 1:
                from apl_autotraining.nonchiprc.receiving.rs_evidence import (
                    truth as rs_truth,
                )

                truth = (
                    rs_truth(
                        rs[0],
                        component,
                        board,
                        unlisted_ok=unlisted_ok,
                        meta=manifest,
                    )
                    or ''
                )
            comparison = (
                'RS_CONFLICT'
                if len(rs) > 1
                else 'NO_RS'
                if not rs
                else 'RS_UNLISTED_UNKNOWN'
                if not truth
                else 'CORRECT'
                if decision == truth
                else 'OVERKILL'
                if truth == 'OK'
                else 'UNDERKILL'
            )
            row = dict(
                product=manifest['product'],
                production_date=manifest['production_date'],
                batch_id=manifest['batch_id'],
                station=manifest['rs_station'],
                capture_time=manifest['timestamp'],
                board=board,
                component=component,
                ai_result=decision,
                rs_result=truth,
                comparison=comparison,
                image_count=len(predictions),
                models='; '.join(
                    sorted({str(p['model_version']) for p in predictions})
                ),
                scores='; '.join(str(p['score']) for p in predictions),
                thresholds='; '.join(
                    str(p['threshold_at_sampling']) for p in predictions
                ),
                xml=str(xml_path),
                rs_record_id=rs[0].get('record_id', '') if len(rs) == 1 else '',
                input_format='xml',
                carrier=manifest.get('delivery_id', ''),
                coverage='MODEL',
                coverage_reason='',
                selected_views=','.join(
                    manifest.get('selected_views') or ['side']
                ),
                light_results='',
                output=str(xml_path),
            )
            details.append(row)
            if comparison in ('RS_CONFLICT', 'NO_RS', 'RS_UNLISTED_UNKNOWN'):
                unmatched.append(
                    issue(
                        manifest,
                        comparison,
                        'AI result excluded from metrics',
                        board,
                        component,
                        xml_path,
                    )
                )
        for skipped in manifest.get('skipped_images', []):
            if isinstance(skipped, dict):
                unmatched.append(
                    issue(
                        manifest,
                        'NO_MODEL',
                        skipped.get('reason', ''),
                        skipped.get('board', ''),
                        skipped.get('physical_component', ''),
                        xml_path,
                    )
                )
        return details, unmatched
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        IndexError,
        UnicodeError,
        ET.ParseError,
        json.JSONDecodeError,
    ) as exc:
        return [], [issue(basic, 'INVALID_OR_UNEXPORTED', exc)]


def skipped_panels(conn, product, start, end):
    """Count panels the receiver intentionally did not send to inference."""
    output = []
    from apl_autotraining.nonchiprc.review.offline_txt_results import (
        skipped_deliveries,
    )

    for row, _payload, meta in skipped_deliveries(conn, product, start, end):
        output.append(
            issue(
                meta,
                row['status'],
                'Receiver did not produce an AI decision',
                xml=row['path'],
            )
        )
    return output


def percent(a, b):
    return round(100 * a / b, 4) if b else ''


def summaries(details, unmatched):
    groups = defaultdict(list)
    for row in details:
        groups[(row['product'], row['production_date'])].append(row)
        groups[(row['product'], 'ALL')].append(row)
        groups[('ALL', 'ALL')].append(row)
    missing = Counter()
    for row in unmatched:
        for key in (
            (row['product'], row['production_date']),
            (row['product'], 'ALL'),
            ('ALL', 'ALL'),
        ):
            missing[key] += 1
    output = []
    for key in sorted(set(groups) | set(missing)):
        rows = groups[key]
        delivered = [
            r
            for r in rows
            if r['comparison'] in ('CORRECT', 'OVERKILL', 'UNDERKILL')
        ]
        valid = [r for r in delivered if r.get('coverage', 'MODEL') == 'MODEL']
        correct = sum(r['comparison'] == 'CORRECT' for r in valid)
        overkill = sum(r['comparison'] == 'OVERKILL' for r in valid)
        underkill = sum(r['comparison'] == 'UNDERKILL' for r in valid)
        rs_ok = sum(r['rs_result'] == 'OK' for r in valid)
        rs_ng = sum(r['rs_result'] == 'NG' for r in valid)
        output.append(
            dict(
                product=key[0],
                production_date=key[1],
                evaluated=len(valid),
                correct=correct,
                accuracy_percent=percent(correct, len(valid)),
                rs_ok=rs_ok,
                overkill=overkill,
                overkill_percent=percent(overkill, rs_ok),
                rs_ng=rs_ng,
                underkill=underkill,
                underkill_percent=percent(underkill, rs_ng),
                ai_rows_without_rs=sum(
                    r['comparison']
                    in ('NO_RS', 'RS_CONFLICT', 'RS_UNLISTED_UNKNOWN')
                    for r in rows
                ),
                unmatched_items=missing[key],
                uncovered_components=sum(
                    r.get('coverage', 'MODEL') != 'MODEL' for r in rows
                ),
                partial_components=sum(
                    r.get('coverage') == 'PARTIAL' for r in rows
                ),
                delivered_evaluated=len(delivered),
                delivered_correct=sum(
                    r['comparison'] == 'CORRECT' for r in delivered
                ),
                delivered_accuracy_percent=percent(
                    sum(r['comparison'] == 'CORRECT' for r in delivered),
                    len(delivered),
                ),
                delivered_rs_ok=sum(r['rs_result'] == 'OK' for r in delivered),
                delivered_overkill=sum(
                    r['comparison'] == 'OVERKILL' for r in delivered
                ),
                delivered_overkill_percent=percent(
                    sum(r['comparison'] == 'OVERKILL' for r in delivered),
                    sum(r['rs_result'] == 'OK' for r in delivered),
                ),
                delivered_rs_ng=sum(r['rs_result'] == 'NG' for r in delivered),
                delivered_underkill=sum(
                    r['comparison'] == 'UNDERKILL' for r in delivered
                ),
                delivered_underkill_percent=percent(
                    sum(r['comparison'] == 'UNDERKILL' for r in delivered),
                    sum(r['rs_result'] == 'NG' for r in delivered),
                ),
            )
        )
    return output


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction='ignore'
        )
        writer.writeheader()
        writer.writerows(rows)


def write_html(path, meta, summary, details, unmatched):
    payload = json.dumps(
        dict(meta=meta, summary=summary, details=details, unmatched=unmatched),
        ensure_ascii=False,
        separators=(',', ':'),
    )
    payload = (
        payload.replace('<', '\\u003c')
        .replace('>', '\\u003e')
        .replace('&', '\\u0026')
    )
    title = html.escape(
        f"AOI {meta.get('input_format', 'xml').upper()} / RS 離線對照 — {meta['from_date']} 至 {meta['to_date']}"
    )
    document = r"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{font-family:system-ui,"Microsoft JhengHei",sans-serif;color:#17243a;background:#f4f7fb}
body{margin:0;padding:24px;max-width:1500px;margin:auto}h1{margin:0 0 8px}p{line-height:1.5}
.muted{color:#617084}.card,.panel{background:white;border:1px solid #dbe3ef;border-radius:12px;padding:16px;box-shadow:0 2px 9px #152d4b0c}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin:20px 0}.big{font-size:27px;font-weight:700;margin-top:8px}
.filters{display:flex;gap:10px;flex-wrap:wrap;align-items:end;margin:16px 0}.filters label{display:grid;gap:5px;font-weight:600}
select,input{padding:8px;border:1px solid #aebed2;border-radius:6px;background:white;min-width:145px}
.tablewrap{overflow:auto;max-height:68vh}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:8px 10px;border-bottom:1px solid #e8edf4;text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#edf3fa;z-index:1}tr:hover{background:#f7faff}
.bad{color:#b31d35;font-weight:700}.good{color:#08744b;font-weight:700}.warn{color:#995e00;font-weight:700}
details{margin-top:18px}.links a{margin-right:15px}.note{background:#fff7dc;border-left:4px solid #d6a222;padding:12px;margin:16px 0}
</style></head><body><h1>AOI XML／TXT × RS 對照</h1><p class="muted" id="meta"></p>
<div class="note">預設只統計模型產生的判定，排除缺模型／缺所選光源造成的保守 NG；選「全部回傳」可查看包含它們的機台實收效果。沒有 RS、未完成、匯出驗證失敗和配對衝突不計入準確率。單光源鏡像 side／top TXT 只算一次；雙光源任一 NG 則元件 NG。已知 NG 不能代表未知 NG。</div>
<div class="links"><a href="summary.csv">摘要 CSV</a><a href="details.csv">逐元件 CSV</a><a href="unmatched.csv">未配對／未處理 CSV</a></div>
<section class="filters"><label>產品<select id="product"></select></label><label>日期<select id="date"></select></label><label>統計範圍<select id="coverage"><option value="MODEL">模型判定（排除保守 NG）</option><option value="ALL">全部回傳（含保守 NG）</option><option value="UNCOVERED">只看缺模型／缺光源</option></select></label><label>結果<select id="status"></select></label><label>元件搜尋<input id="component" placeholder="輸入元件名稱"></label></section>
<section class="cards" id="cards"></section><section class="panel"><h2>逐元件結果</h2><p class="muted" id="shown"></p><div class="tablewrap"><table><thead><tr><th>產品</th><th>日期</th><th>Carrier／板批</th><th>Board</th><th>元件</th><th>AI</th><th>RS</th><th>涵蓋狀態</th><th>對照</th><th>光源結果</th><th>影像數</th><th>模型</th><th>輸出位置</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<details class="panel"><summary>未配對與未處理項目（<span id="unmatchedCount"></span>）</summary><div class="tablewrap"><table><thead><tr><th>產品</th><th>日期</th><th>板批</th><th>原因</th><th>元件</th><th>說明</th></tr></thead><tbody id="unmatchedRows"></tbody></table></div></details>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
function setOptions(el,items){el.replaceChildren();for(const item of items){const opt=document.createElement('option');opt.value=item;opt.textContent=item==='ALL'?'全部':item;el.append(opt)}}
setOptions(byId('product'),['ALL',...new Set(data.details.map(r=>r.product).concat(data.unmatched.map(r=>r.product)))].filter(Boolean).sort((a,b)=>a==='ALL'?-1:b==='ALL'?1:a.localeCompare(b)));
setOptions(byId('date'),['ALL',...new Set(data.details.map(r=>r.production_date).concat(data.unmatched.map(r=>r.production_date)))].filter(Boolean).sort((a,b)=>a==='ALL'?-1:b==='ALL'?1:a.localeCompare(b)));
setOptions(byId('status'),['ALL','CORRECT','OVERKILL','UNDERKILL','NO_RS','RS_CONFLICT','RS_UNLISTED_UNKNOWN']);
function cell(tr,value,cls){const td=document.createElement('td');td.textContent=String(value??'');if(cls)td.className=cls;tr.append(td)}
function card(label,value){const div=document.createElement('div');div.className='card';const a=document.createElement('div');a.className='muted';a.textContent=label;const b=document.createElement('div');b.className='big';b.textContent=String(value);div.append(a,b);byId('cards').append(div)}
function pct(n,d){return d?(100*n/d).toFixed(2)+'%':'—'}
function render(){const p=byId('product').value,d=byId('date').value,s=byId('status').value,c=byId('coverage').value,q=byId('component').value.trim().toLowerCase();
const filtered=data.details.filter(r=>(p==='ALL'||r.product===p)&&(d==='ALL'||r.production_date===d)&&(s==='ALL'||r.comparison===s)&&(!q||r.component.toLowerCase().includes(q))&&(c==='ALL'||(c==='MODEL'?(r.coverage||'MODEL')==='MODEL':(r.coverage||'MODEL')!=='MODEL')));
const good=filtered.filter(r=>['CORRECT','OVERKILL','UNDERKILL'].includes(r.comparison));const correct=good.filter(r=>r.comparison==='CORRECT').length,ok=good.filter(r=>r.rs_result==='OK').length,ng=good.filter(r=>r.rs_result==='NG').length,over=good.filter(r=>r.comparison==='OVERKILL').length,under=good.filter(r=>r.comparison==='UNDERKILL').length;
byId('cards').replaceChildren();card('有效對照元件',good.length);card('Accuracy',pct(correct,good.length));card('Overkill / RS OK',over+' / '+ok+' ('+pct(over,ok)+')');card('Underkill / RS NG',under+' / '+ng+' ('+pct(under,ng)+')');card('目前篩選 AI 列',filtered.length);card('其中缺模型／光源',filtered.filter(r=>(r.coverage||'MODEL')!=='MODEL').length);
const tbody=byId('rows');tbody.replaceChildren();for(const r of filtered.slice(0,5000)){const tr=document.createElement('tr');const display={...r,carrier:r.carrier||r.batch_id,coverage:r.coverage||'MODEL',output:r.output||r.xml};for(const [key,cls] of [['product',''],['production_date',''],['carrier',''],['board',''],['component',''],['ai_result',''],['rs_result',''],['coverage',display.coverage==='MODEL'?'':'warn'],['comparison',r.comparison==='CORRECT'?'good':r.comparison==='OVERKILL'||r.comparison==='UNDERKILL'?'bad':'warn'],['light_results',''],['image_count',''],['models',''],['output','']])cell(tr,display[key],cls);tbody.append(tr)}
byId('shown').textContent=`篩選 ${filtered.length} 列；畫面最多顯示 5,000 列，完整資料請下載 CSV。`;
const missing=data.unmatched.filter(r=>(p==='ALL'||r.product===p)&&(d==='ALL'||r.production_date===d)&&(!q||String(r.component).toLowerCase().includes(q)));
byId('unmatchedCount').textContent=missing.length;const mt=byId('unmatchedRows');mt.replaceChildren();for(const r of missing.slice(0,1000)){const tr=document.createElement('tr');for(const key of ['product','production_date','batch_id','reason','component','detail'])cell(tr,r[key]);mt.append(tr)}
}
for(const id of ['product','date','status','coverage','component'])byId(id).addEventListener(id==='component'?'input':'change',render);
    byId('meta').textContent=`來源 ${(data.meta.input_format||'xml').toUpperCase()} ｜產生時間 ${data.meta.generated_at} ｜範圍 ${data.meta.from_date} 至 ${data.meta.to_date} ｜產品 ${data.meta.product||'全部'}`;render();
</script></body></html>"""
    path.write_text(
        document.replace('__TITLE__', title).replace('__DATA__', payload),
        encoding='utf-8',
    )


def run(
    root,
    product=None,
    start=None,
    end=None,
    *,
    output_dir=None,
    input_format='auto',
):
    root = Path(root).resolve()
    settings, values = options_for(root)
    input_format = resolve_input_format(settings, input_format)
    if input_format == 'xml' and values['OK'] == values['NG']:
        raise ValueError('XML OK and NG values are identical')
    start, end = date_arg(start), date_arg(end)
    if start and end and start > end:
        raise ValueError('Start date is after end date')
    with closing(connect_read_only(root)) as conn:
        conn.execute(
            'BEGIN'
        )  # One consistent queue/RS snapshot while 10/20 remain active.
        selected = batch_rows(conn, product, start, end)
        if input_format == 'txt':
            from apl_autotraining.nonchiprc.review.offline_txt_results import (
                evaluate_batch as txt_batch,
            )
            from apl_autotraining.nonchiprc.review.offline_txt_results import (
                evaluate_skipped,
                skipped_deliveries,
            )

            skipped = skipped_deliveries(conn, product, start, end)
        else:
            skipped = skipped_panels(conn, product, start, end)
        if not selected and not skipped:
            raise ValueError(
                'No received panels match product and date filters'
            )
        details, unmatched = [], []
        for batch in selected:
            if input_format == 'txt':
                d, u = txt_batch(
                    root,
                    conn,
                    batch,
                    settings.get('rs_unlisted_components_are_ok', False),
                )
            else:
                d, u = evaluate_batch(
                    root,
                    conn,
                    batch,
                    values,
                    settings.get('rs_unlisted_components_are_ok', False),
                )
            details.extend(d)
            unmatched.extend(u)
        if input_format == 'txt':
            for delivery in skipped:
                d, u = evaluate_skipped(
                    root,
                    conn,
                    delivery,
                    settings.get('rs_unlisted_components_are_ok', False),
                )
                details.extend(d)
                unmatched.extend(u)
            unique, seen = [], set()
            for row in details:
                key = tuple(
                    row[k]
                    for k in (
                        'product',
                        'station',
                        'capture_time',
                        'carrier',
                        'board',
                        'component',
                    )
                )
                if key in seen:
                    unmatched.append(
                        dict(
                            product=row['product'],
                            production_date=row['production_date'],
                            batch_id=row['batch_id'],
                            board=row['board'],
                            component=row['component'],
                            reason='DUPLICATE_DELIVERY',
                            detail='Carrier/component already counted',
                            input_format='txt',
                            carrier=row['carrier'],
                            xml=row['xml'],
                            output=row['output'],
                        )
                    )
                    continue
                seen.add(key)
                unique.append(row)
            details = unique
        else:
            unmatched.extend(skipped)
    summary = summaries(details, unmatched)
    generated_at = datetime.now().astimezone().isoformat(timespec='seconds')
    output = (
        Path(output_dir)
        if output_dir is not None
        else (
            root
            / 'reports'
            / 'offline_evaluation'
            / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        )
    )
    reports_root = root / 'reports' / 'offline_evaluation'
    under(output, reports_root)
    output.mkdir(parents=True, exist_ok=False)
    meta = dict(
        generated_at=generated_at,
        root=str(root),
        product=product or '',
        from_date=start or '最早',
        to_date=end or '最新',
        batch_count=len(selected),
        detail_count=len(details),
        unmatched_count=len(unmatched),
        input_format=input_format,
        skipped_panel_count=len(skipped),
        metric_unit='acquisition/board/component; any selected light NG => NG',
        rs_unlisted_components_are_ok=settings.get(
            'rs_unlisted_components_are_ok', False
        ),
        note='As-run result/RS comparison. Primary metrics exclude conservative NG without full model coverage; delivered_* includes those outputs.',
    )
    write_csv(output / 'details.csv', DETAIL_FIELDS, details)
    write_csv(output / 'unmatched.csv', UNMATCHED_FIELDS, unmatched)
    write_csv(output / 'summary.csv', SUMMARY_FIELDS, summary)
    (output / 'summary.json').write_text(
        json.dumps(
            dict(meta=meta, summary=summary), ensure_ascii=False, indent=2
        ),
        encoding='utf-8',
    )
    write_html(output / 'report.html', meta, summary, details, unmatched)
    return output, meta, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=None)
    parser.add_argument(
        '--product', help='Exact product ID; default: all products'
    )
    parser.add_argument('--from-date', dest='start', help='YYYY-MM-DD')
    parser.add_argument('--to-date', dest='end', help='YYYY-MM-DD')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument(
        '--input-format',
        choices=('auto', 'xml', 'txt'),
        default='auto',
        help='auto uses enabled XML first, otherwise TXT; explicit modes can read historical outputs',
    )
    args = parser.parse_args(argv)
    args.root = args.root or layout.engine_root()
    try:
        if args.interactive:
            if args.input_format == 'auto':
                args.input_format = ask_input_format(
                    read_json(args.root / 'config/deployment.json')
                )
            with closing(connect_read_only(args.root)) as conn:
                args.product, args.start, args.end = ask_filters(conn)
        output, meta, summary = run(
            args.root,
            args.product,
            args.start,
            args.end,
            input_format=args.input_format,
        )
        total = next(
            (
                r
                for r in summary
                if r['product'] == 'ALL' and r['production_date'] == 'ALL'
            ),
            None,
        )
        print(
            json.dumps(
                dict(report=str(output / 'report.html'), **meta, overall=total),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f'報表未產生：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
