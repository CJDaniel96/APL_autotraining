"""Release one prepared historical day to the native 10/20/25 services.

No training, inference, update, approval or automatic day advancement runs here.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from apl_autotraining.deployment import layout
from apl_autotraining.deployment.data_root_bootstrap import (
    atomic_copy,
    atomic_json,
    configured_root,
    file_lock,
    load,
)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(records, cutoff):
    days = set()
    for row in records:
        capture, confirm = row['capture_time'][:10], row['confirm_time'][:10]
        date.fromisoformat(capture)
        date.fromisoformat(confirm)
        if capture >= cutoff or confirm < capture:
            raise ValueError('Invalid replay capture/confirmation chronology')
        days.add(capture)
        if confirm < cutoff:
            days.add(confirm)
    return sorted(days)


def inbox(engine, settings, key):
    path = Path(settings[key])
    path = (path if path.is_absolute() else engine / path).resolve()
    if not path.is_relative_to((engine / 'inbox').resolve()):
        raise ValueError('Manual APL replay must use its private engine/inbox')
    return path


def published_models(engine, products):
    """Use the same published-registry admission as the production receiver."""
    if not (engine / 'config/deployment.json').is_file():
        return {product: 0 for product in products}
    from apl_autotraining.nonchiprc.deployment.common import Context
    from apl_autotraining.nonchiprc.registry.model_admission import available

    context = Context(engine)
    return {
        product: len(available(context, product))
        for product in sorted(products)
    }


def status(engine, state, days, *, manual_raw=False):
    finished = state.get('rs_days', [])
    current = next((d for d in days if d not in finished), None)
    if manual_raw:
        print(
            '原圖手動投料模式：請複製 live_replay 的 MAP 與 XML；不使用 11／12 日期紀錄。'
        )
    else:
        print('已投入覆判的日期：' + (', '.join(finished) or '尚無'))
        print('目前日期：' + (current or '全部日期已投入；請等待 20 / 25 完成'))
    if current and not manual_raw:
        print(
            '目前步驟：'
            + (
                '等待投入覆判（12）'
                if current in state.get('aoi_days', [])
                else '等待投入 AOI（11）'
            )
        )
    database = engine / 'runtime/state/work_queue.sqlite3'
    if database.is_file():
        with sqlite3.connect(
            database.as_uri() + '?mode=ro', uri=True, timeout=5
        ) as db:
            counts = dict(
                db.execute(
                    'SELECT status,count(*) FROM batches GROUP BY status'
                )
            )
        print('20 推論佇列：' + json.dumps(counts, ensure_ascii=False))
    else:
        print('20 推論佇列：尚未建立')
    jobs = Counter()
    for path in (engine / 'runtime/background_updates').glob('*/job.json'):
        jobs[load(path).get('status', 'UNKNOWN')] += 1
    print('25 更新工作：' + json.dumps(dict(jobs), ensure_ascii=False))
    requests = Counter(
        load(path).get('status', 'UNKNOWN')
        for path in (engine / 'runtime/state/bootstrap_requests').glob('*.json')
    )
    print('共用 02 建模申請：' + json.dumps(dict(requests), ensure_ascii=False))
    print(
        '是否已啟用新候選，請查看 23 與 25 的發布結果；以上不代表當日已完成。'
    )
    return current


def release(records, phase, day, destination, base, state):
    time_key = 'capture_time' if phase == 'aoi' else 'confirm_time'
    rows = [row for row in records if row[time_key][:10] == day]
    if phase == 'rs':
        if any(
            row['capture_time'][:10] not in state.get('aoi_days', [])
            for row in rows
        ):
            raise ValueError('Corresponding AOI day has not been released')
    selected = {}
    for row in rows:
        source = Path(row[phase]).resolve()
        if not source.is_relative_to((base / 'replay' / phase).resolve()):
            raise ValueError('Replay document is outside the prepared dataset')
        expected = row[phase + '_sha256']
        target = destination / source.name
        if target.name in selected and selected[target.name][1] != expected:
            raise ValueError('Conflicting replay document names')
        selected[target.name] = (source, expected, target)
    # Validate the complete day before making any new document visible.
    for source, expected, target in selected.values():
        if checksum(source) != expected:
            raise ValueError('Prepared document changed: ' + str(source))
        if target.exists() and checksum(target) != expected:
            raise ValueError('Inbox document changed: ' + str(target))
    added = 0
    for source, expected, target in selected.values():
        if not target.exists():
            atomic_copy(source, target)
            added += 1
    return dict(
        documents=len(selected),
        added=added,
        images=sum(int(row['images']) for row in rows)
        if phase == 'aoi'
        else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['aoi', 'rs', 'status'])
    args = parser.parse_args(argv)
    settings = load(layout.engine_root() / 'config/deployment.json')
    raw_mode = (
        settings.get('line_adapter_options', {})
        .get('apl', {})
        .get('image_mode', 'raw')
        == 'raw'
    )
    data = configured_root(layout.engine_root(), settings)
    engine = data / 'engine'
    base = data / 'dataset'
    prepared = load(base / 'prepared.json')
    if prepared.get('status') != 'READY':
        raise ValueError('Prepared data is not READY')
    cutoff = load(layout.engine_root() / 'config/apl_test.json')[
        'holdout_start'
    ]
    records = load(base / 'replay/schedule.json')['records']
    days = plan(records, cutoff)
    state_path = engine / 'runtime/state/apl_manual_feed.json'
    state = (
        load(state_path)
        if state_path.exists()
        else dict(
            fingerprint=prepared['fingerprint'],
            aoi_days=[],
            rs_days=[],
            releases=[],
        )
    )
    if state['fingerprint'] != prepared['fingerprint']:
        raise ValueError(
            'Manual replay belongs to a different sample selection'
        )
    if args.action == 'status':
        status(engine, state, days, manual_raw=raw_mode)
        return 0
    if raw_mode:
        raise ValueError(
            '原圖投料模式請手動複製 dataset/live_replay/aoi/日期 的 MAP，再複製 XML；覆判另複製 live_replay/rs/日期。11／12 不再投料'
        )
    if not (engine / 'config/deployment.json').is_file():
        raise ValueError(
            '先執行 00_Production_Check.bat，再開啟共用 25 與 02_Train_Initial.bat'
        )
    runtime_settings = load(engine / 'config/deployment.json')
    if (
        runtime_settings['line_adapter'] != 'apl'
        or runtime_settings['candidate_updates']['mode'] != 'on_rs'
        or not runtime_settings['rs_adapter_options']['apl'][
            'replay_confirm_time'
        ]
    ):
        raise ValueError(
            '執行設定尚未更新：關閉 10 / 20 / 25，再從本程式資料夾重新開啟'
        )
    if (engine / 'runtime/state/apl_replay.json').exists():
        raise ValueError(
            '此 data_root 已使用批次 03 模擬，不能混用手動投入；不會重設既有模型'
        )
    with file_lock(data / '.apl_manual_feed.lock'):
        state = load(state_path) if state_path.exists() else state
        day = status(engine, state, days)
        if day is None:
            return 0
        aoi_sent = day in state['aoi_days']
        if args.action == 'aoi' and aoi_sent:
            raise ValueError(
                '當日 AOI 已投入。等待 20 完成後，請執行 12 投入覆判'
            )
        if args.action == 'rs' and not aoi_sent:
            raise ValueError('請先執行 11 投入當日 AOI')
        time_key = 'capture_time' if args.action == 'aoi' else 'confirm_time'
        products = {
            row['product'] for row in records if row[time_key][:10] == day
        }
        counts = published_models(engine, products)
        print(
            '當日產品的已發布模型組數：'
            + json.dumps(counts, ensure_ascii=False)
        )
        if args.action == 'aoi' and products and not any(counts.values()):
            raise ValueError(
                '當日產品尚無可用模型。先用共用 02 提交申請，等待 25 完成建模'
            )
        if any(count == 0 for count in counts.values()):
            print(
                '注意：部分產品尚無模型；未建模元件依 JSON 的 unmodeled_policy 處理。'
            )
        if args.action == 'aoi' and state['rs_days']:
            print(
                '前一天的 20 推論與 25 更新必須先完成；若要啟用候選，先用 23 核准並等 25 發布。'
            )
        if args.action == 'rs':
            print(
                '請確認當天 AOI 已被 10 收完、20 推論完成，再投入歷史人工覆判。'
            )
        print(
            f'即將投入 {day} ' + ('AOI' if args.action == 'aoi' else '人工覆判')
        )
        if input('輸入 Y 投入；其他輸入取消：').strip().casefold() != 'y':
            print('已取消，沒有投入資料。')
            return 0
        destination = inbox(
            engine,
            runtime_settings,
            'aoi_source' if args.action == 'aoi' else 'rs_source',
        )
        result = release(records, args.action, day, destination, base, state)
        state[args.action + '_days'].append(day)
        state['releases'].append(dict(day=day, phase=args.action, **result))
        atomic_json(state_path, state)
        print(
            f'已投入 {day}：{result["documents"]} 份 XML（新增 {result["added"]} 份）'
        )
        print('收件位置：' + str(destination))
        print(
            '本程式只投入一天資料。請查看 10 / 20 / 25；不會自行跑下一天或核准候選。'
        )
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print('APL 手動投入失敗：' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
