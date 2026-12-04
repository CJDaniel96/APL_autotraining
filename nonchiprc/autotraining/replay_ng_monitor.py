"""Replay frozen July-model September results without inference or label leakage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from ng_monitor import Monitor, atomic_json, isolated_path, load_rows


def replay(source_root, output):
    output = isolated_path(output)
    sources = {}
    all_results = []
    for component in ('U374_2__solderlight', 'U375_2__solderlight'):
        source = (
            Path(source_root)
            / 'predictions_by_component'
            / (component + '.json')
        )
        original = source.read_bytes()
        sources[str(source)] = hashlib.sha256(original).hexdigest()
        data = json.loads(original)
        daily = defaultdict(list)
        for row in data['predictions']:
            daily[row['day']].append(row)
        monitor = Monitor(output / component / 'monitor')
        windows = []
        audit = dict(
            total=0,
            predicted_ng=0,
            confirmed_ok=0,
            confirmed_ng=0,
            overkill=0,
            underkill=0,
        )
        try:
            for date, rows in sorted(daily.items()):
                normalized = []
                for row in rows:
                    prediction = row['final_0725']
                    normalized.append(
                        dict(
                            product=row['product'],
                            component=component,
                            backend='subspacead',
                            model_version=prediction['version'],
                            decision_score=prediction['score'],
                            decision_threshold=prediction['threshold'],
                            decision=prediction['decision'],
                            decision_score_field='global_ratio',
                            map_version='v2.3',
                            path=row['copied_path'],
                            source_image_path=row['original_path'],
                            image_sha256=row['sha256'],
                            production_date=date,
                            station='T1',
                        )
                    )
                    audit['total'] += 1
                    audit['predicted_ng'] += prediction['decision'] == 'NG'
                    audit['confirmed_ok'] += row['label'] == 'OK'
                    audit['confirmed_ng'] += row['label'] == 'NG'
                    audit['overkill'] += (
                        row['label'] == 'OK' and prediction['decision'] == 'NG'
                    )
                    audit['underkill'] += (
                        row['label'] == 'NG' and prediction['decision'] == 'OK'
                    )
                path = output / component / 'inputs' / date / 'predictions.csv'
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('w', encoding='utf-8-sig', newline='') as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(normalized[0])
                    )
                    writer.writeheader()
                    writer.writerows(normalized)
                loaded, warnings = load_rows(
                    [path], station='T1', production_date=date
                )
                if warnings:
                    raise ValueError(warnings)
                window_time = date + 'T23:59:59+08:00'
                windows.extend(
                    monitor.ingest(
                        loaded, window_id=date, window_time=window_time
                    )
                )
                duplicate = monitor.ingest(
                    loaded, window_id=date, window_time=window_time
                )
                assert all(r['status'] == 'DUPLICATE_WINDOW' for r in duplicate)
            events = json.loads(
                (monitor.root / 'events.json').read_text(encoding='utf-8')
            )
            samples = []
            for event in events:
                payload = json.loads(
                    (
                        monitor.root
                        / 'events'
                        / event['event_id']
                        / 'event.json'
                    ).read_text(encoding='utf-8')
                )
                samples.extend(payload['samples'])
            all_results.append(
                dict(
                    component=component,
                    audit_only_ground_truth=audit,
                    windows=windows,
                    events=events,
                    event_count=len(events),
                    sample_count=len(samples),
                    copied_samples=sum(
                        s['copy_status'] == 'COPIED' for s in samples
                    ),
                    duplicate_replay_passed=True,
                    observations=monitor.db.execute(
                        'SELECT count(*) FROM observations'
                    ).fetchone()[0],
                )
            )
            assert audit['total'] == all_results[-1]['observations']
            assert source.read_bytes() == original
        finally:
            monitor.close()
    report = dict(
        source_files_sha256=sources,
        label_used_by_monitor=False,
        reran_inference=False,
        changed_source=False,
        results=all_results,
    )
    atomic_json(output / 'replay_report.json', report)
    lines = [
        '# 第一階段歷史回放',
        '',
        '使用七月最終模型對 2026-09-17 至 10-01 的既有分數；不重新推論，不把真實標籤送進監控。',
        '每個生產日視為一個交付批次；觸發時間代表每日回放粒度，不能據此宣稱即時偵測延遲。',
        '',
        '| 元件 | 總張數 | 判 NG | 已知 OK 誤報 | 已知 NG 漏檢 | 事件數 | 首次事件（UTC） | 抽樣／成功複製 |',
        '|---|---:|---:|---:|---:|---:|---|---:|',
    ]
    for result in all_results:
        a = result['audit_only_ground_truth']
        first = min((e['created_at'] for e in result['events']), default='無')
        lines.append(
            f"| {result['component']} | {a['total']} | {a['predicted_ng']} | {a['overkill']}/{a['confirmed_ok']} | {a['underkill']}/{a['confirmed_ng']} | {result['event_count']} | {first} | {result['sample_count']}/{result['copied_samples']} |"
        )
    lines += [
        '',
        '每批重送驗證通過，觀測筆數沒有增加。事件影像均為 UNKNOWN，不寫入訓練集。',
        '此回放證明兩個既有高誤報案例可被偵測；尚未證明跨產線的誤警率、即時延遲或自動重訓效果。',
        '偵測到判 NG 異常不代表能自行確認 overkill。完整資料和各日統計見 replay_report.json。',
    ]
    (output / '回放結果.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8'
    )
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='use a fresh output folder for a new evaluation',
    )
    args = parser.parse_args()
    report = replay(args.source_root, args.output)
    print(
        json.dumps(
            [
                {k: v for k, v in r.items() if k not in ('windows', 'events')}
                for r in report['results']
            ],
            ensure_ascii=False,
            indent=2,
        )
    )
