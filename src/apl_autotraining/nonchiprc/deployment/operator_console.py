"""Resident, idle-on-input operator console. Requests are executed only by 25."""

import argparse
import json
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import Context, read
from apl_autotraining.nonchiprc.registry.candidate_control import (
    description,
    list_candidates,
    options,
    submit,
)


def show_rows(rows):
    for number, row in enumerate(rows, 1):
        model = sum(r['kind'] == '模型與門檻' for r in row['changes'])
        print(
            f"{number}. {row['product']}：{len(row['changes'])} 個元件待啟用，"
            f"模型變動 {model}、僅門檻 {len(row['changes'])-model}；完成 {row['ready_at']}"
        )


def menu(context, ask=input):
    while True:
        # Re-read small settings/receipts only when the operator interacts.
        context.settings = read(context.root / 'config/deployment.json')
        options(context.settings)
        rows = list_candidates(context)
        print(
            f'\n{description(context.settings)}；'
            f'有 {len(rows)} 個產品存在待啟用變更。'
        )
        print(
            '1. 全部啟用最新合格版本\n2. 選擇指定產品啟用\n3. 查看更新／啟用進度\n4. 重新整理\n0. 離開'
        )
        try:
            answer = ask('選擇：').strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if answer == '0':
            return 0
        if answer == '4':
            continue
        if answer == '3':
            heartbeat = read(context.state / 'updater_heartbeat.json', {})
            print(json.dumps(heartbeat, ensure_ascii=False, indent=2))
            from apl_autotraining.nonchiprc.training.update_job_index import (
                request_index,
            )

            for path, request in request_index(
                context, context.state / 'activation_requests'
            ).jobs(active_only=True):
                if request.get('status') in {'QUEUED', 'STARTED', 'FAILED'}:
                    print(
                        request['product'],
                        request['status'],
                        request.get('error', ''),
                    )
            continue
        if answer not in {'1', '2'}:
            continue
        if not rows:
            print('目前沒有待啟用變更。')
            continue
        selected = rows
        if answer == '2':
            keyword = (
                ask('輸入產品關鍵字（Enter 顯示全部）：').strip().casefold()
            )
            filtered = [r for r in rows if keyword in r['product'].casefold()]
            show_rows(filtered)
            choice = ask('輸入編號，例如 1,3,5；A 全選；Enter 返回：').strip()
            if not choice:
                continue
            try:
                selected = (
                    filtered
                    if choice.casefold() == 'a'
                    else [
                        filtered[int(i.strip()) - 1]
                        for i in choice.split(',')
                        if i.strip().isdigit()
                        and 1 <= int(i.strip()) <= len(filtered)
                    ]
                )
            except (ValueError, IndexError):
                print('編號不正確。')
                continue
        selected = list({r['product']: r for r in selected}.values())
        if not selected:
            continue
        show_rows(selected)
        if (
            ask(f'提交以上 {len(selected)} 個產品的啟用請求？輸入 Y 確認：')
            .strip()
            .casefold()
            != 'y'
        ):
            continue
        try:
            ids = submit(context, selected)
        except (OSError, ValueError) as exc:
            print('未提交：' + str(exc))
            continue
        print(
            f'已提交 {len(ids)} 個啟用請求；請保持 25 運行。這裡不會訓練或掃描 RS。'
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    context = Context(args.root)
    if args.list:
        print(
            json.dumps(list_candidates(context), ensure_ascii=False, indent=2)
        )
        return 0
    return menu(context)


if __name__ == '__main__':
    raise SystemExit(main())
