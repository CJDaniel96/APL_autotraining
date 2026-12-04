"""Best-effort event summaries; no business decisions, database writes or image scans."""

from datetime import datetime
import json
from pathlib import Path
import time
from common import TAIPEI, read

PREFIX = '__KS_STATUS__'
TERMINAL = {
    'CANDIDATE_READY',
    'PUBLISHED',
    'SKIPPED',
    'FAILED',
    'EXPIRED',
    'INTERRUPTED',
    'PUBLICATION_REJECTED',
}


def attach(context, role):
    owner = getattr(context, '_owner', context)
    owner._status_console = StatusConsole(context, str(role))
    return owner._status_console


def notify(context, event, *args, **kwargs):
    ui = getattr(getattr(context, '_owner', context), '_status_console', None)
    if ui is not None:
        try:
            getattr(ui, event)(*args, **kwargs)
        except Exception:
            # Display failures must never fail an inference, delivery or update.
            pass


class StatusConsole:

    def __init__(self, context, role, *, clock=None, output=None, interval=10):
        self.context, self.role = context, role
        self.clock = clock or time.monotonic
        self.output = output or print
        self.interval = interval
        self.changed = {}
        self.rs_buffer, self.aoi_buffer = [], [0, 0]
        self.rs_last = self.aoi_last = float('-inf')
        self.pending, self.rs_issues = [], []
        self.burst = None
        self.last_product = None
        self.waiting_products = {}
        self.jobs = {}
        self.active_jobs = set()
        self.tail = {}

    def emit(self, event, text):
        stamp = datetime.now(TAIPEI).strftime('%H:%M:%S')
        try:
            self.output(f'{stamp} [{self.role}][{event}] {text}', flush=True)
        except (OSError, UnicodeError):
            pass

    def change(self, key, signature, event, text, *, interval=0):
        previous, when = self.changed.get(key, (None, float('-inf')))
        if signature != previous and self.clock() - when >= interval:
            self.emit(event, text)
            self.changed[key] = (signature, self.clock())

    def receiver_start(self):
        self.emit('啟動', '接收端已啟動，監看影像/XML及RS')
        self.emit('來源', f'AOI：{self.context.source("aoi_source")}')
        # Display the configured RS path without resolving/touching a slow UNC
        # share on the AOI owner's startup path.
        self.emit('來源', f'RS：{self.context.settings.get("rs_source", "")}')
        state = read(self.context.state / 'receiver.json', {})
        self.emit(
            '既有資料',
            f'已保存RS：{state.get("rs_record_count",0)}筆；相同紀錄重送會去重',
        )
        self.emit('等待', '等待新影像、XML或RS；有事件才顯示')
        from light_policy import selected

        self.emit(
            '光源',
            '、'.join(selected(self.context.settings))
            + '；依產品/元件/光源分開使用模型',
        )
        self.emit(
            '收件策略',
            '增量收件；已收件或異常結案的歷史XML不再定期重讀，缺檔只在短期內重試',
        )
        self.emit(
            '收件分工',
            'AOI立即收件；RS獨立背景接收，沿用既有進度，不等待RS才推論',
        )
        if self.context.settings.get('unmodeled_policy') == 'skip_at_receive':
            self.emit(
                '模型策略',
                '依產品/元件接收：無模型略過、不複製、不補推；有模型元件照常處理',
            )

    def worker_start(self):
        self.emit('啟動', '常駐Worker已啟動，檢查未完成工作後繼續處理')
        if getattr(self.context, '_inference_only', False):
            self.emit(
                '分工',
                '20 僅處理推論、抽樣與XML回填；初始建模／更新請保持25運行',
            )
        products = self.context.settings.get('products', {}) or {
            self.context.product: {}
        }
        for product, options in products.items():
            config = self.context.root / (
                options.get('production_config') or 'config/production_ks.json'
            )
            raw = read(config, {})
            model_root = Path(
                raw.get('paths', {}).get('model_root', '../runtime/models')
            )
            if not model_root.is_absolute():
                model_root = config.parent / model_root
            registry = read(model_root / 'model_registry.json', {})
            count = sum(
                bool(unit.get('active_version'))
                for unit in registry.get('models', {}).values()
                if unit.get('identity', {}).get('product') == product
            )
            self.emit('模型', f'{product}：{count}個Active模型；需要時載入')
        from rs_feedback import options

        options(self.context.settings)
        from candidate_control import description

        self.emit(
            '設定',
            description(self.context.settings)
            + '，23人工啟用；推論處理速度含抽樣及結果輸出，不含等資料',
        )
        from common import gpu_policy

        policy = gpu_policy(self.context.settings)
        self.emit(
            'GPU設定',
            'concurrent：推論與更新可同時使用GPU；不因推論排隊而擋住訓練'
            if policy == 'concurrent'
            else 'cooperative：GPU輪流使用；推論積壓時背景訓練等待',
        )
        self.emit('日誌', str(self.context.runtime / 'logs'))

    def receiver_polling(self):
        self.change(
            'receiver-polling',
            True,
            '監看備援',
            '檔案通知無法使用，改以定期掃描接收',
        )

    def delivery_closed(self, source, status, error, views):
        label = '缺少光源' if status == 'NO_VIEW' else '收件異常結案'
        self.emit(
            label,
            f'{Path(source).name}；選擇光源={"、".join(views)}；{error}；已留存紀錄，不再持續重試',
        )

    def missing_light_refs(self, meta):
        from collections import Counter

        counts = Counter(
            view for row in meta['missing_views'] for view in row['views']
        )
        detail = '、'.join(
            f'{view}：{count}個元件無引用'
            for view, count in sorted(counts.items())
        )
        self.emit(
            '缺少光源',
            f'{meta["product"]}；{Path(meta["xml"]).name}；{detail}；其餘有引用且有模型的光源照常推論',
        )

    def receiver_timing(self, row):
        self.change(
            'receiver-timing',
            (row['selection_seconds'], row['scan_seconds'], row['created']),
            '收件耗時',
            f"整理通知{row['selection_seconds']:.2f}秒；檢查/快照/排隊{row['scan_seconds']:.2f}秒；本輪新增{row['created']}份XML",
            interval=self.interval,
        )

    def receiver_progress(self, checked, total, batches, elapsed):
        self.emit(
            '收件進度',
            f'已檢查{checked}/{total}份XML，已排入{batches}份；本輪{elapsed:.1f}秒',
        )

    def updater_start(self):
        self.emit(
            '啟動', '更新常駐服務已啟動；獨立處理初始建模、重訓、校準與驗證'
        )
        from rs_feedback import options

        options(self.context.settings)
        from candidate_control import description

        self.emit(
            '設定',
            description(self.context.settings) + '；23人工啟用，20持續推論',
        )
        if self.context.settings.get('model_retention', {}).get('enabled'):
            self.emit(
                '權重保存',
                '淘汰版本輪列清單；同元件下輪成功更新後分批清理；保護初始/現役/候選/工作依賴',
            )
        self.emit('日誌', str(self.context.runtime / 'background_updates'))
        self.emit(
            '等待', '等待02初始建模、每日候選更新或23啟用請求；有事件才顯示'
        )

    def publication_wait(self):
        self.change(
            'publication_wait',
            'waiting',
            '版本切換',
            '目前XML已完成，等待新版本發布後繼續',
        )

    def updater_cycle(self, outcomes):
        for row in outcomes:
            status = row.get('status', '')
            if status == 'MODEL_RETENTION' and row.get('removed_links'):
                self.emit(
                    '權重清理',
                    f"移除{row['removed_links']}個舊權重連結；釋放權重內容{row['reclaimed_payload_bytes']/1024**2:.2f}MB；{row['seconds']:.2f}秒",
                )
            elif status == 'MODEL_RETENTION_ERROR':
                self.change(
                    'retention-error',
                    row.get('error'),
                    '權重清理略過',
                    str(row.get('error')),
                    interval=30,
                )
            if status.startswith('RS_FEEDBACK_'):
                days = ' → '.join(row.get('dates', []))
                text = (
                    f'{row.get("product", "")}：{days}；新增{row.get("rows",0)}筆回饋'
                    f'，含較早日期補送{row.get("late_rows",0)}筆'
                )
                if row.get('unfinished_inference'):
                    text += (
                        f'；等待{row["unfinished_inference"]}份已排隊XML完成'
                    )
                if row.get('error'):
                    text += '；' + row['error']
                if status == 'RS_FEEDBACK_STARTED':
                    text += '；已開始，共用一份工作副本，全部驗證後發布'
                self.change(
                    ('rs-feedback', row.get('product')),
                    (
                        status,
                        days,
                        row.get('rows'),
                        row.get('unfinished_inference'),
                        row.get('error'),
                    ),
                    'RS更新',
                    text,
                )
            elif status.startswith(('UPDATE_REQUEST_', 'BOOTSTRAP_REQUEST_')):
                if status.endswith('_IO_RETRY'):
                    self.change(
                        ('request-io', row['request_id']),
                        row.get('error'),
                        '申請檔案重試',
                        f"{row.get('product') or row['request_id']}：暫時無法存取申請檔；保留原狀態，{row['retry_seconds']}秒後重試",
                        interval=30,
                    )
                else:
                    self.emit(
                        '請求',
                        f'{row.get("product", "")}：{status}'
                        + (f'；{row["error"]}' if row.get('error') else ''),
                    )
            elif status == 'WAITING_BATCH_BOUNDARY':
                self.change(
                    'publication',
                    row.get('job'),
                    '等待發布',
                    '等待20完成目前XML，再切換模型',
                )
            elif status == 'UPDATE_RECOVERY_VALIDATION_ONLY':
                self.emit(
                    '接續更新',
                    f"{row['product']}：沿用已完成的重訓與校準，只接續驗證及發布",
                )
            elif 'RECOVERY' in status or status == 'UPDATE_REJECTED':
                self.emit(
                    '恢復狀態',
                    status + (f'；{row["error"]}' if row.get('error') else ''),
                )

    def fixed_test(self, receipt):
        if receipt['status'] == 'RUNNING':
            self.emit(
                '固定測試',
                f"{receipt['product']}／{receipt['review_date']}：更新後重測固定集；20繼續推論",
            )
        elif receipt['status'] == 'COMPLETED':
            r = receipt['result']
            self.emit(
                '固定測試完成',
                f"{r['review_date']}：正確率{r['accuracy_pct']:.2f}%，Overkill {r['false_ng']}/{r['ok']}，Underkill {r['missed_ng']}/{r['ng']}；報表：{receipt['report']}",
            )
        else:
            self.emit(
                '固定測試狀態',
                f"{receipt['status']}；{receipt.get('error', '')}；日誌：{receipt['log']}",
            )

    def rs_received(
        self, filename, added, duplicates, errors, incomplete, total
    ):
        self.rs_buffer.append(
            (filename, added, duplicates, errors, incomplete, total)
        )
        self.tick()

    def received(self, batches, images, pending, rs_issues):
        self.aoi_buffer[0] += batches
        self.aoi_buffer[1] += images
        self.pending, self.rs_issues = pending, rs_issues
        self.tick()

    def unmodeled_skipped(self, product, images):
        # Aggregate the burst rather than printing for every skipped panel.
        key = ('no-model-count', product)
        total = getattr(self, '_no_model_counts', {})
        self._no_model_counts = total
        total[product] = total.get(product, 0) + images
        self.change(
            key,
            total[product],
            '無模型略過',
            f'{product}：本次執行累計略過{total[product]}張；不複製、不等待補推',
            interval=self.interval,
        )

    def tick(self, *, force=False):
        current = self.clock()
        if self.rs_buffer and (
            force or current - self.rs_last >= self.interval
        ):
            rows, self.rs_buffer = self.rs_buffer, []
            names = list(dict.fromkeys(row[0] for row in rows))
            added, duplicates, errors = (
                sum(row[index] for row in rows) for index in (1, 2, 3)
            )
            suffix = '；尚有未完成的文字行，繼續等待' if rows[-1][4] else ''
            self.emit(
                'RS接收',
                f'{names[0]}'
                + (f'等{len(names)}個檔案' if len(names) > 1 else '')
                + f'：新增{added}筆、重複{duplicates}筆、格式錯誤{errors}筆；累計{rows[-1][5]}筆'
                + suffix,
            )
            self.rs_last = current
        if self.aoi_buffer[0] and (
            force or current - self.aoi_last >= self.interval
        ):
            self.emit(
                'AOI接收',
                f'新增{self.aoi_buffer[0]}份XML、{self.aoi_buffer[1]}張影像，已排入佇列',
            )
            self.aoi_buffer, self.aoi_last = [0, 0], current
        if self.role == '10':
            reasons = sorted(
                set(str(row.get('error', '')) for row in self.pending)
            )
            signature = (
                len(self.pending),
                tuple(reason.split(':')[0] for reason in reasons),
            )
            previous = self.changed.get('pending')
            if self.pending:
                detail = reasons[0][:150] if reasons else '檔案尚未就緒'
                self.change(
                    'pending',
                    signature,
                    '檔案未就緒',
                    f'{len(self.pending)}份XML保留待確認；{detail}',
                    interval=self.interval,
                )
            elif previous and previous[0][0]:
                self.change(
                    'pending',
                    signature,
                    '檔案就緒',
                    '先前等待的檔案已處理，或已從來源移除',
                    interval=self.interval,
                )
            issues = tuple(
                (row.get('source'), row.get('line'), row.get('error'))
                for row in self.rs_issues
            )
            if issues:
                self.change(
                    'rs_issues',
                    issues,
                    'RS格式錯誤',
                    f'{len(issues)}筆待修正；更新將被阻擋；詳見receiver.json',
                    interval=30,
                )
            elif self.changed.get('rs_issues', (None,))[0]:
                self.change('rs_issues', (), 'RS恢復', 'RS格式問題已排除')

    def waiting_models(self, product, missing):
        key = tuple(missing)
        if self.waiting_products.get(product) != key:
            self.emit(
                '等待模型',
                f'{product}：缺{len(missing)}個元件模型，影像已保留；新產品請執行02',
            )
            self.waiting_products[product] = key

    def inference_begin(self, manifest):
        self.changed.pop('publication_wait', None)
        product = manifest['product']
        if self.burst and self.burst['product'] != product:
            self.flush_inference()
        if product in self.waiting_products:
            self.emit('模型就緒', f'{product}：繼續處理先前等待的影像')
            del self.waiting_products[product]
        if self.last_product is not None and self.last_product != product:
            self.emit('切換產品', f'{self.last_product} → {product}')
        if self.burst is None:
            self.burst = dict(
                product=product,
                batches=0,
                images=0,
                seconds=0,
                last=self.clock(),
            )
            self.emit(
                '推論開始',
                f'{product}；XML={Path(manifest["xml"]).name}；{len(manifest["images"])}張影像',
            )
        self.last_product = product
        self.changed.pop('wait', None)

    def inference_complete(self, manifest, elapsed):
        if self.burst is None:
            self.inference_begin(manifest)
        self.burst['batches'] += 1
        self.burst['images'] += len(manifest['images'])
        self.burst['seconds'] += elapsed
        if self.clock() - self.burst['last'] >= self.interval:
            self.emit('推論進度', self.inference_text())
            self.burst['last'] = self.clock()

    def inference_text(self):
        value = self.burst
        fps = value['images'] / value['seconds'] if value['seconds'] else 0
        return (
            f'{value["product"]}：已完成{value["batches"]}份XML、{value["images"]}張；'
            f'處理{value["seconds"]:.2f}秒，{fps:.2f} FPS（含抽樣/XML回填）'
        )

    def flush_inference(self):
        if self.burst and self.burst['batches']:
            self.emit('推論完成', self.inference_text())
        self.burst = None

    def inference_error(self, product, batch_id, error):
        self.emit(
            '推論異常',
            f'{product}／{batch_id[:12]}：{error}；詳見logs/infer_{batch_id}.log',
        )

    def cycle(self, outcomes, counts):
        for row in outcomes:
            status = row.get('status', '')
            if status.startswith(('UPDATE_REQUEST_', 'BOOTSTRAP_REQUEST_')):
                text = {
                    'STARTED': '已開始處理',
                    'COMPLETED': '本次請求已完成',
                    'EXPIRED': '已超過更新時段',
                    'FAILED': '處理失敗',
                    'SKIPPED': '無新增可更新資料',
                    'INTERRUPTED': '工作中斷',
                }.get(status.split('REQUEST_')[-1], status)
                self.emit(
                    '更新請求',
                    f'{row.get("product","")}：{text}'
                    + (f'；{row["error"]}' if row.get('error') else ''),
                )
            elif 'RECOVERY' in status or status in {
                'UPDATE_REJECTED',
                'XML_RECOVERY_FAILED',
            }:
                self.emit(
                    '恢復狀態',
                    f'{status}；{row.get("batch_id",row.get("product",""))}'
                    + (f'；{row["error"]}' if row.get('error') else ''),
                )
        active = bool(self.active_jobs)
        pending = sum(
            counts.get(key, 0)
            for key in ('QUEUED', 'RUNNING', 'WAITING_MODELS')
        )
        if pending == 0:
            self.flush_inference()
            key = 'updating' if active else 'idle'
            idle = (
                '目前沒有待處理工作，等待新影像'
                if getattr(self.context, '_inference_only', False)
                else '目前沒有待處理工作，等待新影像或更新請求'
            )
            self.change(
                'wait',
                key,
                '等待',
                '推論佇列已清空；背景更新仍在進行' if active else idle,
            )
        elif counts.get('WAITING_MODELS') and not counts.get('QUEUED'):
            self.change(
                'wait',
                'models',
                '等待模型',
                f'{counts["WAITING_MODELS"]}份XML已保留，等待對應產品模型',
            )
        self.tick()

    def update_job(self, job):
        identifier, status = (
            job.get('id', job.get('directory', '')),
            job['status'],
        )
        old = self.jobs.get(identifier)
        if old is None and status in TERMINAL and not job.get('recoverable'):
            self.jobs[identifier] = status
            return  # Historical completed jobs are not new work.
        self.jobs[identifier] = status
        if status not in TERMINAL or job.get('recoverable'):
            self.active_jobs.add(identifier)
        else:
            self.active_jobs.discard(identifier)
        product = job['product']
        if old != status:
            label = '初始建模' if job.get('kind') == 'bootstrap' else '更新'
            if status in {'PREPARING', 'RUNNING'}:
                days = (
                    ' → '.join(job['feedback_dates'])
                    if job.get('kind') == 'rs_feedback'
                    else job.get('review_date') or '初始OK資料'
                )
                self.emit(
                    label + '開始',
                    f'{product}；指定日期={days}；使用已凍結資料',
                )
                self.emit(
                    '更新日誌', str(Path(job['directory']) / 'update.log')
                )
                if job.get('kind') == 'bootstrap':
                    self.emit(
                        '建模範圍',
                        f"{product}：只建立 {len(job.get('training_components',job.get('initial_request',{}).get('expected_components',[])))} 個缺少模型的元件",
                    )
                    self.emit(
                        '模型狀態',
                        '既有元件繼續使用原模型；新元件驗證發布後，20才可處理新收影像',
                    )
                else:
                    self.emit(
                        '模型狀態',
                        '推論沿用產線現役模型；候選驗證完成後等待23人工啟用',
                    )
            elif status == 'READY':
                self.emit(
                    '驗證完成',
                    f'{product}：'
                    + (
                        '等待保存候選，不切換產線'
                        if job.get('candidate_mode')
                        else '等待XML批次邊界啟用'
                    ),
                )
            elif status == 'CANDIDATE_READY':
                self.read_update_log(job, force=True)
                self.emit(
                    '候選完成',
                    f'{product}：已驗證並保存，背景將接續此版本；產線版本未變，請用23核准啟用',
                )
            elif status == 'PUBLISHED':
                self.read_update_log(job, force=True)
                self.emit(label + '完成', f'{product}：本輪驗證結果已啟用')
                waits = (
                    job.get('validation', {})
                    .get('known_ng', {})
                    .get('waiting_components', [])
                )
                for row in waits[:8]:
                    self.emit(
                        '等待樣本',
                        f"{product}/{row['component']}：{row['ok_count']}/{row['required_ok']} OK、{row['ng_count']}/{row['required_ng']} NG；沿用原模型與Threshold，有新增有效樣本再處理",
                    )
                if len(waits) > 8:
                    self.emit(
                        '等待樣本',
                        f'共{len(waits)}個元件待累積；其餘明細見校準紀錄',
                    )
            elif status == 'SKIPPED':
                self.emit(
                    label + '略過', f'{product}：沒有新增可用資料，維持目前模型'
                )
            elif status in TERMINAL:
                self.emit(
                    label + '狀態',
                    f'{product}：{status}；{job.get("error",job.get("recovery_error","請查看更新日誌"))}',
                )
        if status not in TERMINAL:
            self.read_update_log(job)

    def read_update_log(self, job, *, force=False):
        path = Path(job['directory']) / 'update.log'
        state = self.tail.setdefault(
            str(path),
            dict(
                offset=0,
                buffer=b'',
                read_at=float('-inf'),
                print_at=float('-inf'),
                signature=None,
                latest=None,
                printed=None,
            ),
        )
        current = self.clock()
        if not force and current - state['read_at'] < 1:
            return
        state['read_at'] = current
        if path.is_file():
            with path.open('rb') as stream:
                stream.seek(state['offset'])
                data = stream.read(262144)
                state['offset'] = stream.tell()
            pieces = (state['buffer'] + data).split(b'\n')
            state['buffer'] = pieces.pop()[-65536:]
            for raw in pieces:
                marker = raw.find(PREFIX.encode())
                if marker < 0:
                    continue
                try:
                    event = json.loads(
                        raw[marker + len(PREFIX) :].decode('utf-8')
                    )
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict) or not isinstance(
                    event.get('phase'), str
                ):
                    continue
                signature = (event.get('phase'), event.get('scope'))
                if signature != state['signature']:
                    self.flush_progress(job, state, current)
                    state['latest'] = event
                    self.flush_progress(job, state, current)
                    state['signature'] = signature
                state['latest'] = event
        if state['latest'] and (
            force or current - state['print_at'] >= self.interval
        ):
            self.flush_progress(job, state, current)

    def flush_progress(self, job, state, current):
        event = state['latest']
        if event is not None and event != state['printed']:
            self.emit('更新進度', self.progress_text(job, event))
            state['printed'], state['print_at'] = dict(event), current

    @staticmethod
    def progress_text(job, event):
        text = f'{job["product"]}：{event.get("phase","處理中")}'
        if event.get('total') is not None:
            text += f' {event.get("completed",0)}/{event["total"]}' + str(
                event.get('unit', '')
            )
        if event.get('detail'):
            text += '；' + str(event['detail'])
        return text

    def database_issue(self, error, delay):
        self.change(
            'database',
            (str(error), delay),
            '資料庫重試',
            f'暫時無法存取：{error}；{delay}秒後重新連線；工作已保留',
            interval=30,
        )

    def database_recovered(self):
        self.emit('恢復', '資料庫連線恢復，繼續處理')
        self.changed.pop('database', None)

    def request_waiting(self, request):
        reason = request.get('waiting', 'QUEUED')
        text = {
            'NO_CONFIRMED_LABELS': '等待指定日期、可配對影像的RS',
            'DEFERRED_MEMORY': '等待可用記憶體',
            'BACKGROUND_BUSY': '等待前一輪更新完成',
            'ALREADY_RUNNING': '該產品已有更新進行中',
        }.get(reason, reason)
        self.change(
            ('request', request['request_id']),
            reason,
            '更新等待',
            f'{request["product"]}；日期={request.get("review_date","初始建模")}；{text}',
        )
