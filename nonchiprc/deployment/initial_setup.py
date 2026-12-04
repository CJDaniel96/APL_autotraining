"""One initial-training entrypoint for product selection and registration."""

from pathlib import Path
import time

from common import atomic, component_name, now, read, singleton


def initial_root(context, settings=None):
    settings = context.settings if settings is None else settings
    value = settings.get('initial_ok_root')
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError('initial_ok_root must be a nonempty path or null')
    root = context._source_path(value)
    if not root.is_dir():
        raise FileNotFoundError(f'Initial OK root does not exist: {root}')
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    if any(
        path.is_file() and path.suffix.lower() in extensions
        for path in root.iterdir()
    ):
        raise ValueError(
            'initial_ok_root must contain product folders, not image files; select the ok image level'
        )
    return root


def product_folder(context, folder, *, product=None):
    """A source is one product, never the shared multi-product container."""
    folder = context._source_path(folder)
    configured = context.settings.get('initial_ok_root')
    root = context._source_path(configured) if configured else None
    if folder.name.casefold() == 'ok image' or folder == root:
        raise ValueError(
            'initial_ok_source must be a product folder; set initial_ok_root for the ok image container'
        )
    product = component_name(product or context.product)
    if (
        folder.parent == root or folder.parent.name.casefold() == 'ok image'
    ) and folder.name.casefold() != product.casefold():
        raise ValueError(
            f'Initial OK folder belongs to {folder.name}, not product {product}'
        )
    return folder


def initial_sources(context):
    """List configured OK folders and siblings; never scan AOI inputs as OK."""
    owner = getattr(context, '_owner', context)
    settings = read(owner.root / 'config/deployment.json')
    root = initial_root(owner, settings)
    if root is not None:
        found = []
        for child in sorted(root.iterdir()):
            if child.is_dir():
                product = component_name(child.name)
                folder = owner._source_path(child)
                if folder.parent != root:
                    raise ValueError(
                        f'Initial product folder resolves outside initial_ok_root: {child}'
                    )
                found.append((product, str(folder)))
        return found
    entries = [(settings['product'], settings.get('initial_ok_source'))]
    entries += [
        (product, entry.get('initial_ok_source'))
        for product, entry in settings.get('products', {}).items()
    ]
    found = set()
    for product, source in entries:
        if not source:
            continue
        folder = owner._source_path(source)
        if folder.is_dir():
            found.add((component_name(product), str(folder)))
        if (
            folder.parent.name.casefold() == 'ok image'
            and folder.parent.is_dir()
        ):
            for sibling in folder.parent.iterdir():
                if sibling.is_dir():
                    found.add(
                        (
                            component_name(sibling.name),
                            str(owner._source_path(sibling)),
                        )
                    )
    return sorted(found)


def resolve_initial_folder(context, folder=None):
    if folder is not None:
        return str(product_folder(context, folder))
    context.resolve_sources()
    if (
        context.settings.get('initial_ok_root')
        and context.settings.get('source_mode', 'explicit_paths')
        == 'explicit_paths'
    ):
        root = initial_root(context)
        return str(product_folder(context, root / context.product))
    if context.settings.get('initial_ok_source'):
        return str(product_folder(context, context.source('initial_ok_source')))
    matches = [
        source
        for product, source in initial_sources(context)
        if product == context.product
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            'Multiple initial OK folders; choose one with 02 or --initial-ok-source'
        )
    raise ValueError(
        'No initial OK folder for this product; choose one with 02 or --initial-ok-source'
    )


def all_initial_sources(context):
    """One authoritative folder per product; never guess between deliveries."""
    choices = initial_sources(context)
    owner = getattr(context, '_owner', context)
    settings = read(owner.root / 'config/deployment.json')
    grouped = {}
    for product, folder in choices:
        grouped.setdefault(product, []).append(folder)
    selected = []
    for product, folders in sorted(grouped.items()):
        configured = (
            settings.get('products', {})
            .get(product, {})
            .get('initial_ok_source')
        )
        if not configured and product == settings['product']:
            configured = settings.get('initial_ok_source')
        configured = (
            str(context._source_path(configured)) if configured else None
        )
        if configured in folders:
            selected.append((product, configured))
        elif len(folders) == 1:
            selected.append((product, folders[0]))
        else:
            raise ValueError(
                f'{product} 有多個初始 OK 資料夾，請先用02單選確認來源，再選全部產品。'
            )
    if not selected:
        raise ValueError('No initial OK product folders found')
    return selected


def register_product(context, *, initial_ok_source=None, policy=None):
    """Persist metadata without changing the running receiver's input roots."""
    config = context.root / 'config/deployment.json'
    source = (
        str(context._source_path(initial_ok_source))
        if initial_ok_source is not None
        else None
    )
    with singleton(context.state / 'product_registration.lock'):
        settings = read(config)
        entry = settings.setdefault('products', {}).setdefault(
            context.product, {}
        )
        entry['production_config'] = str(
            context.config.relative_to(context.root)
        )
        if source is not None:
            entry['initial_ok_source'] = source
            if context.product == settings['product'] and not settings.get(
                'initial_ok_root'
            ):
                settings['initial_ok_source'] = source
        if policy is not None:
            entry['initial_ok_policy'] = policy
            if context.product == settings['product']:
                settings['initial_ok_policy'] = policy
        if settings != read(config):
            atomic(config, settings)


def choose_initial(context, *, ask=None, show=print):
    ask = input if ask is None else ask
    choices = initial_sources(context)
    show(
        '選擇要建立／補建初始模型的產品（只訓練缺少模型的元件；資料必須是已確認的 OK）：'
    )
    if context.settings.get('initial_ok_root'):
        show(
            '初始 OK 根目錄：'
            + str(context._source_path(context.settings['initial_ok_root']))
        )
    for index, (product, folder) in enumerate(choices, 1):
        show(f'  {index}. {product}\n     {folder}')
    show(
        '  A. 全部產品（依序處理，只補建缺少模型的元件）\n  0. 指定其他初始 OK 資料夾\n  Q. 離開'
    )
    while True:
        answer = ask('輸入產品編號：').strip()
        if answer.casefold() == 'q':
            return None
        if answer.casefold() == 'a':
            try:
                return all_initial_sources(context)
            except ValueError as exc:
                show(str(exc))
                continue
        if answer == '0':
            value = (
                ask('貼上該產品的初始 OK 資料夾完整路徑（Q 離開）：')
                .strip()
                .strip('"')
            )
            if value.casefold() == 'q':
                return None
            folder = context._source_path(value)
            if not folder.is_dir():
                show('資料夾不存在，請重新選擇。')
                continue
            root = context.settings.get('initial_ok_root')
            root = context._source_path(root) if root else None
            if folder.name.casefold() == 'ok image' or folder == root:
                show(
                    '此處請選產品資料夾；要處理根目錄的全部產品，請回選單輸入A。'
                )
                continue
            product = (
                folder.name
                if folder.parent.name.casefold() == 'ok image'
                or folder.parent == root
                else ask('輸入產品代號：').strip()
            )
            try:
                folder = product_folder(context, folder, product=product)
            except ValueError as exc:
                show(str(exc))
                continue
            return component_name(product), str(folder)
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        show('請輸入清單編號、A 全部產品，或 Q 離開。')


def watch_initial(request_path, *, show=print):
    """Observe the resident owner's receipt without taking its work lock."""
    from update_requests import TERMINAL

    labels = dict(
        QUEUED='等待常駐 25 處理',
        STARTED='初始建模中',
        COMPLETED='模型已驗證並啟用，可以推論',
        FAILED='建模失敗',
        SKIPPED='全部元件已有正式模型，無須建模',
        INTERRUPTED='建模已中斷',
        PUBLICATION_REJECTED='模型未通過啟用檢查',
    )
    show(
        '請保持 10／20／25 運行；25 負責建模與更新。此視窗會自動顯示結果，不需要另外執行 30。'
    )
    show('此視窗只查看常駐工作的進度；關閉此視窗不會取消已送出的申請。')
    previous = None
    while True:
        request = read(Path(request_path))
        key = request['status'], request.get('waiting')
        if key != previous:
            detail = request.get('waiting') or ''
            if request.get('candidate_ready'):
                detail = '已完成補建，等待23人工啟用'
            label = (
                '補建完成，等待23人工啟用'
                if request.get('candidate_ready')
                else labels.get(key[0], key[0])
            )
            show(f"{now()}  {request['product']}：{label} {detail}")
            previous = key
        if request['status'] in TERMINAL:
            if request['status'] not in {'COMPLETED', 'SKIPPED'}:
                raise RuntimeError(
                    'Initial training '
                    + request['status']
                    + ': '
                    + str(request.get('error') or request_path)
                )
            return dict(request, request=str(request_path))
        time.sleep(0.5)


def watch_initial_many(requests, *, show=print):
    """Observe all queued receipts, keeping other products visible after one failure."""
    from update_requests import TERMINAL

    show(
        '全部產品已完成檢查並送出所需申請；25會依序處理。關閉此視窗不會取消已送出的申請。'
    )
    previous = {}
    labels = dict(
        QUEUED='等待25',
        STARTED='建模中',
        COMPLETED='已發布',
        SKIPPED='全部已有模型，略過',
    )
    while True:
        complete = True
        for request in requests:
            if request.get('request'):
                request.update(read(Path(request['request'])))
            key = (request['status'], request.get('waiting'))
            if previous.get(request['product']) != key:
                detail = request.get('waiting') or request.get('error') or ''
                label = (
                    '補建完成，待23啟用'
                    if request.get('candidate_ready')
                    else labels.get(key[0], key[0])
                )
                show(f"{now()}  {request['product']}：{label} {detail}")
                previous[request['product']] = key
            complete = complete and request['status'] in TERMINAL
        if complete:
            return requests
        time.sleep(0.5)
