"""KS acquisition and feedback parsing for the line adapter."""

from __future__ import annotations
from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from common import component_name, digest, sha
from adapter_contract import identity, timestamp
from line_adapter import NoViewReferences
from adapters.grouping import SHARED, PER_BOARD, model_key

source_pattern = '*.xml'
collection_schema = 2
LIGHT = re.compile(r'_(side|top)\.(jpg|jpeg|png|bmp|tif|tiff)$', re.I)
supported_groupings = (SHARED, PER_BOARD)


def is_acquisition_file(name):
    return str(name).lower().endswith('.xml')


def parse_panel(
    xml, product=None, views=('side',), grouping=SHARED, *, image_root=None
):
    if grouping not in supported_groupings:
        raise ValueError(f'KS grouping must be one of {supported_groupings}')
    from light_policy import selected

    views = selected({'view': views if isinstance(views, str) else list(views)})
    root = ET.parse(xml).getroot()
    image_root = (
        Path(image_root).resolve()
        if image_root is not None
        else xml.parent.resolve()
    )
    detected = component_name(root.get('cModel', '').strip())
    if product is not None and detected != product:
        return None
    product = detected
    delivery_id = root.get('Carrier', '').strip()
    if not delivery_id:
        raise ValueError('KS Panel is missing Carrier for result delivery')
    match = re.search(r'_(\d{14})\.xml$', xml.name, re.I)
    timestamp = (
        match.group(1)
        if match
        else re.sub(r'\D', '', root.get('fdate', ''))[:14]
    )
    if not re.fullmatch(r'\d{14}', timestamp):
        raise ValueError('Missing capture timestamp')
    from datetime import datetime

    datetime.strptime(timestamp, '%Y%m%d%H%M%S')
    station = root.get('StationId', '').strip()
    if not station:
        raise ValueError('Missing StationId')
    rows, identities, sources, missing = [], set(), set(), []
    for board in root.findall('.//Board'):
        index = component_name(board.get('imulti', ''))
        if not index.isdigit():
            raise ValueError('KS board index must be numeric')
        index = str(int(index))
        for comp in board.findall('./Component'):
            physical = component_name(comp.get('CompName', ''))
            identity = re.fullmatch(r'(.+)_(\d+)', physical)
            if not identity or str(int(identity.group(2))) != index:
                raise ValueError(
                    f'KS component/board mismatch: {physical}, {index}'
                )
            base = identity.group(1).upper()
            present = set()
            for image in comp.findall('./CompImage/Image'):
                for attribute in ('PicPath1', 'PicPath2'):
                    name = (
                        image.get(attribute, '')
                        .replace('\\', '/')
                        .rsplit('/', 1)[-1]
                    )
                    light = re.search(
                        r'_(side|top)\.(jpg|jpeg|png|bmp|tif|tiff)$', name, re.I
                    )
                    if not light or light[1].lower() not in views:
                        continue
                    view = light[1].lower()
                    present.add(view)
                    source = (image_root / name).resolve()
                    if source.parent != image_root:
                        raise ValueError('Image path escapes panel folder')
                    key = (base, index, name.casefold())
                    if key in identities:
                        continue
                    if str(source).casefold() in sources:
                        raise ValueError(
                            'One image is assigned to multiple components'
                        )
                    identities.add(key)
                    sources.add(str(source).casefold())
                    rows.append(
                        dict(
                            base=base,
                            physical_component=physical,
                            board=index,
                            component=model_key(base, index, view, grouping),
                            source=str(source),
                            original_name=name,
                        )
                    )
            if set(views) - present:
                missing.append(
                    dict(
                        board=index,
                        physical_component=physical,
                        views=sorted(set(views) - present),
                    )
                )
    meta = dict(
        product=product,
        delivery_id=delivery_id,
        station=station,
        rs_station=re.sub(r'-[TB]$', '', station),
        timestamp=timestamp,
        production_date=f'{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}',
        xml=str(xml.resolve()),
        images=rows,
    )
    meta['rs_identity'] = xml_identity(root)
    if not rows:
        raise NoViewReferences(meta, views)
    if views != ('side',) or missing:
        meta.update(selected_views=list(views), missing_views=missing)
    return meta


def parse_review_line(raw, source, line_number, received_at):
    # Compatibility hook for older callers; review syntax belongs to KS RS.
    from rs_adapters.ks import parse_line

    return parse_line(raw, source, line_number, received_at)


def scan_feedback(context, state):
    from rs_adapters.ks import scan_legacy

    return scan_legacy(context, state)


def output_enabled(context):
    from txt_export import settings

    return settings(context) is not None


def export_skipped(context, meta, xml_stamp):
    from txt_export import export_skipped as publish

    return publish(context, meta, xml_stamp)


def export_completed(context, manifest_path, dry_run=False):
    from txt_export import export_completed as export_txt
    from xml_export import export_completed as export_xml

    txt = export_txt(context, manifest_path, dry_run=dry_run)
    if txt['status'] == 'WAITING_INFERENCE':
        return dict(status='WAITING_INFERENCE', txt=txt)
    xml = export_xml(context, manifest_path, dry_run=dry_run)
    if xml['status'] == 'WAITING_INFERENCE':
        return dict(status='WAITING_INFERENCE', txt=txt, xml=xml)
    return dict(status='EXPORTED', txt=txt, xml=xml)


def output_complete(context, batch_id):
    from common import read
    from txt_export import settings as txt_settings
    from xml_export import settings as xml_settings

    txt = read(context.state / 'txt_exports' / (batch_id + '.json'), {})
    xml = read(context.state / 'xml_exports' / (batch_id + '.json'), {})
    return (
        txt_settings(context) is None or txt.get('status') == 'COMPLETED'
    ) and (xml_settings(context) is None or xml.get('status') == 'COMPLETED')


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
NAME = re.compile(r'(.+)@(\d+)_(.+)_(top|side)\.[^.]+$', re.I)


def discover(source_root, product):
    root = Path(source_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'KS delivery root does not exist: {root}')
    ok, aoi = [], []
    # Inspect delivery containers only, not every image/panel below the exports.
    for current, dirs, _files in os.walk(root):
        path = Path(current)
        depth = len(path.relative_to(root).parts)
        if path.name.casefold() == 'ok image' and (path / product).is_dir():
            ok.append(path / product)
            dirs[:] = []
        elif path.name.casefold() == 'hlaoi_shopfloor_exports_usi_tw':
            aoi.append(path)
            dirs[:] = []
        elif depth >= 4:
            dirs[:] = []
    if len(ok) != 1 or len(aoi) != 1:
        raise ValueError(
            f'Expected one OK folder for {product} and one AOI export root; '
            f'found OK={list(map(str, ok))}, AOI={list(map(str, aoi))}'
        )
    rs = ok[0].parent.parent / 'RS'
    # RS is allowed to arrive after images and after initial model preparation.
    return dict(
        ks_source_root=str(root),
        ok_source=str(ok[0]),
        aoi_source=str(aoi[0]),
        rs_source=str(rs),
    )


def _unique_initial_names(rows, source_keys):
    """Keep existing names; disambiguate only collisions from distinct sources."""
    counts = Counter(row['relative'].casefold() for row in rows)
    used = {name for name, count in counts.items() if count == 1}
    renamed = 0
    for row, source_key in zip(rows, source_keys):
        if counts[row['relative'].casefold()] == 1:
            continue
        destination = Path(row['relative'])
        match = NAME.fullmatch(destination.name)
        # Insert into the label portion, preserving component, board and light.
        split = match.start(4) - 1
        token = digest(['initial-ok-filename-v1', source_key])
        for length in (12, 16, 24, 32, 64):
            name = (
                destination.name[:split]
                + '-'
                + token[:length]
                + destination.name[split:]
            )
            relative = destination.with_name(name).as_posix()
            if relative.casefold() not in used:
                break
        else:
            raise ValueError(
                'Cannot uniquely name initial OK source: ' + row['source']
            )
        row['relative'] = relative
        used.add(relative.casefold())
        renamed += 1
    return renamed


def inspect_initial(context, source_root, policy):
    grouping = context.settings.get('grouping', SHARED)
    if grouping not in supported_groupings:
        raise ValueError(f'KS grouping must be one of {supported_groupings}')
    if policy not in {'whole_folder_confirmed', 'filename_ok'}:
        raise ValueError(
            'Choose whole_folder_confirmed or filename_ok for initial OK truth'
        )
    if source_root is not None:
        paths = discover(source_root, context.product)
    else:
        context.resolve_sources()
        if not context.settings.get('initial_ok_source'):
            raise ValueError('Set initial_ok_source in config/deployment.json')
        paths = dict(
            ks_source_root=context.settings.get('ks_source_root'),
            ok_source=str(context.source('initial_ok_source')),
            aoi_source=str(context.source('aoi_source')),
            rs_source=str(context.source('rs_source')),
        )
        if not Path(paths['ok_source']).is_dir():
            raise FileNotFoundError(
                f'Initial OK folder does not exist: {paths["ok_source"]}'
            )
    selected, excluded, special, source_keys = [], [], [], []
    production = context.production()
    from fixed_holdout import excluded_keys

    holdout = excluded_keys(production)
    holdout_pairs = {key[:2] for key in holdout}
    groups = Counter()
    from light_policy import selected as selected_lights

    lights = selected_lights(context.settings)
    ok_root = Path(paths['ok_source'])
    for source in sorted(ok_root.rglob('*')):
        if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = NAME.fullmatch(source.name)
        if not match:
            raise ValueError(f'Cannot route initial image: {source}')
        base, board, filename_label, view = match.groups()
        base = component_name(base.upper())
        if view.lower() not in lights or (
            policy == 'filename_ok' and filename_label.upper() != 'OK'
        ):
            excluded.append(str(source))
            continue
        component = model_key(base, board, view, grouping)
        if (context.product, component) in holdout_pairs and (
            context.product,
            component,
            sha(source),
        ) in holdout:
            excluded.append(str(source))
            continue
        relative = Path(component) / 'OK' / source.name
        info = source.stat()
        row = dict(
            source=str(source.resolve()),
            component=component,
            board=str(int(board)),
            filename_label=filename_label,
            relative=relative.as_posix(),
            bytes=info.st_size,
            mtime_ns=info.st_mtime_ns,
            confirmed_label='OK',
            label_source=policy,
        )
        selected.append(row)
        source_keys.append(source.relative_to(ok_root).as_posix())
        groups[component] += 1
        if filename_label.upper() != 'OK':
            special.append(source.name)
    if not selected:
        raise ValueError(
            'No eligible initial OK images for selected lights: '
            + ', '.join(lights)
        )
    renamed = _unique_initial_names(selected, source_keys)
    destinations = [r['relative'].casefold() for r in selected]
    if len(set(destinations)) != len(destinations):
        raise ValueError(
            'Multiple sources map to the same initial training filename'
        )
    plan = dict(
        product=context.product,
        policy=policy,
        **paths,
        side_images=len(selected),
        selected_images=len(selected),
        selected_views=list(lights),
        missing_views=sorted(
            set(lights) - {r['component'].rsplit('__', 1)[-1] for r in selected}
        ),
        model_groups=len(groups),
        images_per_group_distribution=dict(Counter(groups.values())),
        excluded_images=len(excluded),
        non_OK_filename_count=len(special),
        non_OK_filenames=special,
        total_bytes=sum(r['bytes'] for r in selected),
        target=str(context.production().train_root / context.product),
    )
    if renamed:
        plan['renamed_images'] = renamed
    return plan, selected


def xml_identity(root):
    return dict(
        boards={
            str(int(b.get('imulti'))): b.get('BoardSN', '').strip()
            for b in root.findall('.//Board')
        },
        component_types={
            c.get('CompName', ''): c.get('Type', '').strip()
            for c in root.findall('.//Board/Component')
        },
        cycle_time=root.get('CycleTime'),
    )


def _parse_collection_xml(raw):
    root = ET.fromstring(
        raw
    )  # Invalid XML is reported, never silently repaired.
    if root.tag != 'Panel':
        raise ValueError('Expected KS Panel XML')
    product = identity(root.attrib['cModel'])
    boards, components = {}, {}
    for board in root.findall('./Board'):
        number = str(int(board.attrib['imulti']))
        if number in boards:
            raise ValueError('Duplicate XML board index')
        boards[number] = board.get('BoardSN', '').strip()
        for comp in board.findall('./Component'):
            match = re.fullmatch(
                r'(.+)_(\d+)', comp.get('CompName', '').strip()
            )
            if not match or str(int(match[2])) != number:
                raise ValueError('XML component/subboard identity mismatch')
            base = identity(match[1].upper())
            key = base + '@' + number
            if key in components:
                raise ValueError('Duplicate XML component')
            refs = defaultdict(set)
            for image in comp.findall('./CompImage/Image'):
                for attr in ('PicPath1', 'PicPath2'):
                    leaf = (
                        image.get(attr, '')
                        .replace('\\', '/')
                        .rsplit('/', 1)[-1]
                    )
                    light = LIGHT.search(leaf)
                    if light:
                        refs[light[1].lower()].add(identity(leaf))
            components[key] = dict(
                base=base,
                board=number,
                type=comp.get('Type', '').strip(),
                refs={k: sorted(v) for k, v in refs.items()},
            )
    return dict(
        product=product,
        time=timestamp(root.attrib['fdate']),
        station=root.get('StationId', '').strip(),
        carrier=root.get('Carrier', '').strip(),
        boards=boards,
        components=components,
        cycle_time=root.get('CycleTime'),
    )


def review_identity(source):
    return xml_identity(ET.parse(source).getroot())


def image_folder(document, settings):
    """KS split roots keep the same relative product/panel folder structure."""
    document = Path(document).resolve()
    if not settings.get('xml_source'):
        return document.parent
    xml_root = Path(settings['xml_source']).resolve()
    if not document.is_relative_to(xml_root):
        # 32 re-parses the immutable acquisition document; image candidates
        # come from its saved manifest rather than this source-root mapping.
        data_root = settings.get('data_root')
        snapshots = (
            Path(data_root) / 'engine/runtime/batches' if data_root else None
        )
        if (
            snapshots
            and document.name == 'source.xml'
            and document.is_relative_to(snapshots.resolve())
        ):
            return document.parent
        raise ValueError('KS document is outside configured XML source')
    roots = settings['aoi_source']
    if isinstance(roots, list):
        if len(roots) != 1:
            raise ValueError(
                'KS separate XML source needs exactly one image root'
            )
        roots = roots[0]
    image_root = Path(roots).resolve()
    folder = (image_root / document.relative_to(xml_root).parent).resolve()
    if not folder.is_relative_to(image_root):
        raise ValueError('KS image folder escapes configured image root')
    return folder


def parse_panel_configured(document, product, views, grouping, settings):
    return parse_panel(
        document,
        product,
        views,
        grouping,
        image_root=image_folder(document, settings),
    )


def parse_collection(raw, path=None, settings=None):
    result = _parse_collection_xml(raw)
    if path is not None and (settings or {}).get('xml_source'):
        result['image_root'] = str(image_folder(path, settings))
    return result


def collection_suffix(settings):
    return '.xml'


def collection_filename(item, order, content_sha):
    # Preserve the existing collector's exact training filenames.
    return f"{item['base']}@{item['board']}_OK-{content_sha[:16]}_{item['light']}{Path(item['source']).suffix.lower()}"


def _safe_part(value):
    value = str(value).strip()
    if (
        not value
        or value.endswith('.')
        or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in value)
    ):
        raise ValueError(f'Unsafe KS result filename field: {value!r}')
    return value


def _selected_views(meta):
    views = tuple(meta.get('selected_views') or ['side'])
    if not views or set(views) - {'side', 'top'}:
        raise ValueError('Invalid frozen result light selection')
    return views


def _components(xml_bytes, meta):
    root = ET.fromstring(xml_bytes)
    if (
        root.tag != 'Panel'
        or root.get('cModel') != meta['product']
        or root.get('StationId') != meta['station']
    ):
        raise ValueError(
            'KS result XML product/station differs from received acquisition'
        )
    components = []
    seen = set()
    for board in root.findall('.//Board'):
        number = board.get('imulti', '')
        if not number.isdigit():
            raise ValueError('KS result XML has an invalid board number')
        number = str(int(number))
        for comp in board.findall('./Component'):
            physical = component_name(comp.get('CompName', ''))
            match = re.fullmatch(r'(.+)_(\d+)', physical)
            if not match or str(int(match.group(2))) != number:
                raise ValueError(
                    'KS result XML component/board mismatch: ' + physical
                )
            defect = _safe_part(comp.get('MachineDefect', ''))
            identity = (number, physical)
            if identity in seen:
                raise ValueError('Duplicate KS result component: ' + physical)
            seen.add(identity)
            components.append(
                (number, physical, _safe_part(match.group(1)), defect)
            )
    if not components:
        raise ValueError('KS result XML has no components to report')
    return components


def _names(xml_bytes, meta, predictions):
    components = _components(xml_bytes, meta)
    views = _selected_views(meta)
    grouped = defaultdict(list)
    for row in predictions:
        key = (str(row['board']), row['physical_component'], row['view'])
        if row['decision'] not in {'OK', 'NG'} or row['view'] not in views:
            raise ValueError('Invalid KS light prediction for TXT export')
        grouped[key].append(row['decision'])
    known = {(board, physical) for board, physical, _, _ in components}
    if any((board, physical) not in known for board, physical, _ in grouped):
        raise ValueError('TXT prediction is absent from source XML')
    names = {}
    for board, physical, base, defect in components:
        per_view = {
            view: (
                'NG'
                if 'NG' in grouped.get((board, physical, view), ())
                else 'OK'
                if grouped.get((board, physical, view))
                else 'NG'
            )
            for view in views
        }
        if len(views) == 1:
            per_view = {'side': per_view[views[0]], 'top': per_view[views[0]]}
        for view in ('side', 'top'):
            name = f'{base}@{board}_{defect}_{view}_{per_view[view]}.txt'
            if name.casefold() in names:
                raise ValueError('Duplicate KS result marker: ' + name)
            names[name.casefold()] = name
    return sorted(names.values())


def _delivery_id(xml_bytes, meta):
    root = ET.fromstring(xml_bytes)
    if root.tag != 'Panel':
        raise ValueError('KS result XML is not a Panel')
    carrier = _safe_part(root.get('Carrier', ''))
    if carrier.upper().split('.')[0] in {
        'CON',
        'PRN',
        'AUX',
        'NUL',
        *(f'COM{i}' for i in range(1, 10)),
        *(f'LPT{i}' for i in range(1, 10)),
    }:
        raise ValueError('KS Carrier cannot be a Windows device name')
    if meta.get('delivery_id') and meta['delivery_id'] != carrier:
        raise ValueError('Frozen KS Carrier differs from source XML')
    return carrier


result_components = _components
result_names = _names
result_delivery_id = _delivery_id


MARKER = re.compile(
    r'(?P<base>.+)@(?P<board>\d+)_(?P<defect>.+)_(?P<view>side|top)_(?P<decision>OK|NG)\.txt',
    re.I,
)


def read_publication(root, identity, meta, expected_names=None, aliases=None):
    from offline_txt_results import read_json

    receipt = read_json(
        root / 'runtime/state/txt_exports' / (identity + '.json')
    )
    if (
        receipt.get('status') != 'COMPLETED'
        or receipt.get('product') != meta['product']
    ):
        raise ValueError('TXT publication is not completed for this product')
    carrier = receipt['carrier']
    if meta.get('delivery_id') and carrier != meta['delivery_id']:
        raise ValueError('TXT Carrier differs from received acquisition')
    owner = read_json(
        root
        / 'runtime/state/txt_carriers'
        / (digest(carrier.casefold()) + '.json')
    )
    for key, expected in (
        ('carrier', carrier),
        ('product', meta['product']),
        ('station', meta['station']),
        ('timestamp', meta['timestamp']),
    ):
        if owner.get(key) != expected:
            raise ValueError(f'TXT Carrier ownership mismatch: {key}')
    if meta.get('xml_sha256') and owner.get('xml_sha256') != meta['xml_sha256']:
        raise ValueError('TXT ownership/source XML hash mismatch')
    names = receipt['markers']
    if (
        not isinstance(names, list)
        or not names
        or len({n.casefold() for n in names}) != len(names)
    ):
        raise ValueError('Missing or duplicate committed TXT markers')
    if expected_names is not None and names != expected_names:
        raise ValueError(
            'Committed TXT marker list disagrees with source/predictions'
        )
    fingerprint = digest(
        dict(
            identity=identity,
            xml_sha256=owner['xml_sha256'],
            product=meta['product'],
            carrier=carrier,
            names=names,
            selected_views=_selected_views(meta),
        )
    )
    if fingerprint != receipt.get('fingerprint'):
        raise ValueError('TXT publication fingerprint mismatch')
    # TXT output may be on another drive. The persisted publication tells us
    # its historical location even if deployment.json was changed afterwards.
    folder = Path(receipt['folder']).resolve()
    if folder.name != carrier:
        raise ValueError('TXT directory is not the committed Carrier')
    files = list(folder.iterdir())
    if (
        len(files) != len(names)
        or {p.name.casefold() for p in files} != {n.casefold() for n in names}
        or any(not p.is_file() or p.stat().st_size != 0 for p in files)
    ):
        raise ValueError('Published TXT files differ from committed markers')
    if aliases is None:
        aliases = {}
        for row in (
            *meta.get('images', []),
            *meta.get('skipped_images', []),
            *meta.get('missing_views', []),
        ):
            physical = str(row.get('physical_component', ''))
            if '_' in physical and str(row.get('board', '')).isdigit():
                aliases[
                    (str(int(row['board'])), physical.rsplit('_', 1)[0])
                ] = physical
    markers = defaultdict(dict)
    for name in names:
        match = MARKER.fullmatch(name)
        if not match or Path(name).name != name:
            raise ValueError('Unsupported KS result marker: ' + str(name))
        board = str(int(match['board']))
        key = (
            board,
            aliases.get((board, match['base']), match['base'] + '_' + board),
        )
        view = match['view'].lower()
        if view in markers[key]:
            raise ValueError('Duplicate light result for a component')
        markers[key][view] = match['decision'].upper()
    if any(set(values) != {'side', 'top'} for values in markers.values()):
        raise ValueError('TXT publication is missing side/top delivery markers')
    # The machine may consume the Carrier flag. It is not an evaluation input.
    return carrier, folder, markers
