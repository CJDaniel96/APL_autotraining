"""Read-only APL identities and exact CompImage ROI crops shared by all entrypoints."""

import hashlib
import re
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    TAIPEI,
    atomic,
    component_name,
    digest,
    read,
    sha,
)

LIGHTS = ('solderlight', 'uniformlight', 'lowanglelight')
_TYPES = {}
_CROPPERS = OrderedDict()
_PREPARED = {}


def options(settings):
    value = dict(settings.get('line_adapter_options', {}).get('apl', {}))
    for key in ('crop_root', 'result_xml_root'):
        if key in value:
            value[key] = str(value[key]).replace(
                '{data_root}', str(settings.get('data_root', ''))
            )
    if value.get('selection_mode', 'type_list') not in {'type_list', 'task'}:
        raise ValueError('APL selection_mode must be task or type_list')
    if value.get(
        'selection_mode', 'type_list'
    ) == 'type_list' and not value.get('nonchiprc_types'):
        raise ValueError('APL requires the original nonCHIPRC Type whitelist')
    if value.get('image_mode', 'raw') not in {'raw', 'prepared'}:
        raise ValueError('APL image_mode must be raw or prepared')
    return value


def types(settings):
    path = Path(options(settings)['nonchiprc_types']).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _TYPES:
        value = read(path)
        if not isinstance(value, dict):
            raise ValueError(
                'nonchiprc_types must contain an object keyed by Type'
            )
        _TYPES.clear()
        _TYPES[key] = frozenset(str(k).upper() for k in value)
    return _TYPES[key]


def time_value(value):
    parsed = datetime.fromisoformat(str(value).replace('/', '-'))
    if parsed.tzinfo is not None or parsed.microsecond:
        raise ValueError('APL capture/confirm time must be local whole seconds')
    return parsed


def header(root):
    product = component_name(root.get('cModel', ''))
    station = component_name(root.get('StationId', ''))
    stamp = time_value(root.get('fdate', '')).strftime('%Y%m%d%H%M%S')
    boards = {}
    component_types = {}
    for board in root.findall('./Board'):
        number = str(int(board.attrib['imulti']))
        if number in boards:
            raise ValueError('Duplicate APL Board imulti')
        boards[number] = board.get('BoardSN', '').strip()
        for comp in board.findall('./Component'):
            physical = component_name(comp.get('CompName', ''))
            match = re.fullmatch(r'(.+)_(\d+)', physical)
            if not match or int(match[2]) != int(number):
                raise ValueError('APL physical component/subboard mismatch')
            if physical in component_types:
                raise ValueError('Duplicate APL component')
            component_types[physical] = comp.get('Type', '').strip()
    identity = dict(
        product=product,
        station=station,
        timestamp=stamp,
        carrier=root.get('Carrier', '').strip(),
        boards=boards,
        component_types=component_types,
    )
    token = digest(['apl-capture-v1', identity])
    return dict(
        product=product,
        station=station,
        rs_station=station,
        timestamp=stamp,
        production_date=f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}',
        delivery_id=token,
        rs_identity=dict(identity, capture_token=token),
    )


def model_key(physical, light, grouping):
    physical = component_name(physical)
    if grouping == 'shared':
        physical = physical.rsplit('_', 1)[0]
    elif grouping != 'per_board':
        raise ValueError('APL grouping must be per_board or shared')
    return physical + '__' + light


def image_key(raw):
    parts = str(raw).replace('\\', '/').split('/')
    indices = [i for i, p in enumerate(parts) if p.casefold() == 'map']
    if not indices:
        raise ValueError(
            'APL PicPath requires MAP/date/station/product/panel/image'
        )
    parts = parts[indices[-1] + 1 :]
    if len(parts) != 5 or any(p in {'', '.', '..'} for p in parts):
        raise ValueError('Unexpected APL MAP reference')
    return Path(*parts)


def locate(raw, document, settings):
    relative = image_key(raw)
    # Exact XML's own delivery root has priority. Nested XML2/XML/XML is supported.
    roots = [
        p for p in Path(document).resolve().parents if (p / 'MAP').is_dir()
    ]
    roots += [
        Path(p).resolve() for p in options(settings).get('source_packages', [])
    ]
    found = []
    for root in dict.fromkeys(roots):
        path = root / 'MAP' / relative
        if path.is_file():
            found.append((root, path.resolve()))
    if not found:
        raise FileNotFoundError('No APL MAP image for ' + str(relative))
    if len(found) > 1 and len({sha(p) for _, p in found}) != 1:
        raise ValueError('Ambiguous APL MAP roots with different image bytes')
    return found[0]


def crop(document, raw, comp, node, settings, *, explicit_source=None):
    """The same unmodified v15 XmlRoiPreprocessor for initial/live/evaluation."""
    opt = options(settings)
    destination = Path(opt['crop_root']).resolve()
    if not destination.is_absolute():
        raise ValueError('APL crop_root must be absolute')
    package, source = locate(raw, document, settings)
    if explicit_source is not None:
        explicit_source = Path(explicit_source).resolve()
        if sha(explicit_source) != sha(source):
            raise ValueError('Manifest source differs from exact APL MAP image')
    if (
        destination == package
        or destination.is_relative_to(package)
        or package.is_relative_to(destination)
    ):
        raise ValueError(
            'APL crop cache must stay outside original source datasets'
        )
    from apl_autotraining.nonchiprc.inference.xml_roi_preprocessor import (
        CropOptions,
        XmlRoiPreprocessor,
    )

    option = CropOptions(
        margin_px=int(opt.get('crop_margin_px', 0)),
        coordinate_mode='exclusive',
        conflict_policy='reject',
    )
    key = (str(destination), option.margin_px)
    if key not in _CROPPERS:
        _CROPPERS[key] = XmlRoiPreprocessor(destination / 'roi.sqlite3', option)
    processor = _CROPPERS[key]
    processor.index_xml(document, package)
    checksum = sha(source)
    # Labels and defect Windows are deliberately absent from the cache identity.
    roi = {k: node.get(k) for k in ('X1', 'Y1', 'X2', 'Y2', 'Angle', 'Camera')}
    token = digest(
        [
            str(source),
            checksum,
            comp.get('CompName'),
            comp.get('Type'),
            comp.get('PartNo'),
            raw,
            roi,
            option.margin_px,
        ]
    )
    output = destination / 'images' / token[:2] / (token + '.png')
    sidecar = output.with_suffix('.json')
    if output.is_file() and sidecar.is_file():
        info = read(sidecar)
        if info.get('raw_sha256') != checksum or sha(output) != info.get(
            'crop_sha256'
        ):
            raise ValueError('APL crop cache changed')
        return output, info
    light = source.stem.rsplit('_', 1)[-1].lower()
    result = processor.crop_file(
        source,
        package,
        expected=dict(
            type=comp.get('Type', ''),
            component=comp.get('CompName', ''),
            light=light,
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.png.tmp')
    result.image.save(temporary, format='PNG')
    temporary.replace(output)
    info = dict(
        raw_source=str(source),
        raw_sha256=checksum,
        crop_sha256=sha(output),
        geometry=result.metadata,
        crop_origin='raw_xml_roi',
        crop_version='v15-exact-xml-roi-margin0-exclusive',
    )
    atomic(sidecar, info)
    return output, info


def parse_document(
    document, settings, *, materialize=True, exclude_initial=True
):
    document = Path(document).resolve()
    root = ET.parse(document).getroot()
    meta = header(root)
    excluded_initial = set()
    if exclude_initial and settings.get('rs_adapter') == 'apl_manual':
        import sqlite3

        database = (
            Path(settings['data_root'])
            / 'engine/runtime/state/work_queue.sqlite3'
        )
        if database.is_file():
            db = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
            try:
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='manual_initial_exclusions'"
                ).fetchone():
                    excluded_initial = set(
                        db.execute(
                            'SELECT physical,light FROM manual_initial_exclusions WHERE product=? AND station=? AND stamp=?',
                            (
                                meta['product'],
                                meta['station'],
                                meta['timestamp'],
                            ),
                        )
                    )
            finally:
                db.close()
    meta['initial_excluded_images'] = []
    from apl_autotraining.nonchiprc.inference.light_policy import selected

    views = selected(dict(settings, line_adapter='apl'))
    task_mode = options(settings).get('selection_mode', 'type_list') == 'task'
    task = None
    if task_mode:
        from apl_autotraining.contracts.tri_contract import (
            crop_owned,
            load_task,
            task_images,
        )

        task = load_task(document, meta, settings)
        meta['tri_task'] = task
    allowed = None if task_mode else types(settings)
    rows = []
    for board in root.findall('./Board'):
        number = str(int(board.attrib['imulti']))
        for comp in board.findall('./Component'):
            owned = (
                task_images(document, task, comp, number) if task_mode else None
            )
            if task_mode and owned is None:
                continue
            if (
                not task_mode
                and comp.get('Type', '').strip().upper() not in allowed
            ):
                continue
            physical = comp.attrib['CompName']
            seen = set()
            for index, node in enumerate(comp.findall('./CompImage/Image')):
                raw = node.get('PicPath', '')
                if task_mode:
                    image = owned[index]
                    light = image['light']
                    if light not in views:
                        continue
                    if (physical, light) in excluded_initial:
                        meta['initial_excluded_images'].append(
                            dict(physical_component=physical, light=light)
                        )
                        continue
                    if light in seen:
                        raise ValueError('Duplicate owned component light')
                    seen.add(light)
                    if materialize:
                        path, geometry = crop_owned(
                            document, meta, comp, node, image, settings
                        )
                    else:
                        from apl_autotraining.contracts.tri_contract import (
                            safe_child,
                        )

                        path = safe_child(
                            document.parent.parent, image['relative_path']
                        )
                        geometry = None
                    row = dict(
                        base=physical.rsplit('_', 1)[0],
                        physical_component=physical,
                        board=number,
                        component=model_key(
                            physical,
                            light,
                            settings.get('grouping', 'per_board'),
                        ),
                        source=str(path),
                        original_name=physical + '_' + light + '.png',
                        type=comp.get('Type', ''),
                        light=light,
                        raw_picpath=raw,
                    )
                    if geometry:
                        row['crop_metadata'] = geometry
                    rows.append(row)
                    continue
                filename = image_key(raw).name
                if not filename.lower().startswith(physical.lower() + '_'):
                    raise ValueError(
                        'APL image filename disagrees with XML CompName'
                    )
                light = Path(filename).stem.rsplit('_', 1)[-1].lower()
                if light not in views:
                    continue
                if light in seen:
                    raise ValueError(
                        'Duplicate/conflicting APL CompImage light'
                    )
                seen.add(light)
                prepared = (
                    prepared_image(meta, comp, node, light, settings)
                    if materialize
                    else None
                )
                if prepared:
                    path, geometry = prepared
                elif materialize:
                    path, geometry = crop(document, raw, comp, node, settings)
                else:
                    _, path = locate(raw, document, settings)
                    geometry = None
                row = dict(
                    base=physical.rsplit('_', 1)[0],
                    physical_component=physical,
                    board=number,
                    component=model_key(
                        physical, light, settings.get('grouping', 'per_board')
                    ),
                    source=str(path),
                    original_name=Path(filename).with_suffix('.png').name
                    if materialize
                    else filename,
                    type=comp.get('Type', ''),
                    light=light,
                    raw_picpath=raw,
                )
                if geometry:
                    row['crop_metadata'] = geometry
                rows.append(row)
    meta.update(xml=str(document), images=rows, selected_views=list(views))
    return meta


def roi_signature(comp, node):
    return digest(
        [
            comp.get('PartNo', ''),
            {
                k: node.get(k)
                for k in ('PicPath', 'X1', 'Y1', 'X2', 'Y2', 'Angle', 'Camera')
            },
        ]
    )


def prepared_image(meta, comp, node, light, settings):
    """Use immutable prepared crops after source MAP folders are no longer online."""
    opt = options(settings)
    if opt.get('image_mode', 'raw') != 'prepared':
        return None
    path = Path(
        opt.get('prepared_index')
        or Path(opt['crop_root']).parent / 'dataset/crop_index.json'
    )
    if not path.is_file():
        return None
    info = path.stat()
    key = (str(path.resolve()), info.st_size, info.st_mtime_ns)
    if key not in _PREPARED:
        value = read(path)
        if (
            opt.get('prepared_fingerprint')
            and value['fingerprint'] != opt['prepared_fingerprint']
        ):
            raise ValueError(
                'APL prepared crop index belongs to a different sample selection'
            )
        _PREPARED.clear()
        _PREPARED[key] = value['images']
    lookup = digest(
        [
            meta['delivery_id'],
            comp.attrib['CompName'],
            light,
            comp.get('Type', ''),
        ]
    )
    row = _PREPARED[key].get(lookup)
    if row is None:
        return None
    if row['roi_signature'] != roi_signature(comp, node):
        raise ValueError('Prepared APL crop geometry/part identity differs')
    source = Path(row['path'])
    if sha(source) != row['sha256']:
        raise ValueError('Prepared APL crop bytes changed')
    return source, dict(
        crop_origin='frozen_prepared_crop',
        crop_sha256=row['sha256'],
        source_xml_sha256=row['source_xml_sha256'],
    )


def human_record(raw, source, received_at, *, replay=False):
    root = ET.fromstring(raw)
    meta = header(root)
    confirmation = root.get('ConfirmTime', '').strip()
    if not confirmation:
        return None
    confirm = time_value(confirmation).replace(tzinfo=TAIPEI)
    capture = time_value(root.attrib['fdate']).replace(tzinfo=TAIPEI)
    if confirm < capture:
        raise ValueError('APL ConfirmTime precedes capture time')
    if confirm > datetime.fromisoformat(received_at):
        return None
    labels = []
    for board in root.findall('./Board'):
        for comp in board.findall('./Component'):
            if 'ConfirmDefect' not in comp.attrib:
                continue
            labels.append(
                dict(
                    physical_component=comp.attrib['CompName'],
                    board=str(int(board.attrib['imulti'])),
                    type=comp.get('Type', ''),
                    label='NG'
                    if comp.get('ConfirmDefect', '').strip()
                    else 'OK',
                    defect=comp.get('ConfirmDefect', '').strip(),
                )
            )
    if not labels:
        return None
    semantic = dict(
        product=meta['product'],
        station=meta['station'],
        timestamp=meta['timestamp'],
        capture_token=meta['rs_identity']['capture_token'],
        confirmed_at=confirm.isoformat(),
        labels=sorted(labels, key=lambda r: r['physical_component']),
    )
    return dict(
        **semantic,
        record_id=digest(['apl-human-v1', semantic]),
        label_mode='explicit',
        rs_adapter='apl',
        received_at=confirm.isoformat() if replay else received_at,
        reference_id=str(source),
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        source=str(source),
    )
