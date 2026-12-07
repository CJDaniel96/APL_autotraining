"""TRI delivery contracts. No classifier rules or model decisions live here."""

import xml.etree.ElementTree as ET
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import (
    atomic,
    digest,
    read,
    sha,
)

OWNERS = ('chiprc', 'nonchiprc')


def safe_child(root, relative):
    root = Path(root).resolve()
    relative = str(relative).replace('\\', '/')
    parts = relative.split('/')
    if not relative or any(p in {'', '.', '..'} or ':' in p for p in parts):
        raise ValueError('Unsafe delivery-relative path')
    result = root.joinpath(*parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Delivery path escapes its root')
    return result


def map_relative(raw):
    parts = str(raw).replace('\\', '/').split('/')
    indices = [i for i, p in enumerate(parts) if p.casefold() == 'map']
    if not indices:
        raise ValueError(
            'PicPath requires a MAP anchor; configure producer/path mapping first'
        )
    tail = '/'.join(parts[indices[-1] + 1 :])
    # Validate independently of the machine's drive letter.
    safe_child(Path.cwd(), tail)
    return 'MAP/' + tail


def light_name(node, config):
    name = str(node.get('PicPath', '')).replace('\\', '/').split('/')[-1]
    policy = config.get('light_mapping', {})
    explicit = policy.get('by_filename', {}).get(name)
    if explicit:
        return explicit
    suffix = Path(name).stem.rsplit('_', 1)[-1].lower()
    mapped = policy.get('filename_suffix', {}).get(suffix)
    if mapped:
        return mapped
    camera = node.get('Camera')
    if camera is not None and camera in policy.get('camera', {}):
        return policy['camera'][camera]
    raise ValueError(
        'Unknown light for ' + name + '; add an explicit light mapping'
    )


def comp_key(board, component):
    return str(int(board)), component


def components(root):
    result = {}
    for board in root.findall('./Board'):
        for comp in board.findall('./Component'):
            key = comp_key(board.attrib['imulti'], comp.attrib['CompName'])
            if key in result:
                raise ValueError('Duplicate component identity')
            result[key] = comp
    return result


def load_task(document, meta, settings, *, phase='capture'):
    path = Path(document)
    task = read(path.with_name(path.name + '.task.json'))
    if not task:
        raise FileNotFoundError(
            'Waiting for classifier task sidecar: ' + str(path)
        )
    owner = settings['line_adapter_options']['apl'].get(
        'task_owner', 'nonchiprc'
    )
    if (
        task.get('schema') != 1
        or task.get('owner') != owner
        or task.get('phase') != phase
        or task.get('job_id') != meta['delivery_id']
        or task.get('xml_sha256') != sha(path)
    ):
        raise ValueError('Classifier task/XML/owner identity mismatch')
    if task.get('identity') != meta['rs_identity']:
        raise ValueError('Classifier task belongs to another panel/capture')
    roster = task.get('components', [])
    keys = [comp_key(c['board'], c['component']) for c in roster]
    if len(keys) != len(set(keys)) or any(
        c.get('owner') not in OWNERS for c in roster
    ):
        raise ValueError('Invalid classifier component roster')
    if set(keys) != set(components(ET.parse(path).getroot())):
        raise ValueError('Task must describe every component in the full XML')
    for c in roster:
        if (
            meta['rs_identity']['component_types'].get(c['component'])
            != c['type']
        ):
            raise ValueError('Classifier task Type differs from XML')
    return task


def task_images(document, task, comp, board):
    key = comp_key(board, comp.attrib['CompName'])
    entries = [
        c
        for c in task['components']
        if comp_key(c['board'], c['component']) == key
    ]
    if len(entries) != 1 or entries[0]['owner'] != task['owner']:
        return None
    entry = entries[0]
    if entry.get('excluded'):
        return None
    nodes = comp.findall('./CompImage/Image')
    images = entry['images']
    if len(nodes) != len(images):
        raise ValueError('Task does not cover all owned image references')
    for node, image in zip(nodes, images):
        if image['picpath'] != node.get('PicPath'):
            raise ValueError('Task image order/path differs from XML')
        expected = {
            k: node.get(k) for k in ('X1', 'Y1', 'X2', 'Y2', 'Angle', 'Camera')
        }
        if expected != image['roi']:
            raise ValueError('Task ROI differs from XML')
        source = safe_child(
            Path(document).parent.parent, image['relative_path']
        )
        if not source.is_file():
            raise FileNotFoundError('Owned image not delivered: ' + str(source))
        if sha(source) != image['sha256']:
            raise ValueError('Delivered image differs from classifier snapshot')
    return images


def crop_owned(document, meta, comp, node, image, settings):
    """Alias the exact XML ROI into the unchanged v15 preprocessor's naming API."""
    from PIL import Image

    from apl_autotraining.nonchiprc.inference.xml_roi_preprocessor import (
        CropOptions,
        XmlRoiPreprocessor,
    )
    from apl_autotraining.nonchiprc.receiving.apl_io import options

    cache = Path(options(settings)['crop_root']).resolve()
    source = safe_child(Path(document).parent.parent, image['relative_path'])
    margin = int(
        settings['line_adapter_options']['apl'].get('crop_margin_px', 0)
    )
    key = digest(
        [
            str(source),
            image,
            comp.get('CompName'),
            comp.get('Type'),
            comp.get('PartNo'),
            margin,
        ]
    )
    output = cache / 'images' / key[:2] / (key + '.png')
    sidecar = output.with_suffix('.json')
    if output.is_file() and sidecar.is_file():
        info = read(sidecar)
        if sha(output) != info['crop_sha256']:
            raise ValueError('TRI crop cache changed')
        return output, info
    # The alias is metadata only; the actual pixels are opened from the received image.
    package = cache / 'roi_aliases'
    alias = (
        package
        / 'MAP'
        / meta['timestamp'][:8]
        / meta['station']
        / meta['product']
        / meta['delivery_id']
        / (comp.attrib['CompName'] + '_' + image['light'] + '.png')
    )
    panel = ET.Element('Panel', cModel=meta['product'])
    component = ET.SubElement(panel, 'Component', dict(comp.attrib))
    refs = ET.SubElement(component, 'CompImage')
    ET.SubElement(refs, 'Image', dict(node.attrib, PicPath=str(alias)))
    xml = cache / 'roi_documents' / (key + '.xml')
    xml.parent.mkdir(parents=True, exist_ok=True)
    xml.write_bytes(ET.tostring(panel, encoding='utf-8', xml_declaration=True))
    with XmlRoiPreprocessor(
        cache / 'roi.sqlite3',
        CropOptions(
            margin_px=margin,
            coordinate_mode='exclusive',
            conflict_policy='reject',
        ),
    ) as processor:
        processor.index_xml(xml, package)
        with Image.open(source) as frame:
            result = processor.crop_image(
                frame,
                alias,
                package,
                expected=dict(
                    component=comp.attrib['CompName'],
                    type=comp.get('Type', ''),
                    light=image['light'],
                ),
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.png.tmp')
            result.image.save(temporary, format='PNG')
            temporary.replace(output)
    info = dict(
        raw_source=str(source),
        raw_sha256=image['sha256'],
        crop_sha256=sha(output),
        crop_origin='classifier_task_exact_xml_roi',
        geometry=result.metadata,
        source_xml=str(document),
        coordinate_mode='exclusive',
        margin_px=margin,
    )
    atomic(sidecar, info)
    return output, info


def result_xml(raw, task, decisions):
    selected = {}
    for entry in task['components']:
        if entry['owner'] != task['owner'] or entry.get('excluded'):
            continue
        key = comp_key(entry['board'], entry['component'])
        value = decisions.get(key, '')
        if value not in {'OK', 'NG', ''}:
            raise ValueError('Unsupported AI_result')
        selected[key] = value
    from apl_autotraining.nonchiprc.review.xml_export import (
        fill_component_results,
    )

    output, _ = fill_component_results(
        raw, task, selected, {'OK': 'OK', 'NG': 'NG', '': ''}
    )
    return output


def atomic_xml(path, payload):
    import uuid

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
