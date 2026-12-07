"""Read a small APL XML/MAP sample to verify model identity routing.

This is deliberately not a selectable line adapter: initial OK, review, and
result-delivery contracts have not been confirmed for APL.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import component_name
from apl_autotraining.nonchiprc.receiving.adapters.grouping import model_key


def inspect(xml_path, grouping):
    xml_path = Path(xml_path).resolve()
    xml_root = next(
        (
            parent
            for parent in xml_path.parents
            if parent.name.casefold() == 'xml'
        ),
        None,
    )
    if xml_root is None:
        raise ValueError('APL sample must be under T1Post_XML/XML')
    map_dir = xml_root.parent / 'MAP' / xml_path.parent.relative_to(xml_root)
    panel = ET.parse(xml_path).getroot()
    product = component_name(panel.get('cModel', ''))
    rows = []
    seen = set()
    for board in panel.findall('./Board'):
        board_no = str(board.get('imulti', '')).strip()
        if not board_no.isdigit():
            raise ValueError(f'Invalid APL Board imulti: {board_no!r}')
        board_no = str(int(board_no))
        for comp in board.findall('./Component'):
            physical = component_name(comp.get('CompName', ''))
            match = re.fullmatch(r'(.+)_(\d+)', physical)
            if not match or str(int(match.group(2))) != board_no:
                raise ValueError(
                    f'APL component/board mismatch: {physical}, {board_no}'
                )
            base = match.group(1).upper()
            for image in comp.findall('./CompImage/Image'):
                name = (
                    image.get('PicPath', '')
                    .replace('\\', '/')
                    .rsplit('/', 1)[-1]
                )
                light_match = re.fullmatch(
                    re.escape(physical)
                    + r'_([A-Za-z][A-Za-z0-9]*)\.(?:jpg|jpeg|png|bmp|tif|tiff)',
                    name,
                    re.I,
                )
                if not light_match:
                    raise ValueError(
                        f'Unexpected APL CompImage PicPath: {name!r}'
                    )
                if name.casefold() in seen:
                    raise ValueError(f'Duplicate APL image: {name}')
                seen.add(name.casefold())
                source = map_dir / name
                if not source.is_file():
                    raise FileNotFoundError(source)
                light = light_match.group(1).lower()
                rows.append(
                    dict(
                        base=base,
                        physical_component=physical,
                        board=board_no,
                        component=model_key(base, board_no, light, grouping),
                        source=str(source),
                        original_name=name,
                    )
                )
    return dict(
        product=product,
        station=panel.get('StationId', ''),
        xml=str(xml_path),
        images=rows,
    )
