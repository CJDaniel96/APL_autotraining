"""Import a confirmed CHIPRC-only list; unlisted, nonblank Types go to nonchiprc."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from apl_autotraining.contracts.tri_contract import atomic_xml
from apl_autotraining.deployment import layout
from apl_autotraining.nonchiprc.deployment.common import atomic


def import_list(source, root=None):
    root = root or layout.engine_root()
    source = Path(source)
    root = Path(root)
    payload = source.read_bytes()
    for encoding in ('utf-8-sig', 'cp950'):
        try:
            text = payload.decode(encoding)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError('Type list must be UTF-8 or CP950 text')
    values = []
    for number, line in enumerate(text.splitlines(), 1):
        value = line.strip().upper()
        if not value:
            continue
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9_.-]*', value):
            raise ValueError(
                'Expected one Type code per line; invalid line ' + str(number)
            )
        values.append(value)
    if not values:
        raise ValueError(
            'An empty list cannot authorize routing all Types to nonchiprc'
        )
    unique = sorted(set(values))
    result = dict(
        schema=1,
        default_owner='nonchiprc',
        types={value: 'chiprc' for value in unique},
        source_name=source.name,
        source_sha256=hashlib.sha256(payload).hexdigest(),
        listed_owner='chiprc',
        listed_count=len(unique),
        unlisted_owner_confirmed='nonchiprc',
    )
    atomic_xml(
        root / 'config/chiprc_types.txt',
        ('\n'.join(unique) + '\n').encode('utf-8'),
    )
    atomic(root / 'config/type_routes.json', result)
    return dict(
        status='IMPORTED',
        chiprc_types=len(unique),
        duplicate_lines=len(values) - len(unique),
        unlisted_owner='nonchiprc',
        config=str(root / 'config/type_routes.json'),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    print(json.dumps(import_list(args.source), ensure_ascii=False, indent=2))
