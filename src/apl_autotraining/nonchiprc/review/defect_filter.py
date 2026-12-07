"""Exact producer-code exclusions; never infer human truth from machine defects."""

from pathlib import Path

from apl_autotraining.nonchiprc.deployment.common import read, sha


class DefectFilter:

    def __init__(self, program, config):
        setting = config.get('defect_filter', {})
        self.codes = {}
        self.sha256 = None
        if not setting.get('enabled', False):
            return
        path = Path(setting['rules_file'])
        if not path.is_absolute():
            path = Path(program) / path
        value = read(path)
        if not isinstance(value, dict):
            raise ValueError('Missing defect exclusion rules: ' + str(path))
        for key in ('machine_defect', 'algorithm'):
            items = value.get(key, [])
            if not isinstance(items, list) or any(
                type(v) not in (str, int) or not str(v).strip() for v in items
            ):
                raise ValueError(
                    'Defect exclusion '
                    + key
                    + ' must be an array of exact codes'
                )
            self.codes[key] = {str(v).strip().casefold() for v in items}
        self.sha256 = sha(path)

    def reasons(self, component):
        found = []
        for node in component.iter():
            for attr, code in node.attrib.items():
                field = {
                    'machinedefect': 'machine_defect',
                    'algorithm': 'algorithm',
                }.get(attr.casefold())
                if field and code.strip().casefold() in self.codes.get(
                    field, set()
                ):
                    found.append(
                        dict(
                            field=field,
                            code=code,
                            node=node.tag,
                            name=node.get('Name', ''),
                        )
                    )
            if node.tag.casefold() == 'algorithm':
                for key in ('Name', 'Id', 'ID', 'Code'):
                    code = node.get(key, '')
                    if code.strip().casefold() in self.codes.get(
                        'algorithm', set()
                    ):
                        found.append(
                            dict(
                                field='algorithm',
                                code=code,
                                node=node.tag,
                                name=node.get('Name', ''),
                            )
                        )
        return found
