"""Resolve the application bundle, runtime data and mirrored Python package."""

from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MIRROR_IMPORT_ROOT = 'python'
PACKAGE_NAME = 'apl_autotraining'
PATCH_MANIFEST = 'PACKAGE_LAYOUT_PATCH_MANIFEST.json'
INDEX_PATH = 'deployment/engine_modules.json'
PYTHON_MODULE_FLAGS = ('-B', '-u', '-X', 'utf8', '-m')


def bundle_root() -> Path:
    """Find the station bundle from a launcher, source checkout, or working dir."""
    if configured := os.environ.get('APL_BUNDLE_ROOT'):
        return Path(configured).resolve()
    for start in (PACKAGE_ROOT, Path.cwd()):
        for directory in (start, *start.parents):
            if (directory / 'deployment_site.json').is_file():
                return directory
    raise RuntimeError('Set APL_BUNDLE_ROOT to the station bundle directory')


def engine_root() -> Path:
    """Return the runtime engine when launched in the mirror."""
    if configured := os.environ.get('APL_ENGINE_ROOT'):
        return Path(configured).resolve()
    return bundle_root() / 'nonchiprc'


@functools.cache
def engine_modules() -> dict[str, str]:
    """Read the original engine keys retained by the snapshot and hash chain."""
    return json.loads((PACKAGE_ROOT / INDEX_PATH).read_text(encoding='utf-8'))


def package_files() -> dict[str, Path]:
    """Map stable engine keys to the source files included in the mirror."""
    files = {
        f'{MIRROR_IMPORT_ROOT}/{PACKAGE_NAME}/{path.relative_to(PACKAGE_ROOT).as_posix()}': path
        for path in PACKAGE_ROOT.rglob('*.py')
    }
    files[f'{MIRROR_IMPORT_ROOT}/{PACKAGE_NAME}/{INDEX_PATH}'] = (
        PACKAGE_ROOT / INDEX_PATH
    )
    shim = PACKAGE_ROOT.parent / 'patchcore_transforms.py'
    files[f'{MIRROR_IMPORT_ROOT}/{shim.name}'] = shim
    for name, relative in engine_modules().items():
        path = PACKAGE_ROOT / relative
        files.pop(f'{MIRROR_IMPORT_ROOT}/{PACKAGE_NAME}/{relative}', None)
        files[name] = path
    return files


def mirror_path(name: str) -> str:
    """Translate a historical manifest key to the executable path in the mirror."""
    if relative := engine_modules().get(name):
        return f'{MIRROR_IMPORT_ROOT}/{PACKAGE_NAME}/{relative}'
    return name


def manifest_path(root: Path, name: str) -> Path:
    """Resolve a manifest key from a bundle, package mirror, or legacy engine."""
    name = name.replace('\\', '/')
    if not (root / PATCH_MANIFEST).is_file():
        return root / name
    if (
        not (root.parent / 'deployment_site.json').is_file()
        or (root / MIRROR_IMPORT_ROOT).is_dir()
    ):
        return root / mirror_path(name)
    if relative := engine_modules().get(name):
        return PACKAGE_ROOT / relative
    if name.startswith(f'{MIRROR_IMPORT_ROOT}/'):
        return PACKAGE_ROOT.parent / name.removeprefix(f'{MIRROR_IMPORT_ROOT}/')
    return root / name


def module_name(engine_script: str) -> str:
    """Resolve an internal engine command's historical script identifier."""
    relative = engine_modules()[engine_script]
    return f'{PACKAGE_NAME}.{relative.removesuffix(".py").replace("/", ".")}'


def module_command(module: str, *arguments: object) -> list[str]:
    """Build an unbuffered UTF-8 command for a Python module in this package."""
    return [sys.executable, *PYTHON_MODULE_FLAGS, module, *map(str, arguments)]


def child_environment(root: Path) -> dict[str, str]:
    """Keep child services and their working directory on the same engine."""
    environment = dict(os.environ, APL_ENGINE_ROOT=str(root))
    import_root = root / MIRROR_IMPORT_ROOT
    if import_root.is_dir():
        environment['PYTHONPATH'] = str(import_root)
    return environment
