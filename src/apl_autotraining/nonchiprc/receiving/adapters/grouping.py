"""Build an opaque model key at the line boundary; keep the light suffix last."""

from __future__ import annotations

import re

from apl_autotraining.nonchiprc.deployment.common import component_name

SHARED = 'shared'
PER_BOARD = 'per_board'


def model_key(base, board, light, grouping):
    base = component_name(base).upper()
    light = component_name(light).lower()
    board = str(board).strip()
    if not re.fullmatch(r'\d+', board):
        raise ValueError(f'Board index must be numeric: {board!r}')
    board = str(int(board))
    if grouping == SHARED:
        return f'{base}__{light}'
    if grouping == PER_BOARD:
        return f'{base}@{board}__{light}'
    raise ValueError(f'Unsupported grouping: {grouping!r}')
