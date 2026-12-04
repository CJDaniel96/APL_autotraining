"""NPZ token interchange shared by the command-line tools."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


def load_token_npz(
    path: Path | str,
) -> Tuple[np.ndarray, List[str], Optional[np.ndarray]]:
    with np.load(Path(path), allow_pickle=False) as archive:
        if "tokens" not in archive:
            raise KeyError("token NPZ must contain a 'tokens' array [N,H,W,D]")
        tokens = np.asarray(archive["tokens"], dtype=np.float32)
        if "paths" in archive:
            paths = [str(value) for value in archive["paths"].tolist()]
        else:
            paths = [str(index) for index in range(tokens.shape[0])]
        global_scores = (
            np.asarray(archive["global_scores"], dtype=np.float32).reshape(-1)
            if "global_scores" in archive
            else None
        )
    return tokens, paths, global_scores


def save_token_npz(
    path: Path | str,
    tokens: np.ndarray,
    image_paths: Sequence[str],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        tokens=np.asarray(tokens, dtype=np.float32),
        paths=np.asarray(list(image_paths), dtype=np.str_),
    )

