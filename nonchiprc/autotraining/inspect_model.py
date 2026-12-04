"""Print the pickle-free manifest stored in a .bicov model.

只讀取並查看模型格式、版本、訓練影像數量、DINO layers、輸入解析度、
PCA/Reverse Coverage/Anchor Confirmation、各 score field 的初始 Threshold
及前處理設定。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    model = args.model.resolve()
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    with np.load(model, allow_pickle=False) as archive:
        manifest = json.loads(str(np.asarray(archive["manifest_json"]).item()))
    print(
        json.dumps(
            {"path": str(model), "sha256": digest, **manifest},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
