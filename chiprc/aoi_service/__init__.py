"""Use this bundle's YOLO26 package without replacing shared environment packages."""

from pathlib import Path
import sys

_vendor = Path(__file__).resolve().parents[1] / "vendor"
if (_vendor / "ultralytics").is_dir():
    sys.path.insert(0, str(_vendor))
