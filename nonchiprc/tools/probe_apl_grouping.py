"""Print only the small APL XML/MAP grouping check; no runtime is modified."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deployment'))

from adapters.apl_xml_probe import inspect
from adapters.grouping import PER_BOARD, SHARED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('xml', type=Path)
    args = parser.parse_args()
    for policy in (SHARED, PER_BOARD):
        panel = inspect(args.xml, policy)
        keys = sorted({row['component'] for row in panel['images']})
        print(
            f'{policy}: product={panel["product"]}, images={len(panel["images"])}, models={len(keys)}'
        )
        for key in keys:
            print('  ' + key)


if __name__ == '__main__':
    main()
