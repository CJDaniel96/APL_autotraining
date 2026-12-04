"""Coalesce delivery hints before doing filesystem work; full scans supersede hints."""
from pathlib import Path


def select_candidates(events, pending=(), *, full=False):
    if full or None in events:
        return None
    recursive, parents, candidates = set(), set(), set(pending)
    # Ancestors first: a changed product/day directory already covers its children.
    for path in sorted(set(events), key=lambda p: (len(p.parts), str(p))):
        if any(parent in recursive for parent in path.parents):
            continue
        if path.is_dir():
            recursive.add(path)
        elif path.suffix.lower() == '.xml':
            candidates.add(path)
        else:
            parents.add(path.parent)
    for root in recursive:
        candidates.update(root.rglob('*.xml'))
    for parent in parents:
        if parent not in recursive and not any(p in recursive for p in parent.parents):
            candidates.update(parent.glob('*.xml'))
    return candidates
