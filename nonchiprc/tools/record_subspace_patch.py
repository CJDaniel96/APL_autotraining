"""Record this isolated change against the validated pathfix manifest chain."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "finalv8_pathfix"
sys.path.insert(0, str(ROOT / "deployment"))
sys.path.insert(0, str(ROOT / "autotraining"))
from live import verified_engine_hashes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


expected = verified_engine_hashes(SimpleNamespace(root=BASE))
changed = {}
for folder in ("autotraining", "deployment", "tools"):
    for path in (ROOT / folder).rglob("*.py"):
        name = str(path.relative_to(ROOT))
        source = BASE / name
        if source.is_file() and digest(source) == digest(path):
            continue
        before = expected.get(name)
        if before is not None and (not source.is_file() or digest(source) != before):
            raise ValueError(f"Baseline source does not match validated manifest: {name}")
        changed[name] = {"before_sha256": before, "sha256": digest(path)}
manifest = {
    "version": 1, "date": "2026-11-04", "source_manifest_sha256": digest(ROOT / "SOURCE_COPY_MANIFEST.json"),
    "scope": ["Resolved backend selects PCA-only initial and candidate training",
              "Preserve global-ratio fold/pseudo rules and full BiCov training",
              "Load old full bundles and new declared PCA-only bundles",
              "Exclude isolated benchmarks and test scratch from persistent program mirrors",
              "Read-only XML/TXT RS reports with physical-component deduplication and explicit coverage"],
    "files": changed,
}
(ROOT / "SUBSPACE_TRAINING_PATCH_MANIFEST.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(f"Recorded {len(changed)} changed Python files")
