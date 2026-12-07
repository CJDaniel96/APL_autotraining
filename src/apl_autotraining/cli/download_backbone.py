"""Fetch and verify the pinned DINOv2 backbone used by nonCHIPRC."""

import argparse
import hashlib
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from apl_autotraining.deployment import layout

MODEL_DIR = Path("assets/dinov2-with-registers-base")
REVISION = "a1d738ccfa7ae170945f210395d99dde8adb1805"
SOURCE = f"https://huggingface.co/facebook/dinov2-with-registers-base/resolve/{REVISION}"
FILES = {
    "config.json": "6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0",
    "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    "model.safetensors": "7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362",
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Move it aside and rerun, or replace it with the pinned file."
        )


def download(destination: Path, expected: str) -> None:
    request = Request(
        f"{SOURCE}/{destination.name}",
        headers={"User-Agent": "APL-Autotraining"},
    )
    temporary = None
    try:
        with urlopen(request, timeout=60) as response:
            with NamedTemporaryFile(
                dir=destination.parent, suffix=".part", delete=False
            ) as stream:
                temporary = Path(stream.name)
                checksum = hashlib.sha256()
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    checksum.update(chunk)
        if checksum.hexdigest() != expected:
            raise ValueError(
                f"Downloaded {destination.name} failed SHA-256 verification."
            )
        if destination.exists():
            verify(destination, expected)
        else:
            temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify local files without downloading",
    )
    parser.add_argument(
        "--directory",
        type=Path,
        help="Path to the DINOv2 model directory",
    )
    args = parser.parse_args()
    directory = (args.directory or layout.bundle_root() / MODEL_DIR).resolve()
    try:
        if not args.check:
            directory.mkdir(parents=True, exist_ok=True)
        for name, expected in FILES.items():
            destination = directory / name
            if args.check or destination.exists():
                verify(destination, expected)
            else:
                print(f"Downloading {name}...", flush=True)
                download(destination, expected)
            print(f"Verified {name}")
    except (OSError, HTTPException, ValueError) as error:
        print(f"DINOv2 setup failed: {error}", file=sys.stderr)
        return 1
    print(f"DINOv2 backbone ready at {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
