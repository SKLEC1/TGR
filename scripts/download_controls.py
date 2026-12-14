"""Download and verify the checkpoints used by the TGR comparison scripts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://github.com/SKLEC1/TGR/releases/download/v1.0/"
BLOCK = 1024 * 1024


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(BLOCK), b""):
            sha.update(data)
    return sha.hexdigest()


def fetch(record: dict, check_only: bool = False) -> None:
    name = record["model_id"]
    target = ROOT / record["file"]
    if target.parent.resolve() != (ROOT / "weights" / "trained").resolve():
        raise ValueError(f"Unexpected checkpoint directory for {name}")
    if target.is_symlink():
        raise ValueError(f"Refusing a symbolic link for {name}")
    if target.exists():
        if digest(target) not in {record["sha256"], record.get("original_sha256")}:
            raise ValueError(f"Different file already present at {target}. Move it before downloading.")
        print(f"{name}: verified")
        return
    if check_only:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(BASE_URL + target.name, headers={"User-Agent": "TGR-checkpoints/1.0"})
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        part = Path(td) / target.name
        with urlopen(request, timeout=120) as response, part.open("wb") as out:
            for chunk in iter(lambda: response.read(BLOCK), b""):
                out.write(chunk)
        if digest(part) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if target.exists():
            raise FileExistsError(target)
        os.replace(part, target)
    print(f"{name}: downloaded and verified")


def main() -> None:
    entries = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
    names = {entry["model_id"] for entry in entries}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(names),
                        help="Download a subset of the detectors. The default is all ten.")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify existing files without making network requests.")
    args = parser.parse_args()
    for entry in entries:
        if args.models is None or entry["model_id"] in args.models:
            fetch(entry, args.check_only)


if __name__ == "__main__":
    main()
