"""Materialize archived synthetic and analytical records into a disposable workspace."""
import gzip
import hashlib
import json
import shutil
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent

def prepare(destination: Path):
    destination = destination.resolve()
    if destination == ROOT or ROOT in destination.parents:
        raise ValueError("Choose a fresh directory outside the repository.")
    if destination.exists():
        raise FileExistsError("Destination exists; choose an unused directory.")
    destination.mkdir(parents=True)
    for f in ROOT.rglob("*.py"):
        if "data" in f.relative_to(ROOT).parts:
            continue
        dst = destination / f.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst)
    for e in json.loads((ROOT / "data/manifest.json").read_text()):
        raw = b"".join((ROOT / x).read_bytes() for x in e["sources"])
        if e["encoding"] == "gzip":
            raw = gzip.decompress(raw)
        if len(raw) != e["bytes"] or hashlib.sha256(raw).hexdigest() != e["sha256"]:
            raise ValueError(f"Archive verification failed: {e['target']}")
        dst = destination / e["target"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
    shutil.copyfile(ROOT / "requirements.txt", destination / "requirements.txt")
    print(f"Prepared and verified {destination}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
