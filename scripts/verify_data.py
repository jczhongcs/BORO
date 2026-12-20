"""Verify a named subset of the reference inventory from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPES = {
    "source": ("data/source/", "data/processed/prsm/train_files.csv", "data/processed/prsm/test_files.csv"),
    "ade": ("data/raw/ade/",),
    "prsm": ("data/raw/prsm/", "data/pretrained/prsm/"),
    "ade-splits": ("data/processed/ade/seed_",),
    "prsm-cache": ("data/processed/prsm/train.npz", "data/processed/prsm/test/"),
    "controlled": ("data/processed/controlled/",),
    "ir": ("data/pretrained/e5/", "data/processed/ir/fiqa_train_", "data/processed/ir/nfcorpus_train_",
           "data/processed/ir/scifact_train_"),
    "all": ("data/",),
}


def verify(scope, root=ROOT):
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    if len({item["path"] for item in files}) != len(files):
        raise ValueError("Duplicate paths in data manifest")
    for category, report in manifest["summary"].items():
        selected = [item for item in files if item["category"] == category]
        if len(selected) != report["files"] or sum(i["size_bytes"] for i in selected) != report["size_bytes"]:
            raise ValueError(f"Inconsistent manifest totals for {category}")
    count = 0
    for item in files:
        if not item["path"].startswith(SCOPES[scope]):
            continue
        path = root / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See docs/data_sources.md for this scope.")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != item["sha256"] or path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Size or SHA-256 mismatch for {item['path']}")
        count += 1
    if not count:
        raise ValueError(f"Empty inventory for {scope}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, default="source")
    args = parser.parse_args()
    print(f"Verified {verify(args.scope)} files in {args.scope}.")
