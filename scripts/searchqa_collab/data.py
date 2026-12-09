"""Prepare and verify the fixed SearchQA inputs used by the collaboration run."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.materialize_searchqa import REQUIRED_FIELDS, load_manifest_ids, materialize_searchqa_splits


ID_DIR = ROOT / "data/searchqa_id_split"
DEFAULT_SPLIT = ROOT / "data/searchqa_split"
REPO = "lucadiliello/searchqa"
REVISION = "c1a979068ba118d85467179b704031d113d689cc"
SHARDS = (
    "data/train-00000-of-00001-55e7116bea868a35.parquet",
    "data/validation-00000-of-00001-2092e81367c2ca98.parquet",
)
# sha256 of the canonical list of (id, question, context, answers) records
# from the original CPU runs, including their order.
FINGERPRINTS = {
    "train": (400, "ccbe23adfb616a13df6e407839a8720d5bf5c3a63f8854e290c323f2d890bfcd"),
    "val": (200, "ff503ed9e7cf1f8b54823bb8d19cf7eb93678931acd07e09ea687b88a6ff2798"),
    "test": (1400, "d466de45dd83dc4f3a9e4c3d02f7c63961d86cc66862fb4930e6226ef6f6f0c0"),
}


def verify_split(path: Path | str) -> dict[str, int]:
    """Check the materialized files against both the ID list and original content."""
    path = Path(path)
    expected_ids = load_manifest_ids(ID_DIR)
    counts = {}
    seen = set()
    for split, (count, fingerprint) in FINGERPRINTS.items():
        items_file = path / split / "items.json"
        # SplitDataLoader opens the first JSON file in each split directory.
        if set(items_file.parent.glob("*.json")) != {items_file}:
            raise ValueError(f"Expected exactly {items_file} in {items_file.parent}")
        with items_file.open(encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError(f"{items_file}: expected {count} items")
        fields = {"id", *REQUIRED_FIELDS}
        if any(not isinstance(row, dict) or row.keys() != fields for row in rows):
            raise ValueError(f"{items_file}: expected only id, question, context and answers")
        ids = [row["id"] for row in rows]
        if ids != expected_ids[split] or len(set(ids)) != count or seen.intersection(ids):
            raise ValueError(f"{items_file}: item IDs, split membership or order differ from the fixed split")
        encoded = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != fingerprint:
            raise ValueError(f"{items_file}: SearchQA content fingerprint mismatch")
        seen.update(ids)
        counts[split] = count
    return counts


def _source_rows():
    from huggingface_hub import hf_hub_download
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    wanted = pa.array([i for group in load_manifest_ids(ID_DIR).values() for i in group])
    for shard in SHARDS:
        source = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=shard,
                                 revision=REVISION, token=False)
        with pq.ParquetFile(source) as parquet:
            for batch in parquet.iter_batches(batch_size=512, columns=["key", *REQUIRED_FIELDS]):
                yield from batch.filter(pc.is_in(batch.column("key"), value_set=wanted)).to_pylist()


def prepare(output: Path) -> dict[str, int]:
    output = Path(output)
    if output.exists() or output.is_symlink():
        return verify_split(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        staged = Path(scratch) / "split"
        materialize_searchqa_splits(
            ID_DIR, staged, {"source": _source_rows()}, dataset_name=f"{REPO}@{REVISION}"
        )
        counts = verify_split(staged)
        if output.exists() or output.is_symlink():
            return verify_split(output)
        try:
            staged.rename(output)
        except OSError:
            # Another preparation may have published the same split meanwhile.
            if output.exists() or output.is_symlink():
                return verify_split(output)
            raise
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        counts = verify_split(args.split_dir) if args.verify_only else prepare(args.split_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"SearchQA: {exc}\n")
    print(f"Verified SearchQA {counts} at {args.split_dir.resolve()}")


if __name__ == "__main__":
    main()
