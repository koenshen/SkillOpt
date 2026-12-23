"""Offline checks for TriviaQA's fixed splits and file format."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.materialize_triviaqa import load_manifest, materialize_triviaqa_splits


def _row(key):
    return {
        "question_id": key,
        "question": f"  Question {key}? ",
        "answer": {"value": "Café", "aliases": ["Café", "Cafe", "<unk>"], "type": "FreeForm"},
        "question_source": "example/source",
        "entity_pages": {"title": ["Wiki"], "wiki_context": ["Body"]},
        "search_results": {"title": ["Web"], "search_context": ["Snippet"]},
    }


def _expected(key):
    return {
        "id": key,
        "question": f"Question {key}?",
        "context": "[DOC] Wiki\nBody\n\n[DOC] Web\nSnippet",
        "answers": ["Café", "Cafe"],
        "task_type": "FreeForm",
        "source": "source",
    }


@pytest.fixture
def manifest_dir(tmp_path):
    root = tmp_path / "ids"
    manifest = {
        "source_repo": "mandarjoshi/trivia_qa",
        "source_revision": "fixture",
        "config_name": "rc.web",
        "source_split": "validation",
        "counts": {},
        "materialized_sha256": {},
    }
    for split, ids in {"train": ["b", "a"], "val": ["c"], "test": ["d"]}.items():
        (root / split).mkdir(parents=True)
        (root / split / "items.json").write_text(json.dumps([{"id": k} for k in ids]), encoding="utf-8")
        data = json.dumps([_expected(k) for k in ids], ensure_ascii=False, indent=2).encode()
        manifest["counts"][split] = len(ids)
        manifest["materialized_sha256"][split] = hashlib.sha256(data).hexdigest()
    (root / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_committed_ids_are_unique_and_complete():
    root = Path(__file__).resolve().parents[1] / "data" / "triviaqa_id_split"
    manifest, ids = load_manifest(root)
    assert manifest["counts"] == {"train": 1600, "val": 200, "test": 1000}
    assert set(manifest["materialized_sha256"]) == set(ids)


def test_fixed_order_and_original_serialization(manifest_dir, tmp_path):
    out = tmp_path / "out"
    rows = (_row(k) for k in ["d", "unselected", "a", "c", "b"])
    materialize_triviaqa_splits(rows, *load_manifest(manifest_dir), out)
    for split, keys in {"train": ["b", "a"], "val": ["c"], "test": ["d"]}.items():
        expected = json.dumps([_expected(k) for k in keys], ensure_ascii=False, indent=2).encode()
        assert (out / split / "items.json").read_bytes() == expected


@pytest.mark.parametrize("keys", [["a", "a"], ["a", "c"]])
def test_reject_duplicate_ids_within_or_across_splits(manifest_dir, keys):
    (manifest_dir / "train" / "items.json").write_text(json.dumps([{"id": k} for k in keys]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate TriviaQA ID"):
        load_manifest(manifest_dir)


@pytest.mark.parametrize("keys, error", [("abc", "missing"), ("abcdd", "Duplicate")])
def test_reject_missing_or_ambiguous_source_ids(manifest_dir, tmp_path, keys, error):
    with pytest.raises(ValueError, match=error):
        materialize_triviaqa_splits(map(_row, keys), *load_manifest(manifest_dir), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_checksum_failure_in_last_split_preserves_previous_files(manifest_dir, tmp_path):
    out = tmp_path / "out"
    (out / "train").mkdir(parents=True)
    original = out / "train" / "items.json"
    original.write_bytes(b"previous")
    rows = list(map(_row, "abcd"))
    rows[-1]["question"] = "Changed"
    with pytest.raises(ValueError, match="test: SHA-256 mismatch"):
        materialize_triviaqa_splits(rows, *load_manifest(manifest_dir), out)
    assert original.read_bytes() == b"previous"
    assert not (out / "val").exists()
