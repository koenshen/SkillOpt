import hashlib
import json

import pytest

from scripts.searchqa_collab import data


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch):
    manifests = tmp_path / "ids"
    rows = []
    digests = {}
    for split, keys in {"train": ["b", "a"], "val": ["c"], "test": ["d"]}.items():
        folder = manifests / split
        folder.mkdir(parents=True)
        (folder / "items.json").write_text(json.dumps([{"id": k} for k in keys]))
        expected = []
        for key in keys:
            fields = dict(question=f"{key}?", context=f"passage {key}", answers=[key, key.upper()])
            rows.append({"key": key, **fields})
            expected.append({"id": key, **fields})
        raw = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
        digests[split] = (len(keys), hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(data, "ID_DIR", manifests)
    monkeypatch.setattr(data, "FINGERPRINTS", digests)
    monkeypatch.setattr(data, "_source_rows", lambda: reversed(rows))
    return tmp_path / "data" / "split", rows


def test_prepare_verify_and_reuse(tiny_dataset, monkeypatch):
    dest, _ = tiny_dataset
    assert data.prepare(dest) == {"train": 2, "val": 1, "test": 1}
    monkeypatch.setattr(data, "_source_rows", lambda: pytest.fail("Unexpected download"))
    assert data.prepare(dest) == data.verify_split(dest)


@pytest.mark.parametrize("contamination", ["wrong_text", "wrong_order", "extra_file"])
def test_refuses_contaminated_data(tiny_dataset, contamination):
    dest, _ = tiny_dataset
    data.prepare(dest)
    file = dest / "train" / "items.json"
    rows = json.loads(file.read_text())
    if contamination == "wrong_text":
        rows[0]["context"] = "different"
    elif contamination == "wrong_order":
        rows.reverse()
    else:
        (file.parent / "000.json").write_text("[]")
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        data.prepare(dest)
    assert json.loads(file.read_text()) == rows


def test_failed_download_is_never_published(tiny_dataset, monkeypatch):
    dest, rows = tiny_dataset
    monkeypatch.setattr(data, "_source_rows", lambda: rows[:-1])
    with pytest.raises(RuntimeError, match="missing"):
        data.prepare(dest)
    assert not dest.exists()
