"""Restore the fixed TriviaQA rc.web splits in the order of the released IDs.

Run `python scripts/materialize_triviaqa.py` to rebuild data/triviaqa_split.
The manifest pins the source revision and hashes of all three runnable files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.qa_split_utils import doc_block, join_doc_blocks  # noqa: E402

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "data" / "triviaqa_id_split")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "triviaqa_split")
    return parser.parse_args()


def _answers(row: dict) -> list[str]:
    answer = row.get("answer") or {}
    candidates = [answer.get("value"), *list(answer.get("aliases") or [])]
    out: list[str] = []
    for cand in candidates:
        text = str(cand or "").strip()
        if text and text != "<unk>" and text not in out:
            out.append(text)
    return out


def _context_text(row: dict) -> str:
    blocks: list[str] = []
    pages = row.get("entity_pages") or {}
    for title, body in zip(
        list(pages.get("title") or []), list(pages.get("wiki_context") or [])
    ):
        blocks.append(doc_block(title, body))
    results = row.get("search_results") or {}
    for title, body in zip(
        list(results.get("title") or []), list(results.get("search_context") or [])
    ):
        blocks.append(doc_block(title, body))
    return join_doc_blocks(blocks)


def normalize_row(row: dict) -> dict:
    answers = _answers(row)
    if not answers:
        raise ValueError(f"TriviaQA row {row.get('question_id')!r} has no usable answer")
    answer_type = str((row.get("answer") or {}).get("type") or "unknown")
    return {
        "id": str(row["question_id"]),
        "question": str(row["question"]).strip(),
        "context": _context_text(row),
        "answers": answers,
        # kept for inspection only; the adapter reads just the four fields above
        "task_type": answer_type,
        "source": str(row.get("question_source") or "").rstrip("/").split("/")[-1] or "unknown",
    }


def load_manifest(manifest_dir: Path) -> tuple[dict, dict[str, list[str]]]:
    manifest = json.loads((manifest_dir / "split_manifest.json").read_bytes())
    split_ids = {}
    seen = set()
    for split in SPLITS:
        path = manifest_dir / split / "items.json"
        ids = [item["id"] for item in json.loads(path.read_bytes())]
        if len(ids) != manifest["counts"][split]:
            raise ValueError(f"TriviaQA {split}: unexpected ID count in {path}")
        for item_id in ids:
            if not isinstance(item_id, str) or not item_id:
                raise ValueError(f"Invalid TriviaQA ID in {path}")
            if item_id in seen:
                raise ValueError(f"Duplicate TriviaQA ID {item_id!r} in {path}")
            seen.add(item_id)
        split_ids[split] = ids
    return manifest, split_ids


def materialize_triviaqa_splits(
    rows: Iterable[dict], manifest: dict, split_ids: dict[str, list[str]], output_dir: Path
) -> None:
    wanted = {item_id for ids in split_ids.values() for item_id in ids}
    selected = {}
    for row in rows:
        item_id = str(row["question_id"])
        if item_id not in wanted:
            continue
        if item_id in selected:
            raise ValueError(f"Duplicate TriviaQA source ID {item_id!r}")
        item = normalize_row(row)
        if not item["context"]:
            raise ValueError(f"TriviaQA row {item_id!r} has no usable context")
        selected[item_id] = item

    missing = sorted(wanted - selected.keys())
    if missing:
        raise ValueError(f"TriviaQA source missing {len(missing)} IDs: {missing[:5]}")

    # Verify every split before replacing any file. Match the original UTF-8
    # serialization exactly, including indentation and the absence of a final LF.
    payloads = {}
    for split in SPLITS:
        items = [selected[item_id] for item_id in split_ids[split]]
        data = json.dumps(items, ensure_ascii=False, indent=2).encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        if digest != manifest["materialized_sha256"][split]:
            raise ValueError(f"TriviaQA {split}: SHA-256 mismatch for items.json (got {digest})")
        payloads[split] = data

    for split, data in payloads.items():
        path = output_dir / split / "items.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    info = {
        "benchmark": "triviaqa",
        "source_repo": manifest["source_repo"],
        "source_revision": manifest["source_revision"],
        "config_name": manifest["config_name"],
        "source_split": manifest["source_split"],
        "counts": manifest["counts"],
        "item_fields": ["id", "question", "context", "answers", "task_type", "source"],
        "split_method": "fixed IDs in manifest order",
        "materialized_sha256": manifest["materialized_sha256"],
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.manifest_dir.resolve() == args.output_dir.resolve():
        raise SystemExit("The output directory must differ from the ID manifest directory")
    manifest, split_ids = load_manifest(args.manifest_dir)
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit("Install the dataset dependency with: pip install 'skillopt[searchqa]'") from exc

    rows = load_dataset(
        manifest["source_repo"],
        manifest["config_name"],
        split=manifest["source_split"],
        revision=manifest["source_revision"],
    )
    materialize_triviaqa_splits(rows, manifest, split_ids, args.output_dir)
    print(f"Verified and wrote TriviaQA splits to {args.output_dir.resolve()}: {manifest['counts']}")


if __name__ == "__main__":
    main()
