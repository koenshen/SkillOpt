import hashlib
import json
import tarfile

import pytest

from scripts.searchqa_collab import pack as delivery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / "smoke-example"
    write(root / "manifest.json", {
        "format_version": 1, "profile": "smoke", "batch_id": root.name,
        "arms": dict(zip(delivery.ARMS, delivery.ARMS)), "code_commit": "a" * 40, "workers": 24,
        "model": "example", "train_count": 6, "dev_count": 8, "test_count": 4, "planned_steps": 2,
    })
    write(root / "preflight.json", {"ok": True})
    ids = delivery.read_json(delivery.ROOT / "data/searchqa_id_split/test/items.json")[:4]
    answers = [dict(row, hard=0, soft=0.5, agent_ok=True, predicted_answer="answer") for row in ids]
    answers[0].update(soft=0, agent_ok=False, predicted_answer="")
    for arm in delivery.ARMS:
        output = root / arm
        mode = arm if arm in ("history", "random") else "all"
        config = {
            "env": "searchqa", "num_epochs": 2, "steps_per_epoch": 1, "train_size": 6,
            "batch_size": 6, "accumulation": 1, "workers": 24, "analyst_workers": 24,
            "optimizer_model": "example", "target_model": "example", "eval_test": True,
            "use_gate": True, "train_early_stop": False, "sampling_mode": mode,
            "easy_keep_ratio": 0.25, "selection_early_stop": arm != "full", "selection_early_stop_batch": 4,
            "out_root": str(output), "sampling_reference": str(root / "history") if arm == "random" else "",
        }
        write(output / "config.json", config)
        write(output / "exit.json", {"exit_code": 0})
        (output / "run.log").write_text("finished")
        (output / "best_skill.md").write_text("skill")
        write(output / "runtime_state.json", {"last_completed_step": 2})
        summary = {"total_steps": 2, "config": config}
        for phase, key in (("test_eval", "test"), ("test_eval_baseline", "baseline_test"), ("test_eval_final", "final_test")):
            summary[key + "_hard"] = 0
            summary[key + "_soft"] = 0.375
            (output / phase).mkdir()
            (output / phase / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(answers)))
        write(output / "summary.json", summary)
        write(output / "history.json", [
            {"step": i, "epoch": i, "rollout_n": 3 if i == 2 and mode != "all" else 6,
             "tokens": {"rollout": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 3}}}
            for i in (1, 2)
        ])
    return root


def test_delivery_contains_one_verified_batch_and_separate_hash(batch):
    secret = batch.parent / "unrelated.txt"
    secret.write_text("outside")
    (batch / "full" / "latest").symlink_to(secret)
    (batch / "random" / ".env").write_text("private")
    (batch / "random" / "credentials.json").write_text("private")
    write(batch / "split" / "train" / "items.json", [])
    write(batch / "full" / "steps" / "step_0001" / "trajectory_digest.json", {"step": 1})
    archive = delivery.pack(batch)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (archive.parent / (archive.name + ".sha256")).read_text() == f"{checksum}  {archive.name}\n"
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        assert all(name.startswith(batch.name + "/") for name in names)
        assert not any(name.endswith(("latest", ".env", "credentials.json", "train/items.json")) for name in names)
        assert f"{batch.name}/full/steps/step_0001/trajectory_digest.json" in names
        receipt = json.load(tar.extractfile(f"{batch.name}/delivery.json"))
        assert receipt["arms"]["random"]["test"]["best"] == {
            "items": 4, "em": 0, "f1": 0.375, "execution_errors": 1, "empty_answers": 1,
        }
        assert receipt["arms"]["random"]["step_train_dev_tokens"] == {"prompt_tokens": 20, "completion_tokens": 6}


@pytest.mark.parametrize("defect", [
    "running", "failed", "missing_id", "duplicate_id", "foreign_arm", "unmatched", "score",
    "missing_input_usage", "missing_output_usage",
])
def test_no_bundle_for_partial_or_mixed_output(batch, defect):
    folder = batch / "random"
    if defect == "running":
        (folder / "exit.json").unlink()
    elif defect == "failed":
        write(folder / "exit.json", {"exit_code": 1})
    elif defect in ("duplicate_id", "missing_id"):
        target = folder / "test_eval" / "results.jsonl"
        rows = target.read_text().splitlines()
        rows = rows[:-1] if defect == "missing_id" else rows[:-1] + [rows[0]]
        target.write_text("\n".join(rows))
    elif defect == "foreign_arm":
        config = delivery.read_json(folder / "config.json")
        config["out_root"] = str(batch.parent / "another-batch" / "random")
        write(folder / "config.json", config)
    elif defect == "unmatched":
        rows = delivery.read_json(folder / "history.json")
        rows[1]["rollout_n"] = 4
        write(folder / "history.json", rows)
    elif defect in ("missing_input_usage", "missing_output_usage"):
        rows = delivery.read_json(folder / "history.json")
        field = "prompt_tokens" if defect == "missing_input_usage" else "completion_tokens"
        for row in rows:
            row["tokens"]["rollout"][field] = 0
        write(folder / "history.json", rows)
    elif defect == "score":
        summary = delivery.read_json(folder / "summary.json")
        summary["test_soft"] = 1.0
        write(folder / "summary.json", summary)
    with pytest.raises(ValueError):
        delivery.pack(batch)
    assert not (batch.parent / (batch.name + ".tar.gz")).exists()
