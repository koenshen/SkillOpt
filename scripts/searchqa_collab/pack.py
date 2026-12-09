"""Validate one finished SearchQA batch and package its four runs for delivery."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("full", "mild", "history", "random")
PROFILES = {"full": (400, 200, 1400, 40), "smoke": (6, 8, 4, 2)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(root: Path, relative: str) -> Path:
    path = root / relative
    require(path.resolve() == path and path.is_file(), f"缺少文件或路径含符号链接：{path}")
    return path


def verify_test(path: Path, expected_ids: set[str], hard: float, soft: float) -> dict:
    seen = set()
    em_sum, f1_sum = 0.0, 0.0
    failures = empty = 0
    with path.open(encoding="utf-8") as results:
        for line in results:
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row["id"]
            require(item_id in expected_ids and item_id not in seen, f"test ID 重复或不属于固定划分：{path} {item_id}")
            seen.add(item_id)
            em, f1 = row["hard"], row["soft"]
            require(em in (0, 1) and 0 <= f1 <= 1, f"test 分数无效：{path} {item_id}")
            em_sum += em
            f1_sum += f1
            failures += (row["agent_ok"] is not True or row.get("phase") in ("error", "timeout")
                         or str(row.get("fail_reason", "")).startswith(("error:", "unexpected:")))
            empty += not str(row.get("predicted_answer") or "").strip()
    require(seen == expected_ids, f"test 答卷未齐：{path} 仅有 {len(seen)}/{len(expected_ids)} 个唯一题号")
    em, f1 = em_sum / len(seen), f1_sum / len(seen)
    require(math.isclose(em, hard, abs_tol=1e-8) and math.isclose(f1, soft, abs_tol=1e-8),
            f"test 逐题分数和 summary.json 不符：{path}")
    return {"items": len(seen), "em": em, "f1": f1, "execution_errors": failures, "empty_answers": empty}


def validate_arm(batch: Path, arm: str, manifest: dict, expected_ids: set[str]) -> tuple[dict, list[int]]:
    run = batch / arm
    if not (run / "exit.json").is_file():
        raise ValueError(f"{arm} 尚无完成标记，请查看 {run / 'run.log'}")
    exit_code = read_json(check_file(run, "exit.json"))["exit_code"]
    require(type(exit_code) is int and exit_code == 0, f"{arm} 退出码为 {exit_code}，请查看 {run / 'run.log'}")
    for name in ("run.log", "best_skill.md"):
        check_file(run, name)
    summary = read_json(check_file(run, "summary.json"))
    config = read_json(check_file(run, "config.json"))
    steps = manifest["planned_steps"]
    epochs = 4 if manifest["profile"] == "full" else 2
    per_epoch = steps // epochs
    mode = arm if arm in ("history", "random") else "all"
    expected = {
        "env": "searchqa", "num_epochs": epochs, "steps_per_epoch": per_epoch,
        "train_size": manifest["train_count"], "batch_size": manifest["train_count"] // per_epoch,
        "accumulation": 1, "workers": manifest["workers"], "analyst_workers": manifest["workers"],
        "optimizer_model": manifest["model"], "target_model": manifest["model"],
        "eval_test": True, "use_gate": True, "train_early_stop": False, "sampling_mode": mode,
        "easy_keep_ratio": 0.25, "selection_early_stop": arm != "full", "selection_early_stop_batch": 4,
    }
    for key, value in expected.items():
        require(config.get(key) == summary["config"].get(key) == value, f"{arm} 配置与本批不符：{key}")
    require(Path(config["out_root"]).parts[-2:] == (batch.name, arm), f"{arm} 输出来自另一批次")
    if arm == "random":
        require(Path(config["sampling_reference"]).parts[-2:] == (batch.name, "history"),
                "随机对照的配对来源不是本批 history")
    history = read_json(check_file(run, "history.json"))
    state = read_json(check_file(run, "runtime_state.json"))
    require(summary["total_steps"] == state["last_completed_step"] == len(history) == steps,
            f"{arm} 完成的训练步不齐，应有 {steps} 步")
    sizes = []
    costs = {"prompt_tokens": 0, "completion_tokens": 0}
    for step, record in enumerate(history, 1):
        require(record["step"] == step and record["epoch"] == (step - 1) // per_epoch + 1,
                f"{arm} 第 {step} 步序号或 epoch 有误")
        n = record["rollout_n"]
        require(type(n) is int and 0 < n <= expected["batch_size"], f"{arm} 第 {step} 步答题数有误")
        if mode == "all" or record["epoch"] == 1:
            require(n == expected["batch_size"], f"{arm} 第 {step} 步缺少应答的训练题")
        sizes.append(n)
        for key in costs:
            for usage in record["tokens"].values():
                used = usage[key]
                require(type(used) is int and used >= 0, f"{arm} 第 {step} 步用量字段无效：{key}")
                costs[key] += used
    require(all(value > 0 for value in costs.values()),
            f"{arm} 缺少训练＋dev 的有效输入或输出 token 统计，请检查模型服务的 usage 字段")
    tests = {}
    for name, phase, prefix in (("baseline", "test_eval_baseline", "baseline_test"),
                                ("best", "test_eval", "test"), ("final", "test_eval_final", "final_test")):
        tests[name] = verify_test(check_file(run, f"{phase}/results.jsonl"), expected_ids,
                                  summary[prefix + "_hard"], summary[prefix + "_soft"])
    return {"steps": steps, "train_rollouts": sum(sizes), "step_train_dev_tokens": costs, "test": tests}, sizes


def validate(batch: Path) -> dict:
    manifest = read_json(check_file(batch, "manifest.json"))
    require(manifest["format_version"] == 1 and manifest["batch_id"] == batch.name, "批次名或清单版本不符")
    require(manifest["arms"] == {arm: arm for arm in ARMS}, "批次清单中的四个实验目录不符")
    require(re.fullmatch(r"[0-9a-f]{40}", manifest["code_commit"]) is not None, "缺少有效代码提交 SHA")
    require(isinstance(manifest["model"], str) and manifest["model"].strip(), "缺少模型名称")
    profile = manifest["profile"]
    counts = tuple(manifest[k] for k in ("train_count", "dev_count", "test_count", "planned_steps"))
    require(PROFILES.get(profile) == counts, f"批次规模与 {profile} 不符")
    require(manifest["workers"] == 24, "批次并发配置与实验协议不符")
    ids = read_json(ROOT / "data/searchqa_id_split/test/items.json")
    expected_ids = {item["id"] for item in ids[:manifest["test_count"]]}
    check_file(batch, "preflight.json")
    receipt = {"batch_id": batch.name, "profile": profile, "code_commit": manifest["code_commit"],
               "model": manifest["model"], "arms": {}}
    sizes = {}
    for arm in ARMS:
        receipt["arms"][arm], sizes[arm] = validate_arm(batch, arm, manifest, expected_ids)
    require(sizes["history"] == sizes["random"], "OHEM 和随机对照的逐步训练题数不匹配")
    return receipt


def packable(name: str) -> bool:
    name = name.lower()
    stem = name.split(".")[0].replace("-", "_")
    if name.startswith(".") or stem in {"__pycache__", "cache", "caches", "env", "environment", "environ", "venv",
                                        "node_modules", "auth", "secret", "secrets", "credentials",
                                        "key", "keys", "service_account", "id_rsa", "id_ed25519"}:
        return False
    if any(part in name for part in ("credentials.", "api_key", "api-key", "private_key", "private-key")):
        return False
    return not name.endswith((".env", ".pem", ".key", ".p12", ".pfx", ".pyc"))


def pack(batch_dir: Path) -> Path:
    batch = batch_dir.absolute()
    require(not batch.is_symlink(), "请传入真实批次目录")
    batch = batch.resolve(strict=True)
    receipt = validate(batch)
    archive = batch.parent / (batch.name + ".tar.gz")
    checksum = batch.parent / (archive.name + ".sha256")
    with tempfile.TemporaryDirectory(prefix=".searchqa-pack-", dir=batch.parent) as staging:
        bundle = Path(staging) / archive.name
        with tarfile.open(bundle, mode="w:gz", compresslevel=3) as tar:
            for name in ("manifest.json", "preflight.json"):
                tar.add(check_file(batch, name), arcname=f"{batch.name}/{name}", recursive=False)
            content = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode()
            info = tarfile.TarInfo(f"{batch.name}/delivery.json")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
            for arm in ARMS:
                for base, dirs, files in os.walk(batch / arm, followlinks=False):
                    parent = Path(base)
                    dirs[:] = sorted(d for d in dirs if packable(d) and not (parent / d).is_symlink())
                    for name in sorted(files):
                        path = parent / name
                        if packable(name) and not path.is_symlink() and path.is_file():
                            tar.add(path, arcname=str(path.relative_to(batch.parent)), recursive=False)
        with bundle.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        checksum_tmp = Path(staging) / checksum.name
        checksum_tmp.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
        bundle.chmod(0o600)
        checksum_tmp.chmod(0o600)
        os.replace(bundle, archive)
        os.replace(checksum_tmp, checksum)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="启动时打印的批次目录")
    args = parser.parse_args()
    try:
        result = pack(args.batch)
    except (OSError, ValueError, TypeError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"无法打包 {args.batch}：{exc}\n")
    print(f"请发回 {result}\nSHA256 文件：{result}.sha256")


if __name__ == "__main__":
    main()
