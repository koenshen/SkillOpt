"""Launch, inspect and run the four SearchQA arms in isolated tmux sessions."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.searchqa_collab.data import verify_split

ARMS = ("full", "mild", "history", "random")
DATA = ROOT / "data" / "searchqa_split"
PYTHON = ROOT / ".venv" / "bin" / "python"
SCRIPT = Path(__file__).resolve()


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def api_settings() -> tuple[str, str, str]:
    values = [os.environ.get("OPENAI_COMPATIBLE_" + name, "").strip()
              for name in ("BASE_URL", "MODEL", "API_KEY")]
    if not all(values):
        raise ValueError("请填写 OPENAI_COMPATIBLE_BASE_URL、OPENAI_COMPATIBLE_MODEL 和 OPENAI_COMPATIBLE_API_KEY")
    base, model, key = values
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Base URL 应为纯 HTTP(S) 地址，密钥请放在 API_KEY 中。")
    return base.rstrip("/"), model, key


def preflight(base: str, model: str, key: str) -> dict:
    from openai import OpenAI
    from skillopt.utils.json_utils import extract_json

    prompts = {
        "target": "Copy this word inside <answer> tags: blue. Only return the tagged word.",
        "optimizer": 'Return just this JSON object: {"ok": true}.',
    }
    report = {}
    with OpenAI(api_key=key, base_url=base, timeout=120, max_retries=0) as client:
        for role, prompt in prompts.items():
            try:
                result = client.chat.completions.create(model=model, max_tokens=131072,
                    messages=[{"role": "user", "content": prompt}])
                choice = result.choices[0]
                content = (choice.message.content or "").strip()
                valid = (bool(re.search(r"<answer>\s*blue\s*</answer>", content, re.I))
                         if role == "target" else extract_json(content) == {"ok": True})
                if not valid or choice.finish_reason != "stop":
                    raise ValueError(f"返回格式或完成状态不符合要求 (finish_reason={choice.finish_reason})")
                usage = result.usage
                if not all(isinstance(getattr(usage, k, None), int) and getattr(usage, k) > 0
                           for k in ("prompt_tokens", "completion_tokens")):
                    raise ValueError("服务未返回有效的输入和输出 token 计量")
                report[role] = {"requested_max_tokens": 131072, "returned_model": result.model,
                                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                                "completion_tokens": getattr(usage, "completion_tokens", None)}
            except Exception as exc:
                raise ValueError(f"{role} API 预检失败：{str(exc).replace(key, '[redacted]')[:400]}") from None
    return report


def command(batch: Path, spec: dict, arm: str) -> list[str]:
    smoke = spec["profile"] == "smoke"
    split = batch / "smoke_split" if smoke else DATA
    mode = arm if arm in ("history", "random") else "all"
    opts = [
        "model.backend=openai_compatible", "model.optimizer_backend=openai_compatible",
        "model.target_backend=openai_compatible", f"model.optimizer={spec['model']}",
        f"model.target={spec['model']}", f"env.split_dir={split}", f"env.out_root={batch / arm}",
        "env.limit=0", "env.workers=24", "gradient.analyst_workers=24", "env.max_completion_tokens=131072",
        f"train.num_epochs={2 if smoke else 4}", f"train.train_size={spec['train_count']}",
        f"train.batch_size={spec['train_count'] if smoke else 40}", "train.accumulation=1", "train.seed=42",
        f"train.sampling_mode={mode}", "train.easy_keep_ratio=0.25",
        "evaluation.use_gate=true", "evaluation.eval_test=true", "evaluation.sel_env_num=0",
        "evaluation.test_env_num=0", f"evaluation.selection_early_stop={str(arm != 'full').lower()}",
        "evaluation.selection_early_stop_batch=4", "evaluation.train_early_stop=false",
    ]
    if mode == "random":
        opts.append(f"train.sampling_reference={batch / 'history'}")
    if smoke:
        opts.extend(["optimizer.use_slow_update=false", "optimizer.use_meta_skill=false"])
    return [str(PYTHON), "-Bu", "scripts/train.py", "--config", "configs/searchqa/default.yaml",
            "--cfg-options", *opts]


def smoke_split(batch: Path, spec: dict) -> None:
    for split, count in (("train", spec["train_count"]), ("val", spec["dev_count"]), ("test", spec["test_count"])):
        rows = json.loads((DATA / split / "items.json").read_text(encoding="utf-8"))
        dest = batch / "smoke_split" / split
        dest.mkdir(parents=True)
        (dest / "items.json").write_text(json.dumps(rows[:count], ensure_ascii=False), encoding="utf-8")


def launch(profile: str) -> None:
    if not PYTHON.is_file() or not shutil.which("tmux"):
        raise ValueError("请先运行 bash scripts/searchqa_collab/setup.sh")
    base, model, key = api_settings()
    verify_split(DATA)
    print("正在用两个短请求核对答题和优化器接口……", file=sys.stderr, flush=True)
    receipt = preflight(base, model, key)
    smoke = profile == "smoke"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    nonce = uuid.uuid4().hex[:10]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip(".-")[:72] or "model"
    batch = ROOT / "outputs" / "searchqa" / f"searchqa_{slug}_{timestamp}_{nonce}_{profile}"
    batch.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    sessions = {a: f"sq-{nonce}-{a}" for a in ARMS}
    spec = dict(format_version=1, batch_id=batch.name, benchmark="SearchQA", profile=profile,
                code_commit=commit, model=model, base_url=base, workers=24, seed=42,
                train_count=6 if smoke else 400, dev_count=8 if smoke else 200,
                test_count=4 if smoke else 1400, planned_steps=2 if smoke else 40,
                arms={a: a for a in ARMS}, sessions=sessions)
    save_json(batch / "preflight.json", receipt)
    if smoke:
        smoke_split(batch, spec)
    env = os.environ.copy()
    for name in list(env):
        if name.startswith(("OPTIMIZER_OPENAI_COMPATIBLE_", "TARGET_OPENAI_COMPATIBLE_")):
            del env[name]
    env.update(OPENAI_COMPATIBLE_API_KEY=key, OPENAI_COMPATIBLE_BASE_URL=base, OPENAI_COMPATIBLE_MODEL=model,
               OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS="131072", TARGET_OPENAI_COMPATIBLE_MAX_TOKENS="131072",
               SKILLOPT_WORKERS="24", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    # A fresh tmux server for each arm inherits only this launch's API settings.
    print(f"本批目录：{batch}", file=sys.stderr)
    created = []
    try:
        for arm, name in sessions.items():
            (batch / arm).mkdir()
            worker = shlex.join([str(PYTHON), "-Bu", str(SCRIPT), "_arm", str(batch), arm])
            subprocess.run(["tmux", "-L", name, "-f", "/dev/null", "new-session", "-d", "-s", name,
                            "-n", "train", "-c", str(ROOT), "exec " + worker], env=env, check=True)
            created.append(name)
            print(f"{arm}: tmux -L {name} attach -t {name}", file=sys.stderr)
        save_json(batch / "manifest.json", spec)
    except BaseException:
        for name in created:
            subprocess.run(["tmux", "-L", name, "kill-server"], capture_output=True)
        raise
    for tool, args in ((SCRIPT, ["status"]), (SCRIPT.with_name("pack.py"), [])):
        print(shlex.join([str(PYTHON), str(tool), *args, str(batch)]), file=sys.stderr)
    print(batch, flush=True)  # README captures stdout as BATCH_DIR.


def worker(batch: Path, arm: str) -> int:
    # Start paid training only after all four private sessions exist.
    manifest = batch / "manifest.json"
    deadline = time.monotonic() + 60
    while not manifest.is_file():
        if time.monotonic() >= deadline:
            raise ValueError("启动器未完成四组初始化，请重新启动新批次")
        time.sleep(0.1)
    spec = json.loads(manifest.read_text())
    code = 1
    try:
        key = os.environ["OPENAI_COMPATIBLE_API_KEY"].encode()
        with (batch / arm / "run.log").open("xb") as log:
            with subprocess.Popen(command(batch, spec, arm), cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as process:
                for line in process.stdout:
                    line = line.replace(key, b"[redacted]")
                    log.write(line)
                    log.flush()
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                code = process.wait()
    finally:
        save_json(batch / arm / "exit.json", {"exit_code": code})
    return code


def status(batch: Path) -> None:
    spec = json.loads((batch / "manifest.json").read_text())
    for arm, name in spec["sessions"].items():
        root = batch / arm
        hist = root / "history.json"
        steps = len(json.loads(hist.read_text())) if hist.exists() else 0
        exit_file = root / "exit.json"
        if exit_file.exists():
            rc = json.loads(exit_file.read_text())["exit_code"]
            state = "已完成" if rc == 0 else f"失败（退出码 {rc}）"
        else:
            alive = subprocess.run(["tmux", "-L", name, "has-session", "-t", name],
                                   capture_output=True).returncode == 0
            state = "运行中" if alive else "中断"
        print(f"{arm}: {state}，{steps}/{spec['planned_steps']} 步，日志 {root / 'run.log'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start")
    start.add_argument("--profile", choices=("full", "smoke"), default="full")
    actions.add_parser("status").add_argument("batch", type=Path)
    run = actions.add_parser("_arm")
    run.add_argument("batch", type=Path)
    run.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    if (ROOT / ".searchqa-tools/bin/tmux").is_file():
        os.environ["PATH"] = str(ROOT / ".searchqa-tools/bin") + os.pathsep + os.environ["PATH"]
    try:
        if args.action == "start":
            launch(args.profile)
        elif args.action == "status":
            status(args.batch.resolve())
        else:
            sys.exit(worker(args.batch.resolve(), args.arm))
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"SearchQA: {exc}\n")


if __name__ == "__main__":
    main()
