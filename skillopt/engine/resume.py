"""Explicit step rollback into a fresh directory. Never mutate the source run."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from skillopt.model import openai_compatible_backend
from skillopt.model.openai_compatible_backend import read_step_usage
from skillopt.optimizer.slow_update import inject_empty_slow_update_field, replace_slow_update_field
from skillopt.utils import compute_score, skill_hash

_TRIVIAQA_MANIFEST = Path(__file__).resolve().parents[2] / "data/triviaqa_id_split/split_manifest.json"
_GLM_DESTINATIONS = {
    "apicz": ("z-ai/glm-5.3-flash", "https://apicz.boyuerichdata.com/v1"),
    "scnet": ("GLM-5.3-Flash-Event", "https://api.scnet.cn/api/llm/v1"),
    "siliconflow": ("zai-org/GLM-5.3-Flash", "https://api.siliconflow.cn/v1"),
}
_DEEPSEEK_DESTINATIONS = {
    "sensetime": ("deepseek-v4.1-flash-1017", "https://token.sensetime.com/api/v1"),
    "apicz": ("deepseek-v4.1-flash-1017", "https://apicz.boyuerichdata.com/v1"),
    "scnet": ("DeepSeek-V4.1-Flash-1017-Event", "https://api.scnet.cn/api/llm/v1"),
}
# Lookup only. Keep the exact model IDs for both clients and the migration record.
_SCNET_MODEL_ALIASES = {
    "GLM-5.3-Flash": _GLM_DESTINATIONS["scnet"][0],
    "DeepSeek-V4.1-Flash-1017": _DEEPSEEK_DESTINATIONS["scnet"][0],
}


def _read(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"Cannot resume: {message}")


def _channel_migration(old: dict, cfg: dict, channel: str) -> dict:
    """Check both resolved clients. Old runs may have no persisted source URL."""
    source = old.get("target_model")
    source_key = _SCNET_MODEL_ALIASES.get(source, source)
    # APICZ and SenseTime share a model ID, so either may be the old endpoint.
    sources = {name for name, (model, _) in _DEEPSEEK_DESTINATIONS.items() if model == source_key}
    if sources:
        _require(channel in _DEEPSEEK_DESTINATIONS and bool(sources - {channel}),
                 f"unsupported DeepSeek migration to {channel}")
        expected, endpoint = _DEEPSEEK_DESTINATIONS[channel]
    else:
        _require(channel in _GLM_DESTINATIONS, f"unsupported GLM migration to {channel}")
        source_channel = "scnet" if channel == "apicz" else "apicz"
        if channel == "scnet" and (source, cfg.get("target_model")) in (
            ("GLM-5.3-Flash", "GLM-5.3-Flash-Event"),
            ("GLM-5.3-Flash-Event", "GLM-5.3-Flash"),
        ):
            source_channel = "scnet"
        _require(source_key == _GLM_DESTINATIONS[source_channel][0],
                 f"unsupported {channel} migration for target_model")
        expected, endpoint = _GLM_DESTINATIONS[channel]

    target = cfg.get("target_model")
    _require(_SCNET_MODEL_ALIASES.get(target, target) == expected,
             f"unsupported {channel} migration for target_model")
    for role in ("target", "optimizer"):
        field = f"{role}_model"
        _require(old.get(field) == source and cfg.get(field) == target,
                 f"unsupported {channel} migration for {field}")
        client = openai_compatible_backend._config_for(role)
        _require(cfg.get(f"{role}_backend") == "openai_compatible"
                 and client.base_url.rstrip("/") == endpoint and client.deployment == target,
                 f"unexpected {channel} endpoint or deployment for {role}")
    for name in ("workers", "analyst_workers"):
        _require(all(type(c.get(name)) is int and c[name] > 0 for c in (old, cfg)),
                 f"{name} must be a positive integer")

    fields = ("target_model", "optimizer_model", "workers", "analyst_workers")
    return {
        "source": {k: old[k] for k in fields},
        "destination": {k: cfg[k] for k in fields},
        "destination_endpoint": endpoint,
    }


def _verified_triviaqa_relocation(old: dict, cfg: dict) -> bool:
    if cfg.get("env") != "searchqa" or cfg.get("split_mode") != "split_dir":
        return False
    if any(Path(c.get("split_dir") or "").name != "triviaqa_split" for c in (old, cfg)):
        return False
    try:
        hashes = _read(_TRIVIAQA_MANIFEST)["materialized_sha256"]
        for split in ("train", "val", "test"):
            path = Path(cfg["split_dir"]) / split / "items.json"
            # SplitDataLoader reads the first JSON file in sorted order.
            if min(glob.glob(str(path.parent / "*.json")), default=None) != str(path):
                return False
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[split]:
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def step_tokens(history: list[dict]) -> dict[str, int]:
    return {
        key: sum(stage[key] for rec in history for stage in rec["tokens"].values())
        for key in ("prompt_tokens", "completion_tokens")
    }


def _restore_receipts(rec: dict, record: dict, receipt: Path) -> None:
    """Use the same late-response accounting as the trainer's final summary."""
    for field in ("tokens", "tokens_selection_eval"):
        totals = read_step_usage(receipt, selection_only=field == "tokens_selection_eval")
        for snapshot in (rec, record):
            for stage, counts in snapshot.get(field, {}).items():
                _require(all(totals.get(stage, {}).get(key, 0) >= value for key, value in counts.items()),
                         f"truncated receipts at step {rec['step']}")
        rec[field] = totals


@dataclass(frozen=True)
class Rollback:
    source: Path
    target: Path
    step: int
    channel: str | None = None

    @classmethod
    def from_env(cls, out_root: str | Path) -> Rollback:
        source = os.environ.get("SKILLOPT_RESUME_FROM", "").strip()
        step = os.environ.get("SKILLOPT_RESUME_STEP", "").strip()
        _require(bool(source) and step.isdecimal() and int(step) > 0,
                 "set SKILLOPT_RESUME_FROM and SKILLOPT_RESUME_STEP (first step to redo)")
        channel = os.environ.get("SKILLOPT_RESUME_CHANNEL")
        _require(channel is None or channel in _GLM_DESTINATIONS or channel in _DEEPSEEK_DESTINATIONS,
                 "SKILLOPT_RESUME_CHANNEL must be scnet, sensetime, apicz or siliconflow")
        src, dst = Path(source).expanduser().resolve(strict=True), Path(out_root).resolve()
        _require(src != dst and src not in dst.parents and dst not in src.parents,
                 "source and output directories must be separate")
        if dst.exists():
            _require(all(p.name in {"run.log", "commit.txt"} and p.is_file() and not p.is_symlink()
                         for p in dst.iterdir()), "use a fresh output directory")
        trace = os.environ.get("LLM_TRACE_DIR")
        if trace:
            _require(Path(trace).resolve() == dst / "traces", "point LLM_TRACE_DIR at the new output/traces")
        return cls(src, dst, int(step), channel)

    def prepare(self, cfg: dict, initial: str, dev_items: list[dict]):
        """Validate the whole prefix before publishing any checkpoint files."""
        src, dst = self.source, self.target
        old = _read(src / "config.json")
        allowed = {"out_root"}
        migration = None
        if self.channel is not None:
            migration = _channel_migration(old, cfg, self.channel)
            allowed.update(("target_model", "optimizer_model"))
            if self.channel == "siliconflow":
                allowed.update(("workers", "analyst_workers"))
        changed = sorted(k for k in old.keys() | cfg.keys()
                         if k not in allowed and not k.endswith("api_key") and old.get(k) != cfg.get(k))
        if changed == ["split_dir"] and _verified_triviaqa_relocation(old, cfg):
            changed = []
        _require(not changed, f"configuration mismatch: {changed}")
        _require(cfg["env"] in {"searchqa", "bird"} and cfg["skill_update_mode"] == "patch"
                 and cfg["lr_control_mode"] == "fixed" and not cfg.get("use_skill_aware_reflection")
                 and not cfg.get("slow_update_gate_with_selection") and not cfg.get("train_early_stop"),
                 "unsupported training configuration")
        size = cfg["steps_per_epoch"]
        keep = self.step - 1
        history = _read(src / "history.json")[:keep] if keep else []
        _require(len(history) == keep and self.step <= size * cfg["num_epochs"], "step out of range")
        if not history:
            _require(cfg.get("gate_metric", "hard") == "hard" and not cfg.get("use_semantic_density"),
                     "step 1 requires a plain hard gate")
        files: list[str] = []

        def retain(relative: str) -> Path:
            path = src / relative
            _require(path.is_file() and src in path.resolve().parents, f"missing or unsafe {relative}")
            files.append(relative)
            return path

        ids = {str(x["id"]) for x in dev_items}
        _require(bool(ids) and len(ids) == len(dev_items), "missing or duplicate dev IDs")

        def dev_results(relative: str, expected: int) -> list[dict]:
            with retain(relative).open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            seen = {str(x["id"]) for x in rows}
            _require(len(seen) == len(rows) == expected and seen <= ids
                     and all("hard" in x for x in rows), f"incomplete dev data: {relative}")
            return rows

        _require(retain("skills/skill_v0000.md").read_text(encoding="utf-8") == initial,
                 "initial skill differs")
        baseline = dev_results("selection_eval_baseline/results.jsonl", len(ids))
        initial_score, initial_soft = compute_score(baseline)
        cache = {skill_hash(initial): (initial_score, initial_soft)}
        current = best = initial
        origin = best_origin = "initial_skill"
        best_step = updates = 0
        sampled = cfg.get("sampling_mode", "all") != "all"
        migrated_manifest = None
        if sampled:
            manifest = _read(retain("training_sampling.json"))
            _require(manifest["mode"] == cfg["sampling_mode"], "sampling mode mismatch")
            if migration and manifest["mode"] == "fixed_random":
                # TrainItemSampler checks the full manifest, including both model IDs.
                # Only the new segment changes identities. Never alter the source or paired runs.
                fields = ("target_model", "optimizer_model")
                _require(all(manifest.get(k) == old[k] for k in fields), "sampling manifest model mismatch")
                if any(old[k] != cfg[k] for k in fields):
                    migrated_manifest = {**manifest, **{k: cfg[k] for k in fields}}
        receipts = sampled and cfg["optimizer_backend"] == cfg["target_backend"] == "openai_compatible"

        metrics = {"tokens", "tokens_selection_eval"} if receipts else set()
        for j, rec in enumerate(history, 1):
            epoch = (j - 1) // size + 1
            base = f"steps/step_{j:04d}"
            record = _read(retain(f"{base}/step_record.json"))
            # The final accounting pass can add late receipts to history.json.
            _require(rec["step"] == j and rec["epoch"] == epoch and all(
                record.get(key) == rec.get(key) for key in (record.keys() | rec.keys()) - metrics
            ), f"inconsistent step {j}")
            if sampled:
                for batch in rec["training_sampling"]:
                    _require(batch["skill_hash"] == skill_hash(current), f"sampling at step {j}")
                    if cfg["sampling_mode"] == "history":
                        retain(f"training_counts/step_{j:04d}_batch_{batch['microbatch']:02d}.json")
            if receipts:
                receipt = retain(f"{base}/token_usage.jsonl")
                _restore_receipts(rec, record, receipt)

            _require(rec["action"] in {"skip_no_patches", "accept", "accept_new_best", "reject", "force_accept"},
                     f"unknown action at step {j}")
            if rec["action"] != "skip_no_patches":
                updates += 1
                digest = _read(retain(f"{base}/trajectory_digest.json"))
                _require(digest["step"] == j and digest["action"] == rec["action"], f"digest at step {j}")
                candidate = retain(f"{base}/candidate_skill.md").read_text(encoding="utf-8")
                key = rec["candidate_hash"]
                _require(skill_hash(candidate) == key, f"candidate at step {j}")
                es = rec.get("selection_early_stop", {})
                if key not in cache:
                    dev_results(f"{base}/selection_eval/results.jsonl", es.get("n_evaluated", len(ids)))
                    if not es.get("stopped"):
                        cache[key] = rec["selection_hard"], rec["selection_soft"]
                if rec["action"] in {"accept_new_best", "accept", "force_accept"}:
                    current, origin = candidate, f"step_{j:04d}"
                    if rec["best_step"] == j:
                        best, best_step, best_origin = current, j, origin
            _require(rec["best_step"] == best_step and rec.get("current_origin", origin) == origin
                     and rec.get("best_origin", best_origin) == best_origin, f"skill origin at step {j}")

            # Epoch-end skill_vXXXX may include slow guidance, unlike the winning candidate.
            if j % size == 0:
                if cfg.get("use_slow_update"):
                    slow = _read(retain(f"slow_update/epoch_{epoch:02d}/slow_result.json"))
                    if slow["action"] == "inject_placeholder":
                        current = inject_empty_slow_update_field(current)
                        origin = f"slow_update_placeholder_epoch_{epoch:02d}"
                    elif slow["action"] == "force_accept":
                        current = replace_slow_update_field(current, slow["slow_update_content"])
                        origin = f"slow_update_epoch_{epoch:02d}"
                        cache[skill_hash(current)] = rec["current_score"], 0.0
                    else:
                        _require(slow["action"] == "no_content", f"slow update for epoch {epoch}")
                if cfg.get("use_meta_skill"):
                    meta = _read(retain(f"meta_skill/epoch_{epoch:02d}/meta_skill_result.json"))
                    _require(meta["action"] in {"skip_first_epoch", "no_content"} or
                             (meta["action"] == "write_meta_skill" and meta.get("meta_skill_content")),
                             f"meta skill for epoch {epoch}")
            snapshot = retain(f"skills/skill_v{j:04d}.md")
            _require(snapshot.read_text(encoding="utf-8") == current, f"skill snapshot at step {j}")

        info = {"source": str(src), "first_redone_step": self.step,
                "retained_steps": keep, "scheduler_steps": updates,
                "retained_step_tokens": step_tokens(history)}
        if migration is not None:
            info[f"{self.channel}_migration"] = migration
        last = history[-1] if history else {"current_score": initial_score, "best_score": initial_score}
        state = dict(last_completed_step=keep, current_origin=origin, best_origin=best_origin,
                     current_score=last["current_score"], best_score=last["best_score"], best_step=best_step)
        # Copy only checkpoint inputs. Raw traces, discarded attempts and pending
        # rollouts stay in the source directory, even when recovering a second time.
        dst.mkdir(parents=True, exist_ok=True)
        # Claim this output before copying, so concurrent restarts cannot mix state.
        with (dst / "resume.json").open("x", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        for relative in files:
            path = dst / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if relative == "training_sampling.json" and migrated_manifest is not None:
                with path.open("x", encoding="utf-8") as f:
                    json.dump(migrated_manifest, f, indent=2, allow_nan=False)
            else:
                shutil.copyfile(src / relative, path)
        (dst / "best_skill.md").write_text(best, encoding="utf-8")
        return history, state, cache, info
