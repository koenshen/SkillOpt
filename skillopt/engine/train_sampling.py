"""Pre-rollout sampling for QA and BIRD training batches."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from skillopt.datasets.base import BatchSpec


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _publish(path: Path, value: dict) -> None:
    """Publish immutable JSON atomically, including when a paired run is polling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
                temporary = Path(f.name)
                json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            # Windows requires a closed file. rename there never replaces an existing record.
            try:
                if os.name == "nt":
                    os.rename(temporary, path)
                else:
                    os.link(temporary, path)
                return
            except FileExistsError:
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if _read(path) != value:
        raise ValueError(f"Conflicting training sampling record: {path}")


def _digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare_candidate_dev_cache(step_dir: str, candidate_hash: str | None) -> None:
    """Keep only this candidate's partial dev answers at the canonical path."""
    cache = Path(step_dir) / "selection_eval"
    marker = cache / "candidate.json"
    binding = {"candidate_hash": candidate_hash}
    if candidate_hash is not None and marker.is_file() and _read(marker) == binding:
        return
    if cache.is_dir() and any(cache.iterdir()):
        # This step can regenerate a different candidate on retry. A cache from
        # an earlier release may have no marker, so its identity is unknown.
        attempts = cache.parent / "interrupted_dev"
        attempts.mkdir(exist_ok=True)
        destination = Path(tempfile.mkdtemp(prefix="attempt_", dir=attempts))
        cache.rename(destination / "selection_eval")
    if candidate_hash is not None:
        _publish(marker, binding)


class TrainItemSampler:
    def __init__(self, cfg: dict, out_root: str):
        self.root = Path(out_root).resolve()
        self.mode = cfg["sampling_mode"]
        fixed = self.mode == "fixed_random"
        self.ratio_key = "fixed_keep_ratio" if fixed else "easy_keep_ratio"
        self.q = float(cfg.get(self.ratio_key, 0.5 if fixed else 0.25))
        self._ratio_record = {"fixed_keep_ratio" if fixed else "q": self.q}
        self.wait_seconds = float(cfg.get("sampling_wait_seconds", 1800))
        env = cfg.get("env")
        if not (
            (env == "searchqa" and self.mode in ("history", "random", "fixed_random"))
            or (env == "bird" and fixed)
        ):
            raise ValueError(f"Unsupported training sampling mode {self.mode!r} for environment {env!r}")
        # BIRD reports SQL execution accuracy (EX) in hard, without an EM field.
        self._score_key = "hard" if env == "bird" else "em"
        if not 0 <= self.q <= 1 or not math.isfinite(self.wait_seconds) or self.wait_seconds < 0:
            raise ValueError(f"{self.ratio_key} must be in [0,1] and sampling_wait_seconds finite and nonnegative")
        reference = cfg.get("sampling_reference")
        self.reference = Path(reference).expanduser().resolve() if reference else None
        if (self.mode == "random") != bool(self.reference) or self.reference == self.root:
            raise ValueError("Set sampling_reference to a distinct history run directory only for random mode")
        self.pair_config = {
            key: cfg.get(key) for key in (
                "env", "seed", "batch_size", "accumulation", "train_size", "num_epochs",
                "target_model", "optimizer_model",
            )
        }
        self.pair_config.update(self._ratio_record, version=1)
        config_path = self.root / "training_sampling.json"
        existing_outputs = ("config.json", "history.json", "runtime_state.json", "steps")
        if not config_path.exists() and any((self.root / p).exists() for p in existing_outputs):
            raise ValueError(f"Existing training output has no sampling manifest: {self.root}")
        _publish(config_path, {
            **self.pair_config, "mode": self.mode,
            "reference": str(self.reference) if self.reference else None,
        })
        self.seen: set[str] = set()
        self.ever_wrong: set[str] = set()

    def restore(self, history: list[dict], last_completed_step: int) -> None:
        """Rebuild only from committed training observations, never from pending rollouts."""
        self.seen.clear()
        self.ever_wrong.clear()
        committed = [s for s in history if int(s["step"]) <= last_completed_step]
        if [int(s["step"]) for s in committed] != list(range(1, last_completed_step + 1)):
            raise ValueError("Training sampling history is incomplete or contains duplicate completed steps")
        for step in committed:
            observations = step.get("training_sampling")
            expected = int(self.pair_config.get("accumulation") or 1)
            if not observations or [b["microbatch"] for b in observations] != list(range(expected)):
                raise ValueError(f"Missing training sampling outcomes at step {step['step']}")
            for batch in observations:
                self.seen.update(batch["correct_ids"])
                self.seen.update(batch["wrong_ids"])
                self.ever_wrong.update(batch["wrong_ids"])

    def _paired_count(self, relative: Path, metadata: dict) -> int:
        path = self.reference / relative
        deadline = time.monotonic() + self.wait_seconds
        while not path.is_file():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for the matched history run count: {path}")
            manifest = self.reference / "training_sampling.json"
            if manifest.is_file():
                producer = _read(manifest)
                if producer.get("mode") != "history" or any(producer.get(k) != v for k, v in self.pair_config.items()):
                    raise ValueError(f"Incompatible history run for random control: {manifest}")
            time.sleep(min(1.0, remaining))
        count = _read(path)
        if any(count.get(k) != v for k, v in metadata.items()):
            raise ValueError(f"History run and random control have different settings or scheduled items: {path}")
        n = count.get("selected_count")
        if type(n) is not int or not 0 <= n <= metadata["scheduled_count"]:
            raise ValueError(f"Invalid history run sample count: {path}")
        return n

    def select(self, batch: BatchSpec, *, epoch: int, step: int, microbatch: int,
               batch_dir: str, skill_hash: str) -> tuple[BatchSpec, dict]:
        items = batch.payload
        if batch.phase != "train" or not isinstance(items, list):
            raise ValueError("Expected a training batch with a list of items")
        ids = [str(item["id"]) for item in items]
        if len(ids) != len(set(ids)) or len(ids) != batch.batch_size:
            raise ValueError("Scheduled training items must have distinct IDs and match batch_size")
        metadata = {
            "epoch": epoch, "step": step, "microbatch": microbatch, "batch_seed": batch.seed,
            "scheduled_count": len(ids), "batch_sha256": _digest(items), **self._ratio_record,
            "pair_config_sha256": _digest(self.pair_config),
        }
        relative = Path("training_counts") / f"step_{step:04d}_batch_{microbatch:02d}.json"
        path = Path(batch_dir) / "train_sampling_plan.json"
        header = {**metadata, "mode": self.mode, "scheduled_ids": ids, "skill_hash": skill_hash}
        if self.mode != "fixed_random":
            header["sampling_seed"] = f"searchqa-v1:{self.mode}:{batch.seed}:{epoch}:{step}:{microbatch}"

        if self.mode == "fixed_random":
            # The epoch planner already shuffled these IDs. Keep their original batch positions.
            count = math.ceil(Decimal(str(self.q)) * len(ids))
            reasons = {
                item_id: "fixed_random" if index < count else "skipped_fixed_random"
                for index, item_id in enumerate(ids)
            }
            plan = {**header, "selected_ids": ids[:count], "reasons": reasons}
            _publish(path, plan)
        elif path.is_file():
            plan = _read(path)
            if any(plan.get(k) != v for k, v in header.items()):
                raise ValueError(f"Scheduled training batch differs from the saved sampling plan: {path}")
        else:
            rng = random.Random(header["sampling_seed"])
            if self.mode == "random":
                matched_count = self._paired_count(relative, metadata)
            if epoch == 1:
                if self.mode == "random" and matched_count != len(ids):
                    raise ValueError("Expected a full epoch-one history sample")
                chosen = set(ids)
                reasons = dict.fromkeys(ids, "warmup")
            elif self.mode == "random":
                chosen = set(rng.sample(ids, matched_count))
                reasons = {i: ("matched_random" if i in chosen else "skipped_random") for i in ids}
            else:
                correct_only = [i for i in ids if i in self.seen and i not in self.ever_wrong]
                sampled = set(rng.sample(correct_only, math.ceil(self.q * len(correct_only))))
                reasons = {}
                for i in ids:
                    if i in self.ever_wrong:
                        reasons[i] = "ever_wrong"
                    elif i not in self.seen:
                        reasons[i] = "unknown"
                    else:
                        reasons[i] = "sampled_correct" if i in sampled else "skipped_correct"
                chosen = {i for i in ids if reasons[i] != "skipped_correct"}
            plan = {**header, "selected_ids": [i for i in ids if i in chosen], "reasons": reasons}
            _publish(path, plan)
        selected = set(plan["selected_ids"])
        if [i for i in ids if i in selected] != plan["selected_ids"]:
            raise ValueError(f"Invalid saved selection: {path}")
        if self.mode == "history":
            _publish(self.root / relative, {**metadata, "selected_count": len(selected)})
        # Existing rollout caches are keyed by ID, not by the sampling plan.
        cache = Path(batch_dir) / "rollout" / "results.jsonl"
        if cache.is_file():
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.strip() and str(json.loads(line)["id"]) not in selected:
                    raise ValueError(f"Found a cached answer outside this training sample: {cache}")
        if len(selected) == len(ids):
            return batch, plan
        kept = [item for item in items if str(item["id"]) in selected]
        return replace(batch, payload=kept, batch_size=len(kept)), plan

    def observe(self, plan: dict, rollout_results: list[dict]) -> dict:
        by_id = {str(row["id"]): row for row in rollout_results}
        if len(by_id) != len(rollout_results) or set(by_id) != set(plan["selected_ids"]):
            raise ValueError("Training rollout returned duplicate, missing or unscheduled item IDs")
        correct, wrong, invalid = [], [], []
        for item_id in plan["selected_ids"]:
            row = by_id[item_id]
            score = row.get(self._score_key)
            if (not row.get("agent_ok") or not str(row.get("response") or "").strip()
                    or row.get("phase") in ("error", "timeout")
                    or str(row.get("fail_reason") or "").startswith(("error:", "unexpected:"))
                    or score not in (0, 1)):
                invalid.append(item_id)
            elif score == 1:
                correct.append(item_id)
            else:
                wrong.append(item_id)
        new_wrong = [i for i in wrong if i not in self.ever_wrong]
        self.ever_wrong.update(wrong)
        self.seen.update(wrong)
        self.seen.update(correct)
        return {
            "microbatch": plan["microbatch"], "skill_hash": plan["skill_hash"],
            "scheduled_count": plan["scheduled_count"], "selected_count": len(by_id),
            "correct_ids": correct, "wrong_ids": wrong, "invalid_ids": invalid,
            "new_wrong_ids": new_wrong, "union_size": len(self.ever_wrong),
        }
