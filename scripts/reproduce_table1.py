"""Replay Table 1 from the two CPU backups, without extracting files or calling an LLM."""

import argparse
import csv
import json
import random
import re
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = (
    "skillopt-csv-first-20261223-6c9e227.tar.zst",
    "skillopt-csv-second-20261227-79bf5c3.tar.zst",
)
# Freeze the paper cohort even if later runs are added to experiments.csv.
GROUPS = {
    ("SearchQA", "DeepSeek"): (42, 43, 44),
    ("SearchQA", "GLM"): (42, 43, 44),
    ("TriviaQA", "DeepSeek"): (42, 43, 44),
    ("TriviaQA", "GLM"): (42, 44),
}
RULES = ("Original", "Random", "Ever-Wrong", "Hard First", "Oracle Error")
N = 200
MEMBER = re.compile(
    r"(.+)/(history.json|summary.json|config.json|run.log|selection_eval_baseline/results.jsonl"
    r"|steps/step_(\d+)/selection_eval/results.jsonl)$"
)


def select_runs(ledger):
    expected = {(*group, seed) for group, seeds in GROUPS.items() for seed in seeds}
    roots = {}
    with ledger.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row["baseline"], row["strategy"], row["status"]) != ("SkillOpt", "original", "completed"):
                continue
            key = (row["benchmark"], row["model"], int(row["seed"]))
            if key not in expected:
                continue
            path = row["result_dir"].removeprefix("/mnt/sdd3/xuancheng/")
            if path in roots or key in roots.values():
                raise ValueError(f"Duplicate experiment: {key}")
            roots[path] = key
    if expected - set(roots.values()):
        raise ValueError(f"Missing experiments: {expected - set(roots.values())}")
    return roots


def decode(f, order):
    rows = {}
    for line in f:
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["id"])
        if key in rows or row["hard"] not in (0, 1):
            raise ValueError(f"Duplicate ID or nonbinary score: {key}")
        valid = (bool(row.get("agent_ok")) and bool(str(row.get("response") or "").strip())
                 and row.get("phase") not in ("error", "timeout")
                 and not str(row.get("fail_reason") or "").startswith(("error:", "unexpected:")))
        rows[key] = (int(row["hard"]), valid)
    if len(rows) != N or rows.keys() != set(order):
        raise ValueError("Expected the complete validation ID set")
    return tuple(zip(*(rows[key] for key in order)))


def load_archive(path, roots, orders, runs):
    print(f"Scanning {path.name}", file=sys.stderr, flush=True)
    with subprocess.Popen(["zstd", "-dcq", "--", str(path)], stdout=subprocess.PIPE) as proc:
        with proc.stdout as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=32768) as tar:
            for member in tar:
                tar.members.clear()  # Do not retain millions of TarInfo objects.
                if not member.isfile() or not member.name.endswith(("/results.jsonl", "/history.json",
                                                                    "/config.json", "/summary.json", "/run.log")):
                    continue
                match = MEMBER.fullmatch(member.name.removeprefix("./"))
                if not match or match[1] not in roots:
                    continue
                key = roots[match[1]]
                run = runs[key]
                part = match[2]
                if part.endswith("results.jsonl"):
                    part = int(match[3] or 0)  # Step zero is the initial skill.
                if part in run:
                    raise ValueError(f"Duplicate archive entry: {member.name}")
                with tar.extractfile(member) as f:
                    if isinstance(part, int):
                        run[part] = decode(f, orders[key[0]])
                    elif part == "run.log":
                        step = 0
                        run[part] = set()
                        for line in f:
                            start = re.search(rb"\[STEP (\d+)/", line)
                            if start:
                                step = int(start[1])
                            if b"[6/6 EVALUATE] cache hit" in line:
                                run[part].add(step)
                    else:
                        run[part] = json.load(f)
            while stream.read(1024 * 1024):  # Drain tar padding and verify zstd's exit status.
                pass
        if proc.wait():
            raise ValueError(f"zstd failed for {path}")


def candidates(key, run):
    cfg = run["config.json"]
    if cfg["seed"] != key[2] or cfg.get("selection_early_stop") or key[0].lower() + "_split" not in cfg["split_dir"]:
        raise ValueError(f"Unexpected run configuration: {key}")
    best = sum(run[0][0])
    if best != round(N * run["summary.json"]["baseline_selection_hard"]):
        raise ValueError(f"Initial validation score mismatch: {key}")
    data = []
    for step, rec in enumerate(run["history.json"], 1):
        if rec["step"] != step:
            raise ValueError(f"Nonconsecutive history: {key}, step {step}")
        if step not in run:
            if rec["action"] == "skip_no_patches" or (rec["action"] == "reject" and step in run["run.log"]):
                continue
            raise ValueError(f"Missing validation sheet: {key}, step {step}")
        scores, valid = run[step]
        total = sum(scores)
        if total != round(N * rec["selection_hard"]) or (total > best) != rec["action"].startswith("accept"):
            raise ValueError(f"Full validation mismatch: {key}, step {step}")
        data.append((best, scores, valid))
        best = max(best, total)
        if best != round(N * rec["current_score"]):
            raise ValueError(f"Incumbent score mismatch: {key}, step {step}")
    return data


def replay(initial, data, rule, seed, rep):
    rng = random.Random(20261224 + 10000 * seed + rep)
    scores, valid = initial
    hits, counts = list(scores), [1] * N
    seen = list(valid)
    wrong = [ok and not y for ok, y in zip(valid, scores)]
    spent = 0
    for best, scores, valid in data:
        order = list(range(N))
        if rule in ("Random", "Ever-Wrong"):
            rng.shuffle(order)
        if rule == "Ever-Wrong":
            order.sort(key=lambda j: seen[j] and not wrong[j])  # Stable within shuffled groups.
        elif rule == "Hard First":
            order.sort(key=lambda j: hits[j] / counts[j])
        elif rule == "Oracle Error":
            order.sort(key=scores.__getitem__)
        correct = 0
        for m, j in enumerate(order, 1):
            correct += scores[j]
            if m % 4 == 0 and correct + N - m <= best:
                break
        if (m == N and correct > best) != (sum(scores) > best):
            raise ValueError(f"Decision mismatch for {rule}, seed {seed}, repeat {rep}")
        spent += m
        for j in order[:m]:
            if rule == "Hard First":
                hits[j] += scores[j]
                counts[j] += 1
            elif rule == "Ever-Wrong" and valid[j]:
                seen[j] = True
                wrong[j] |= not scores[j]
    return spent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--experiments", type=Path, default=ROOT / "experiments.csv")
    args = parser.parse_args()
    roots = select_runs(args.experiments)
    runs = {key: {} for key in roots.values()}
    orders = {}
    for bench, _ in GROUPS:
        path = ROOT / "data" / f"{bench.lower()}_id_split" / "val/items.json"
        orders[bench] = [str(x["id"]) for x in json.loads(path.read_text(encoding="utf-8"))]
    paths = [args.backup_dir / name for name in ARCHIVES]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing archive: {path}")
    for path in paths:
        load_archive(path, roots, orders, runs)
    data = {k: candidates(k, run) for k, run in runs.items()}
    n = sum(map(len, data.values()))
    if n != 1014:
        raise ValueError(f"Expected 1,014 complete candidates, got {n}")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Ordering", *(f"{b} {m}" for b, m in GROUPS), "Avg."])
    for rule in RULES:
        reps = 20 if rule in ("Random", "Ever-Wrong") else 1
        means = {}
        for key, steps in data.items():
            values = [replay(runs[key][0], steps, rule, key[2], r) for r in range(reps)]
            means[key] = statistics.mean(values) / len(steps)
        cells = [statistics.mean(means[(*g, s)] for s in seeds) for g, seeds in GROUPS.items()]
        writer.writerow([rule, *(f"{x:.1f}" for x in [*cells, statistics.mean(cells)])])


if __name__ == "__main__":
    main()
