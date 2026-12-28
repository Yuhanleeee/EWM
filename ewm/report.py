"""Strict three-seed aggregation without loading the training dependencies."""

import csv
import json
import math
import statistics
from pathlib import Path

SEEDS = (17, 29, 43)
TASKS = {
    "all": ("QATD", "greedy / all", ("bleu", "rouge2", "rougeL")),
    "questions": ("QATD", "greedy / questions", ("bleu", "rouge2", "rougeL")),
    "mooccubex": (
        "MOOCCubeX",
        "extended",
        ("recall@10", "ndcg@10", "mrr@10", "recall@20", "ndcg@20", "mrr@20"),
    ),
    "talkmoves": (
        "TalkMoves",
        "prior turns",
        ("accuracy", "macro_f1", "weighted_f1", "short", "long"),
    ),
}


def read_records(source):
    if source.is_file():
        with source.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)
        return
    for task, (_, _, keys) in TASKS.items():
        for seed in SEEDS:
            path = source / f"{task}_{seed}.json"
            row = json.loads(path.read_text())
            if row["task"] != task or row["seed"] != seed or set(row["metrics"]) != set(keys):
                raise ValueError(f"Unexpected run identity or metrics in {path}")
            for metric, score in row["metrics"].items():
                yield dict(task=task, seed=seed, metric=metric, value=score)


def aggregate(records):
    found = {}
    for row in records:
        tag, seed, key = row["task"], int(row["seed"]), row["metric"]
        idx = (tag, key, seed)
        val = float(row["value"])
        if tag not in TASKS or key not in TASKS[tag][2] or seed not in SEEDS:
            raise ValueError(f"Unexpected task, metric or seed {idx}")
        if (
            idx in found
            or not math.isfinite(val)
            or not 0 <= val <= (100 if key == "bleu" else 1)
        ):
            raise ValueError(f"Duplicate or invalid value for {idx}")
        found[idx] = val
    seeds = []
    summary = []
    for task, (dataset, variant, keys) in TASKS.items():
        for metric in keys:
            values = []
            for seed in SEEDS:
                idx = task, metric, seed
                if idx not in found:
                    raise ValueError(f"Missing result for {idx}")
                values.append(found[idx])
                seeds.append(dict(task=task, seed=seed, metric=metric, value=found[idx]))
            summary.append(
                dict(
                    dataset=dataset,
                    variant=variant,
                    task=task,
                    metric=metric,
                    mean=statistics.mean(values),
                    sd=statistics.stdev(values),
                )
            )
    return seeds, summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def formatted(row):
    digits = 3 if row["metric"] == "bleu" else 4
    return tuple(f"{float(row[key]):.{digits}f}" for key in ("mean", "sd"))


def latex(summary):
    output = [
        "% Columns and settings are specified in summary.csv in the same order.",
        r"\providecommand{\ewmscore}[2]{#1\,$\pm$\,#2}",
    ]
    for dataset in dict.fromkeys(row["dataset"] for row in summary):
        scores = []
        for row in summary:
            if row["dataset"] == dataset:
                mean, sd = formatted(row)
                scores.append(r"\ewmscore{" + mean + "}{" + sd + "}")
        output.extend(["% " + dataset, r"\textbf{EWM} & " + " & ".join(scores) + r"\\"])
    return "\n".join(output) + "\n"


def report(source: Path, output: Path, check: Path | None = None):
    seeds, summary = aggregate(read_records(source))
    if check:
        with check.open(newline="", encoding="utf-8") as stream:
            expected = list(csv.DictReader(stream))
        if check.resolve() == (output / "summary.csv").resolve():
            raise ValueError("Keep the reference CSV outside the output folder")
    output.mkdir(exist_ok=True, parents=True)
    write_csv(output / "seeds.csv", seeds)
    write_csv(output / "summary.csv", summary)
    (output / "rows.tex").write_text(latex(summary))
    for row in summary:
        print(row["task"], row["metric"], " ± ".join(formatted(row)))
    if check:

        def key(r):
            return (r["dataset"], r["variant"], r["task"], r["metric"])

        ref = {key(row): formatted(row) for row in expected}
        errors = [key(r) for r in summary if ref.get(key(r)) != formatted(r)]
        if errors or len(ref) != len(summary) or len(expected) != len(summary):
            raise SystemExit(
                f"Reference mismatch. Check summary.csv and these entries {errors}"
            )
        print("All 17 means and sample SDs match at table precision.")
