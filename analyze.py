import csv
import gzip
import json
import math
import random
import statistics as st
from pathlib import Path

from experiment import evaluate, SEEDS

ROOT = Path(__file__).resolve().parent
T_CRIT = 2.7764451051977987


def interval(values):
    mean = st.mean(values)
    half = T_CRIT * st.stdev(values) / math.sqrt(len(values))
    return mean, mean-half, mean+half


def exact_signflip(values):
    """Two-sided paired randomization test on five independent seed effects."""
    observed = abs(sum(values))
    signs = range(1 << len(values))
    return sum(abs(sum(x if i & (1 << j) else -x
                       for j, x in enumerate(values))) >= observed - 1e-12
               for i in signs) / len(signs)


def read_trace(seed):
    path = ROOT/"logs"/f"seed-{seed}.jsonl"
    opener = path.open
    if not path.exists():
        path = path.with_suffix(".jsonl.gz")
        opener = lambda: gzip.open(path, "rt", encoding="utf-8")
    with opener() as stream:
        return [json.loads(line) for line in stream]


def main():
    with (ROOT/"Experimental_Results.csv").open(newline="") as stream:
        results = list(csv.DictReader(stream))
    raw = {}
    split_names = ("id", "cross", "ood")
    base = lambda r: not r["setting"].startswith("ridge=")
    methods = ("direct", "token-trace", "fixed", "gain", "confidence",
               "stability", "gain-no-motion", "random")
    selectors = [(m, b) for m in methods for b in (
        (0,) if m in methods[:2] else (1, 2, 3, 4, 5, 6, 7, 8) if m == "fixed" else (2, 4, 6))]
    summary, comparisons, failure = [], [], []
    for seed in SEEDS:
        traces = read_trace(seed)
        checkpoint = json.loads((ROOT/"checkpoints"/f"seed-{seed}.json").read_text())
        for split in split_names:
            rows = [r for r in traces if r["split"] == split]
            for method, target, setting, parameter in checkpoint["policies"]:
                predictions, _ = evaluate(rows, method, parameter)
                reference = next(s for s in results if (
                    int(s["seed"]), s["split"], s["method"], int(s["target_steps"]), s["setting"]
                ) == (seed, split, method, target, setting))
                assert math.isclose(st.mean(p[0] for p in predictions), float(reference["accuracy"]))
                assert math.isclose(st.mean(p[1] for p in predictions), float(reference["mean_steps"]))
                if method in ("gain", "fixed", "confidence", "stability") and target == 4 and base(reference):
                    counters = [0, 0, 0, 0]
                    for row, prediction in zip(rows, predictions):
                        first = int(row["direct"] == row["answer"])
                        counters[2*first + prediction[0]] += 1
                    failure.append([seed, split, method, *counters])
            raw[seed, split] = rows
    for split in split_names:
        for method, target in selectors:
            sub = [r for r in results if r["split"] == split and r["method"] == method
                   and int(r["target_steps"]) == target and base(r)]
            values = [float(r["accuracy"]) for r in sub]
            summary.append([split, method, target, *interval(values),
                            st.mean(float(r["mean_steps"]) for r in sub)])
        for control in ("fixed", "direct", "confidence", "stability", "gain-no-motion", "random"):
            treatment = [r for r in results if r["split"] == split and r["method"] == "gain"
                         and int(r["target_steps"]) == 4 and base(r)]
            baseline = {r["seed"]: r for r in results if r["split"] == split
                        and r["method"] == control and base(r)
                        and int(r["target_steps"]) == (0 if control == "direct" else 4)}
            contrasts = [float(r["accuracy"]) - float(baseline[r["seed"]]["accuracy"]) for r in treatment]
            compute = [float(r["mean_steps"]) - float(baseline[r["seed"]]["mean_steps"])
                       for r in treatment]
            comparisons.append([split, control, *interval(contrasts), st.mean(compute),
                                exact_signflip(contrasts)])
    tables = [
        ("Summary.csv", ["split", "method", "target", "mean_accuracy", "t95_lo", "t95_hi", "mean_steps"], summary),
        ("Paired_Comparisons.csv", ["split", "comparator", "mean_delta", "t95_lo", "t95_hi",
                                  "mean_step_delta", "signflip_p"], comparisons),
        ("Failure_Transitions.csv", ["seed", "split", "method", "wrong_wrong", "wrong_right",
                                    "right_wrong", "right_right"], failure),
    ]
    for filename, headers, table in tables:
        with (ROOT/filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(table)
    print("All saved policies reproduce aggregate accuracy and compute exactly.")
    for row in summary:
        if row[2] in (0, 4):
            split, method, _, acc, lo, hi, cost = row
            print(f"{split:5s} {method:16s} {100*acc:5.2f}% [{100*lo:5.2f},{100*hi:5.2f}] {cost:4.2f}")
    for row in comparisons:
        if row[:2] in [["id", "fixed"], ["id", "direct"], ["cross", "fixed"], ["ood", "fixed"]]:
            print(row)


if __name__ == "__main__":
    main()
