"""Measure online early-exit CPU latency and four-draw success on fresh examples."""
import csv
import itertools
import random
import statistics
import time
from pathlib import Path

from experiment import (SEEDS, HORIZON, make_item, stream_rollout, decision, posterior,
                        marginal, basis, dot)
import json

ROOT = Path(__file__).resolve().parent


def live(evidence, candidates, seed, method, parameter):
    if method == "direct":
        return decision(marginal(candidates, posterior([p for _, _, p in candidates]))), 0
    for k, snapshot in enumerate(stream_rollout(evidence, candidates, random.Random(seed)), 1):
        if method == "fixed":
            stop = k == parameter
        elif method == "gain":
            stop = k == HORIZON or dot(parameter[k-1], basis(snapshot, False)) <= 0
        elif method == "confidence":
            stop = snapshot["features"][0] >= parameter
        elif method == "stability":
            stop = k > 1 and snapshot["features"][3] <= parameter
        else:
            raise ValueError(method)
        if stop or k == HORIZON:
            return snapshot["answer"], k
    raise RuntimeError("No prediction")


def main():
    with (ROOT/"Online_Results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "split", "method", "n", "pass1", "pass4", "distinct_answer_fraction",
                         "mean_flow_calls", "median_us", "p95_us"])
        with (ROOT/"logs"/"online_predictions.csv").open("w", newline="") as rawfile:
            raw = csv.writer(rawfile)
            raw.writerow(["seed", "split", "method", "item", "answer", "draw", "prediction", "calls", "latency_ns"])
            for seed, split in itertools.product(SEEDS, ["id", "cross", "ood"]):
                fitting = json.loads((ROOT/"checkpoints"/f"seed-{seed}.json").read_text())
                policies = [(m, p) for m, budget, name, p in fitting["policies"]
                            if m == "direct" or (budget == 4 and m in ("fixed", "gain", "confidence", "stability")
                                                 and not name.startswith("ridge="))]
                rng = random.Random(90_000_000 + 10*seed + ["id", "cross", "ood"].index(split))
                items = [make_item(rng, split) for _ in range(200)]
                counts = {m: [] for m, _ in policies}
                for index, (evidence, candidates, _, answer) in enumerate(items):
                    # Rotate randomized policy order to reduce timing-order bias.
                    rng.shuffle(policies)
                    seeds = [rng.getrandbits(64) for _ in range(4)]
                    for m, p in policies:
                        trials = []
                        for draw, latent_seed in enumerate(seeds):
                            start = time.perf_counter_ns()
                            prediction, calls = live(evidence, candidates, latent_seed, m, p)
                            elapsed = time.perf_counter_ns() - start
                            raw.writerow([seed, split, m, index, answer, draw, prediction, calls, elapsed])
                            trials.append((prediction, calls, elapsed))
                        counts[m].append((answer, trials))
                for m, records in counts.items():
                    times = sorted(e/1000 for _, trials in records for _, _, e in trials)
                    writer.writerow([seed, split, m, len(records),
                                     statistics.mean(trials[0][0] == a for a, trials in records),
                                     statistics.mean(any(p == a for p, _, _ in trials) for a, trials in records),
                                     statistics.mean(len({p for p, _, _ in trials})/4 for _, trials in records),
                                     statistics.mean(k for _, trials in records for _, k, _ in trials),
                                     statistics.median(times), times[int(.95*len(times))-1]])


if __name__ == "__main__":
    main()
