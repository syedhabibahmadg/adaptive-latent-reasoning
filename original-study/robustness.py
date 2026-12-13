"""Validation-matched randomized mixtures and an online scaling measurement."""
import bisect
import csv
import itertools
import json
import random
import statistics as st
import time
from pathlib import Path

from analyze import interval, read_trace, exact_signflip
from experiment import SEEDS, MOD, make_item, rollout, evaluate

ROOT = Path(__file__).resolve().parent


def budget():
    summary = []
    with (ROOT/"Budget_Matched_Results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "split", "method", "target", "validation_calls",
                         "test_expected_calls", "test_expected_accuracy",
                         "fixed_test_accuracy", "test_accuracy_delta", "upper_policy_probability"])
        for seed in SEEDS:
            checkpoint = json.loads((ROOT/"checkpoints"/f"seed-{seed}.json").read_text())
            policies = {(m,b,name): p for m,b,name,p in checkpoint["policies"]}
            traces = read_trace(seed)
            for method in ("gain", "confidence", "stability"):
                val = [(1., "fixed", 1), (8., "fixed", 8)]
                val.extend((calls, method, policies[m, b, label])
                           for m,b,_,_,calls,label in checkpoint["validation_choices"] if m == method)
                val.sort(key=lambda r: r[0])
                for target in (2, 4, 6):
                    high = bisect.bisect_left([c for c, _, _ in val], target)
                    a, ma, pa = val[high-1]
                    b, mb, pb = val[high]
                    weight = (target-a)/(b-a)
                    for split in ("id", "cross", "ood"):
                        items = [r for r in traces if r["split"] == split]
                        lo, _ = evaluate(items, ma, pa)
                        hi, _ = evaluate(items, mb, pb)
                        fix, _ = evaluate(items, "fixed", target)
                        acc = st.mean((1-weight)*l[0]+weight*h[0] for l,h in zip(lo,hi))
                        cost = st.mean((1-weight)*l[1]+weight*h[1] for l,h in zip(lo,hi))
                        ref = st.mean(r[0] for r in fix)
                        writer.writerow([seed, split, method, target, (1-weight)*a+weight*b,
                                         cost, acc, ref, acc-ref, weight])
                        summary.append((seed, split, method, target, acc-ref, cost))
    for split in ("id","cross","ood"):
        data = [r for r in summary if r[1:4] == (split,"gain",4)]
        contrasts = [r[4] for r in data]
        print(split, "gain mix, target 4", interval(contrasts), st.mean(r[5] for r in data),
              exact_signflip(contrasts))


def scaling():
    rng = random.Random(300177)
    with (ROOT/"Scaling_Results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["depth", "candidates", "trial", "flow_calls",
                         "elapsed_us", "candidate_coordinate_reads_per_call",
                         "estimated_core_arithmetic_per_full_call", "exp_evaluations_per_call"])
        for depth in range(1, 9):
            for trial in range(80):
                evidence = [rng.gauss(0,1) for _ in range(depth)]
                choices = [rng.sample(range(1,MOD),2) for _ in range(depth)]
                candidates = []
                for bits in itertools.product(range(2), repeat=depth):
                    point, path, score = 0, [], 0.
                    for i, bit in enumerate(bits):
                        point = (point+choices[i][bit]) % MOD
                        path.append(point)
                        score += evidence[i]*(2*bit-1)
                    candidates.append((bits, path, score))
                start = time.perf_counter_ns()
                rollout(evidence, candidates, rng)
                elapsed = (time.perf_counter_ns()-start)/1000
                candidate_count = len(candidates)
                core = candidate_count*(2*depth+7) + 4*MOD*depth
                writer.writerow([depth, candidate_count, trial, 8, elapsed, depth*candidate_count,
                                 core, candidate_count])


if __name__ == "__main__":
    budget()
    scaling()
