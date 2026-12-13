"""Controlled conditional Gaussian flow and budget-matched stopping experiments."""
import argparse
import csv
import itertools
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

SEEDS = (11, 29, 47, 83, 101)
HORIZON = 8
MOD = 7
NOISE = {"calibration": 1.0, "validation": 1.0, "id": 1.0,
         "cross": 1.0, "ood": 1.9}
SPLIT_IDS = {name: i for i, name in enumerate(NOISE)}
COUNTS = {"calibration": 600, "validation": 400, "id": 600, "cross": 600, "ood": 600}
METHODS = ("gain", "confidence", "stability", "gain-no-motion", "random")
COSTS = (2, 4, 6)


def make_item(rng, split):
    """Generate a hidden ordered trace and noisy evidence for each edge."""
    depth = 4 if split == "cross" else 3
    start = rng.randrange(MOD) if split == "cross" else 0
    edges = [rng.sample(range(1, MOD), 2) for _ in range(depth)]
    truth = tuple(rng.randrange(2) for _ in edges)
    actual_sigma = NOISE[split]
    evidence = [rng.gauss(2 * b - 1, actual_sigma) for b in truth]
    candidates = []
    for choices in itertools.product(range(2), repeat=depth):
        point = start
        path = []
        for options, choice in zip(edges, choices):
            point = (point + options[choice]) % MOD
            path.append(point)
        # The model assumes unit noise, even on the shifted test.
        log_prior = sum(e * (2*b - 1) for e, b in zip(evidence, choices))
        candidates.append((choices, tuple(path), log_prior))
    answer = next(path[-1] for choices, path, _ in candidates if choices == truth)
    return evidence, candidates, truth, answer


def posterior(scores):
    peak = max(scores)
    weights = [math.exp(s - peak) for s in scores]
    total = sum(weights)
    return [w / total for w in weights]


def decision(prob):
    return max(range(len(prob)), key=prob.__getitem__)


def marginal(candidates, weights):
    answer = [0.0] * MOD
    for (_, path, _), weight in zip(candidates, weights):
        answer[path[-1]] += weight
    return answer


def stream_rollout(evidence, candidates, rng, horizon=HORIZON):
    """Euler-integrate the exact velocity for a conditional one-hot mixture."""
    depth = len(evidence)
    latent = [rng.gauss(0, 1) for _ in range(depth * MOD)]
    last_answer_prob = None
    for index in range(horizon):
        t = index / horizon
        variance = (1 - t) ** 2
        # All clean prototypes have the same squared norm, so common terms cancel.
        scores = [
            prior + t / variance * sum(latent[slot*MOD + p] for slot, p in enumerate(path))
            for _, path, prior in candidates
        ]
        weights = posterior(scores)
        mean = [0.0] * len(latent)
        for (_, path, _), weight in zip(candidates, weights):
            for slot, p in enumerate(path):
                mean[slot*MOD + p] += weight
        answer_prob = marginal(candidates, weights)
        order = sorted(answer_prob, reverse=True)
        entropy = -sum(p * math.log(p) for p in answer_prob if p > 0)
        motion = (sum(abs(p-q) for p, q in zip(answer_prob, last_answer_prob))
                  if last_answer_prob is not None else 1.0)
        velocity = [(target - state) / (1-t) for target, state in zip(mean, latent)]
        speed = math.sqrt(sum(v*v for v in velocity) / len(velocity))
        yield {
            "answer": decision(answer_prob),
            "features": [order[0], order[0]-order[1], entropy, motion, speed,
                         min(map(abs, evidence)), statistics.mean(map(abs, evidence))],
            "latent": latent,
        }
        latent = [state + v/horizon for state, v in zip(latent, velocity)]
        last_answer_prob = answer_prob


def rollout(evidence, candidates, rng, horizon=HORIZON):
    return list(stream_rollout(evidence, candidates, rng, horizon))


def dataset(seed, split, count):
    rng = random.Random(100_000 * seed + SPLIT_IDS[split])
    rows = []
    for index in range(count):
        evidence, candidates, truth, answer = make_item(rng, split)
        trace_choices = tuple(int(e > 0) for e in evidence)
        token_trace = next(path for choices, path, _ in candidates if choices == trace_choices)
        direct = decision(marginal(candidates, posterior([p for _, _, p in candidates])))
        trajectory = rollout(evidence, candidates, rng)
        rows.append({"index": index, "answer": answer, "truth_edges": truth,
                     "evidence": evidence, "trace": token_trace, "direct": direct,
                     "trajectory": trajectory, "random": rng.random()})
    return rows


def basis(snapshot, no_motion):
    features = snapshot["features"]
    if no_motion:
        features = features[:3] + features[5:]
    return [1.0] + features


def linear_solve(matrix, target):
    augmented = [list(row) + [value] for row, value in zip(matrix, target)]
    for i in range(len(augmented)):
        pivot = max(range(i, len(augmented)), key=lambda j: abs(augmented[j][i]))
        augmented[i], augmented[pivot] = augmented[pivot], augmented[i]
        scale = augmented[i][i]
        augmented[i] = [value / scale for value in augmented[i]]
        for j, row in enumerate(augmented):
            if j != i:
                augmented[j] = [a - row[i]*b for a, b in zip(row, augmented[i])]
    return [row[-1] for row in augmented]


def fit(rows, price, penalty, no_motion=False):
    """Backward fitted stopping. Later policies score each realized continuation."""
    utility = [float(r["trajectory"][-1]["answer"] == r["answer"]) for r in rows]
    weights = []
    for index in reversed(range(HORIZON - 1)):
        design = [basis(r["trajectory"][index], no_motion) for r in rows]
        stop = [float(r["trajectory"][index]["answer"] == r["answer"]) for r in rows]
        targets = [future - now - price for future, now in zip(utility, stop)]
        size = len(design[0])
        matrix = [[sum(x[i]*x[j] for x in design) + (penalty if i == j else 0)
                   for j in range(size)] for i in range(size)]
        rhs = [sum(x[i]*y for x, y in zip(design, targets)) for i in range(size)]
        coeff = linear_solve(matrix, rhs)
        weights.append(coeff)
        utility = [future-price if dot(coeff, x) > 0 else now
                   for x, future, now in zip(design, utility, stop)]
    return list(reversed(weights))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def choose(row, method, parameter):
    if method == "fixed":
        return parameter
    for index, snapshot in enumerate(row["trajectory"][:-1]):
        if method.startswith("gain"):
            stop = dot(parameter[index], basis(snapshot, method.endswith("motion"))) <= 0
        elif method == "confidence":
            stop = snapshot["features"][0] >= parameter
        elif method == "stability":
            stop = index > 0 and snapshot["features"][3] <= parameter
        elif method == "random":
            return math.floor(parameter) + int(row["random"] < parameter % 1)
        else:
            raise ValueError(method)
        if stop:
            return index + 1
    return HORIZON


def evaluate(rows, method, parameter):
    start = time.perf_counter()
    result = []
    for row in rows:
        if method in ("direct", "token-trace"):
            steps = 0
            answer = row["direct"] if method == "direct" else row["trace"][-1]
        else:
            steps = choose(row, method, parameter)
            answer = row["trajectory"][steps-1]["answer"]
        result.append((int(answer == row["answer"]), steps, answer))
    return result, (time.perf_counter() - start) * 1e6 / len(rows)


def select(rows, method, options, budget):
    scores = []
    for label, parameter in options:
        result, _ = evaluate(rows, method, parameter)
        acc = statistics.mean(r[0] for r in result)
        steps = statistics.mean(r[1] for r in result)
        # Prefer a close validation compute match, then accuracy.
        scores.append((abs(steps-budget), -acc, steps, label, parameter))
    return min(scores, key=lambda s: s[:3])


def run(out, scale):
    out.mkdir(parents=True, exist_ok=True)
    for directory in ("checkpoints", "logs"):
        (out / directory).mkdir(exist_ok=True)
    columns = ["seed", "split", "method", "target_steps", "setting", "n",
               "accuracy", "mean_steps", "replay_us_per_item"]
    with (out/"Experimental_Results.csv").open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=columns)
        writer.writeheader()
        for seed in SEEDS:
            print(f"seed {seed}: generating splits", flush=True)
            datasets = {split: dataset(seed, split, max(30, int(n*scale)))
                        for split, n in COUNTS.items()}
            calibration, validation = (datasets[x] for x in ("calibration", "validation"))
            prices = [-0.10 + i*.0125 for i in range(33)]
            options = {
                method: [(f"lambda={p:.4f}", fit(calibration, p, 2., method.endswith("motion")))
                         for p in prices] for method in ("gain", "gain-no-motion")
            }
            options.update({
                "confidence": [(str(i/100), i/100) for i in range(2, 102, 2)],
                "stability": [(str(i/50), i/50) for i in range(-1, 101)],
                "random": [(str(i/20), i/20) for i in range(20, 161, 2)],
            })
            policies = [("fixed", k, str(k), k) for k in range(1, HORIZON+1)]
            policies += [(name, 0, "", None) for name in ("direct", "token-trace")]
            tuning = []
            for method in METHODS:
                for budget in COSTS:
                    deviation, neg_acc, val_steps, label, p = select(validation, method, options[method], budget)
                    policies.append((method, budget, label, p))
                    tuning.append([method, budget, deviation, -neg_acc, val_steps, label])
            # Ridge sensitivity and price curves are prespecified auxiliary conditions.
            for penalty in (.2, 20.):
                candidates = [(f"ridge={penalty},lambda={p:.4f}", fit(calibration, p, penalty))
                              for p in prices]
                _, _, _, label, p = select(validation, "gain", candidates, 4)
                policies.append(("gain", 4, label, p))
            (out/"checkpoints"/f"seed-{seed}.json").write_text(json.dumps(
                {"policies": policies, "validation_choices": tuning}, indent=2))
            with (out/"logs"/f"seed-{seed}.jsonl").open("w") as raw:
                for split in ("id", "cross", "ood"):
                    rows = datasets[split]
                    for row in rows:
                        raw.write(json.dumps({"split": split, **row}, separators=(",", ":"))+"\n")
                    for method, budget, label, parameter in policies:
                        result, latency = evaluate(rows, method, parameter)
                        writer.writerow(dict(zip(columns, (seed, split, method, budget, label,
                            len(rows), statistics.mean(x[0] for x in result),
                            statistics.mean(x[1] for x in result), latency))))
                csvfile.flush()
            print(f"seed {seed}: saved", flush=True)
    (out/"logs"/"run.json").write_text(json.dumps({
        "platform": platform.platform(), "python": platform.python_version(),
        "counts": {k: max(30, int(v*scale)) for k, v in COUNTS.items()},
        "seeds": SEEDS, "horizon": HORIZON, "target_steps": COSTS,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    run(args.out, args.scale)
