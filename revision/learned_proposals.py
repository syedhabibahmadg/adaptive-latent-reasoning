"""Train and evaluate the shared-head flow with a NumPy CPU backend."""
import argparse
import csv
import gzip
import json
import itertools
import random
import statistics
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from experiment import HORIZON, MOD, NOISE, SEEDS, choose, fit, select

SEEDS=(107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,211)
LATENT = 4 * MOD
CONTEXT = 4 * (2*MOD+2) + MOD


def sample(count, split, seed, structured=False):
    rng = random.Random(seed)
    depth = 4 if split == "cross" else 3
    cond = np.zeros((count, CONTEXT + 3*MOD*structured), dtype=np.float32)
    clean = np.zeros((count, LATENT), dtype=np.float32)
    visible = np.zeros((count, 2), dtype=np.float32)
    answers = np.empty(count, dtype=np.int64)
    for n in range(count):
        start = rng.randrange(MOD) if split == "cross" else 0
        cond[n, 4*(2*MOD+2)+start] = 1
        point, magnitudes = start, []
        observations = []
        for stage in range(depth):
            edges = rng.sample(range(1, MOD), 2)
            bit = rng.randrange(2)
            evidence = rng.gauss(2*bit-1, NOISE.get(split, 1.0))
            offset = stage*(2*MOD+2)
            cond[n, offset+edges[0]] = cond[n, offset+MOD+edges[1]] = 1
            cond[n, offset+2*MOD] = evidence
            cond[n, offset+2*MOD+1] = 1
            point = (point+edges[bit]) % MOD
            clean[n, stage*MOD+point] = 1
            magnitudes.append(abs(evidence))
            observations.append((edges,evidence))
        visible[n] = min(magnitudes), statistics.mean(magnitudes)
        answers[n] = point
        if structured:
            # Per-residue summaries of candidate evidence. No answer posterior or
            # selected analytic answer is provided to the flow or direct readout.
            grouped=[[] for _ in range(MOD)]
            for bits in itertools.product((0,1),repeat=depth):
                position=start
                signal=0.
                for (edges,evidence), b in zip(observations,bits):
                    position=(position+edges[b])%MOD
                    signal+=evidence*(2*b-1)
                grouped[position].append(signal)
            bound=max(1.,sum(magnitudes))
            for residue, signals in enumerate(grouped):
                if signals:
                    cond[n,CONTEXT+3*residue:CONTEXT+3*residue+3]=(
                        len(signals)/(2**depth),max(signals)/bound,statistics.mean(signals)/bound)
    return cond, clean, answers, visible


def softmax(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, rng, width, context=CONTEXT):
        dimensions = [context + LATENT + 2, width, width, width, LATENT + MOD]
        self.params = []
        for incoming, outgoing in zip(dimensions, dimensions[1:]):
            variance = 2 / (incoming + outgoing)
            self.params.extend([rng.standard_normal((incoming, outgoing), dtype=np.float32)
                                * np.sqrt(variance), np.zeros(outgoing, dtype=np.float32)])
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]

    def forward(self, inputs):
        activations, derivatives = [inputs], []
        for i in range(0, len(self.params), 2):
            projected = activations[-1] @ self.params[i] + self.params[i+1]
            if i < len(self.params)-2:
                sig = 1/(1+np.exp(-np.clip(projected, -70, 70)))
                derivatives.append(sig + projected*sig*(1-sig))
                projected = projected * sig
            activations.append(projected)
        return activations, derivatives

    def update(self, activations, derivatives, grad, step):
        gradients = []
        for layer in reversed(range(len(self.params)//2)):
            gradients.extend([grad.sum(axis=0), activations[layer].T @ grad])
            if layer > 0:
                grad = (grad @ self.params[2*layer].T) * derivatives[layer-1]
        for p, first, second, g in zip(self.params, self.first, self.second, reversed(gradients)):
            first[:] = .9*first + .1*g
            second[:] = .999*second+.001*g*g
            p -= .002*((first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)+.01*p)


def input_matrix(x, z, t, direct=False):
    return np.concatenate((x, z, t, np.full_like(t, direct)), axis=1)


def objective(model, data, rng, step=0):
    x, clean, y = data
    n = len(y)
    noise = rng.standard_normal(clean.shape, dtype=np.float32)
    t = rng.random((n, 1), dtype=np.float32)
    state = (1-t)*noise+t*clean
    inputs = np.concatenate((input_matrix(x, state, t),
                             input_matrix(x, np.zeros_like(state), np.zeros_like(t), True)))
    acts, derivs = model.forward(inputs)
    out = acts[-1]
    errors = out[:n, :LATENT] - (clean-noise)
    probabilities = softmax(out[:, LATENT:])
    labels = np.tile(y, 2)
    true = probabilities[np.arange(2*n), labels]
    ce = -np.log(np.maximum(true, 1e-30))
    values = [float(np.mean(errors**2)), float(np.mean(ce[:n])), float(np.mean(ce[n:]))]
    if step:
        grad = np.zeros_like(out)
        grad[:n, :LATENT] = 2*errors/errors.size
        probabilities[np.arange(2*n), labels] -= 1
        grad[:, LATENT:] = probabilities*.5/n
        model.update(acts, derivs, grad, step)
    return values


def traces(model, data, seed):
    x, clean, labels, visible = data
    noise = np.random.default_rng(seed)
    z = noise.standard_normal(clean.shape, dtype=np.float32)
    t = np.zeros((len(x), 1), dtype=np.float32)
    out, _ = model.forward(input_matrix(x, np.zeros_like(z), t, True))
    direct = out[-1][:, LATENT:].argmax(axis=1)
    rows = [{"index": i, "answer": int(label), "direct": int(ans), "trajectory": []}
            for i, (label, ans) in enumerate(zip(labels, direct))]
    previous = None
    for step in range(HORIZON):
        t.fill(step/HORIZON)
        out, _ = model.forward(input_matrix(x, z, t))
        velocity, logits = out[-1][:, :LATENT], out[-1][:, LATENT:]
        p = softmax(logits)
        sorted_p = np.sort(p, axis=1)
        motion = np.abs(p-previous).sum(axis=1) if previous is not None else np.ones(len(x))
        desc = np.column_stack((sorted_p[:, -1], sorted_p[:, -1]-sorted_p[:, -2],
                                -(p*np.log(np.maximum(p, 1e-30))).sum(axis=1),
                                motion, np.sqrt(np.mean(velocity**2, axis=1)), visible))
        for row, answer, features, latent in zip(rows, p.argmax(axis=1), desc.tolist(), z.tolist()):
            row["trajectory"].append({"answer": int(answer), "features": features, "latent": latent})
        previous = p
        z = z+velocity/HORIZON
    return rows


def run(out, steps, size, width, structured=False):
    out.mkdir(parents=True, exist_ok=True)
    (out/"config.json").write_text(json.dumps({
        "backend": f"NumPy {np.__version__}", "updates": steps, "training_items": size,
        "width": width, "seeds": SEEDS, "candidate_evidence_features": structured,
    }, indent=2))
    with (out/"results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "split", "method", "target_steps", "setting", "n", "accuracy", "mean_steps"])
        for seed in SEEDS:
            begin = time.perf_counter()
            rng = np.random.default_rng(seed)
            model = Model(rng, width, CONTEXT + 3*MOD*structured)
            train = sample(size, "train", 1000*seed, structured)[:3]
            valid = sample(400, "validation", 1000*seed+1, structured)
            with (out/f"loss-{seed}.csv").open("w", newline="") as lossfile:
                log = csv.writer(lossfile)
                log.writerow(["update", "train_flow", "train_exit_ce", "train_direct_ce", "validation_flow",
                              "validation_exit_ce", "validation_direct_ce"])
                for step in range(1, steps+1):
                    batch = rng.integers(0, size, size=128)
                    measured = objective(model, [a[batch] for a in train], rng, step)
                    if step == 1 or step % 50 == 0 or step == steps:
                        log.writerow([step, *measured, *objective(model, valid[:3], np.random.default_rng(999))])
            calibration = traces(model, sample(600, "calibration", 1000*seed+2, structured), 1000*seed+20)
            tuning = traces(model, valid, 1000*seed+21)
            prices = [-.10+i*.01 for i in range(36)]
            choices = {
                "gain": [(str(p), fit(calibration,p,2.)) for p in prices],
                "confidence": [(str(i/100), i/100) for i in range(0, 103, 2)],
                "stability": [(str(i/100), i/100) for i in range(-1, 51)],
            }
            policies = [("direct", 0, "", None)]
            for budget in (2, 4, 6):
                policies.append(("fixed", budget, str(budget), budget))
                for method, options in choices.items():
                    _, _, _, label, parameter = select(tuning, method, options, budget)
                    policies.append((method, budget, label, parameter))
            np.savez_compressed(out/f"model-{seed}.npz", *model.params)
            (out/f"policies-{seed}.json").write_text(json.dumps(policies, indent=2))
            with gzip.open(out/f"predictions-{seed}.jsonl.gz", "wt", encoding="utf-8") as raw:
                for split_id, split in enumerate(("id", "cross", "ood"), start=3):
                    records = traces(model, sample(600, split, 1000*seed+split_id, structured), 1000*seed+30+split_id)
                    for method, budget, setting, parameter in policies:
                        scores, costs = [], []
                        for row in records:
                            depth = 0 if method == "direct" else choose(row, method, parameter)
                            pred = row["direct"] if not depth else row["trajectory"][depth-1]["answer"]
                            scores.append(pred == row["answer"])
                            costs.append(depth)
                            raw.write(json.dumps([split, method, budget, row["index"], row["answer"], pred, depth])+"\n")
                        writer.writerow([seed, split, method, budget, setting, len(records),
                                         statistics.mean(scores), statistics.mean(costs)])
            stream.flush()
            print(f"Seed {seed}: {time.perf_counter()-begin:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("learned"))
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--size", type=int, default=6000)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--seeds", type=int,default=20)
    args = parser.parse_args()
    SEEDS=SEEDS[:args.seeds]
    run(args.out, args.steps, args.size, args.width, args.structured)
