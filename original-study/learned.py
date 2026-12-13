"""Learned conditional flow stress test with a matched direct readout."""
import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from experiment import (SEEDS, HORIZON, MOD, NOISE, fit, choose, select)


def sample(n, split, seed):
    rng = random.Random(seed)
    xs, zs, labels, visible = [], [], [], []
    for _ in range(n):
        depth = 4 if split == "cross" else 3
        start = rng.randrange(MOD) if split == "cross" else 0
        point = start
        path = torch.zeros(4, MOD)
        cond = torch.zeros(4, 2*MOD+2)
        evidences = []
        for i in range(depth):
            edges = rng.sample(range(1, MOD), 2)
            bit = rng.randrange(2)
            evidence = rng.gauss(2*bit-1, NOISE.get(split, 1.0))
            cond[i, edges[0]] = cond[i, MOD+edges[1]] = 1
            cond[i, -2] = evidence
            cond[i, -1] = 1
            point = (point+edges[bit]) % MOD
            path[i, point] = 1
            evidences.append(abs(evidence))
        xs.append(torch.cat((cond.flatten(), F.one_hot(torch.tensor(start), MOD))))
        zs.append(path.flatten())
        labels.append(point)
        visible.append([min(evidences), statistics.mean(evidences)])
    return torch.stack(xs), torch.stack(zs), torch.tensor(labels), visible


class ConditionalFlow(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(4*(2*MOD+2)+MOD+4*MOD+2, width),
                                   nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.SiLU())
        self.flow = nn.Linear(width, 4*MOD)
        self.answer = nn.Linear(width, MOD)

    def forward(self, x, z, t, direct=False):
        mode = torch.full_like(t, int(direct))
        hidden = self.trunk(torch.cat((x, z, t, mode), dim=1))
        return self.flow(hidden), self.answer(hidden)


def losses(model, x, clean, labels, rng):
    noise = torch.randn(clean.shape, generator=rng)
    t = torch.rand((len(x), 1), generator=rng)
    z = (1-t)*noise + t*clean
    velocity, logits = model(x, z, t)
    _, direct = model(x, torch.zeros_like(z), torch.zeros_like(t), direct=True)
    return (F.mse_loss(velocity, clean-noise), F.cross_entropy(logits, labels),
            F.cross_entropy(direct, labels))


@torch.no_grad()
def traces(model, data, seed):
    x, clean, labels, visible = data
    rng = torch.Generator().manual_seed(seed)
    z = torch.randn(clean.shape, generator=rng)
    t = torch.zeros((len(x), 1))
    _, direct = model(x, torch.zeros_like(z), t, direct=True)
    rows = [{"index": i, "answer": label, "direct": answer, "trajectory": []}
            for i, (label, answer) in enumerate(zip(labels.tolist(), direct.argmax(-1).tolist()))]
    previous = None
    for step in range(HORIZON):
        t.fill_(step/HORIZON)
        velocity, logits = model(x, z, t)
        p = logits.softmax(-1)
        top, answers = p.topk(2)
        motion = (p-previous).abs().sum(-1) if previous is not None else torch.ones(len(x))
        features = torch.stack((top[:, 0], top[:, 0]-top[:, 1],
                               -(p * p.clamp_min(1e-10).log()).sum(-1),
                               motion, velocity.square().mean(-1).sqrt()), 1)
        for row, answer, feats, extra, latent in zip(rows, answers[:, 0].tolist(),
                                                    features.tolist(), visible, z.tolist()):
            row["trajectory"].append({"answer": answer, "features": feats+extra, "latent": latent})
        previous = p
        z = z + velocity/HORIZON
    return rows


def run(root, steps, size, width):
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    columns = ("seed", "split", "method", "target_steps", "setting", "n", "accuracy", "mean_steps")
    with (root/"results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for seed in SEEDS:
            started = time.perf_counter()
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(200_000+seed)
            train = sample(size, "train", 1000*seed)
            validation = sample(400, "validation", 1000*seed+1)
            model = ConditionalFlow(width)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            with (root/f"loss-{seed}.csv").open("w", newline="") as log:
                logwriter = csv.writer(log)
                logwriter.writerow(["update", "train_flow", "train_exit_ce", "train_direct_ce",
                                    "validation_flow", "validation_exit_ce", "validation_direct_ce"])
                for step in range(1, steps+1):
                    batch = torch.randint(size, (128,), generator=rng)
                    batch_loss = losses(model, *(x[batch] for x in train[:3]), rng)
                    loss = batch_loss[0] + .5 * (batch_loss[1]+batch_loss[2])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    if step == 1 or step % 50 == 0 or step == steps:
                        with torch.no_grad():
                            val = losses(model, *validation[:3], torch.Generator().manual_seed(999))
                        logwriter.writerow([step, *(a.item() for a in (*batch_loss, *val))])
            model.eval()
            calibrate = traces(model, sample(600, "calibration", 1000*seed+2), 1000*seed+20)
            tuning = traces(model, validation, 1000*seed+21)
            prices = [-.10+i*.01 for i in range(36)]
            choices = {
                "gain": [(str(p), fit(calibrate, p, 2.)) for p in prices],
                "confidence": [(str(i/100), i/100) for i in range(0, 103, 2)],
                "stability": [(str(i/100), i/100) for i in range(-1, 51)],
            }
            policies = [("direct", 0, "", None)]
            for budget in (2, 4, 6):
                policies.append(("fixed", budget, str(budget), budget))
                for method, options in choices.items():
                    _, _, _, setting, p = select(tuning, method, options, budget)
                    policies.append((method, budget, setting, p))
            torch.save({"model": model.state_dict(), "width": width, "seed": seed,
                        "updates": steps, "training_items": size, "policies": policies,
                        "torch": str(torch.__version__)}, root/f"model-{seed}.pt")
            with (root/f"predictions-{seed}.jsonl").open("w") as raw:
                for split_index, split in enumerate(("id", "cross", "ood"), start=3):
                    rows = traces(model, sample(600, split, 1000*seed+split_index), 1000*seed+30+split_index)
                    for method, budget, setting, parameter in policies:
                        correct, costs = [], []
                        for row in rows:
                            k = 0 if method == "direct" else choose(row, method, parameter)
                            answer = row["direct"] if k == 0 else row["trajectory"][k-1]["answer"]
                            correct.append(int(answer == row["answer"]))
                            costs.append(k)
                            raw.write(json.dumps([split, method, budget, row["index"], row["answer"], answer, k])+"\n")
                        writer.writerow([seed, split, method, budget, setting, len(rows),
                                         statistics.mean(correct), statistics.mean(costs)])
            stream.flush()
            print(f"Seed {seed} completed in {time.perf_counter()-started:.1f} s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("learned"))
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--size", type=int, default=6000)
    parser.add_argument("--width", type=int, default=96)
    args = parser.parse_args()
    run(args.out, args.steps, args.size, args.width)
