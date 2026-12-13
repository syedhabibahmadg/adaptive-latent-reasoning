import argparse
import csv
import gzip
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

from analyze import interval, exact_signflip

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "learned"


def main(DIR):
    totals = defaultdict(list)
    for path in sorted(DIR.glob("predictions-*.jsonl.gz")):
        seed = int(path.name.split("-")[1].split(".")[0])
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                split, method, target, item, true, pred, calls = json.loads(line)
                totals[seed, split, method, target].append((true == pred, calls))
    with (DIR/"results.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == len(totals) == 195
    mean = {}
    for row in data:
        key = (int(row["seed"]), row["split"], row["method"], int(row["target_steps"]))
        records = totals[key]
        assert len(records) == 600
        accuracy = stats.mean(c for c, _ in records)
        assert accuracy == float(row["accuracy"])
        assert stats.mean(k for _, k in records) == float(row["mean_steps"])
        mean[key] = accuracy
    with (DIR/"paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "control", "gain_delta", "t95_lo", "t95_hi", "signflip_p"])
        for split in ("id", "cross", "ood"):
            for compare in ("fixed", "direct", "confidence", "stability"):
                values = [mean[seed, split, "gain", 4] -
                          mean[seed, split, compare, 0 if compare == "direct" else 4]
                          for seed in (11, 29, 47, 83, 101)]
                writer.writerow([split, compare, *interval(values), exact_signflip(values)])
    print("Verified 195 learned accuracy and call-count aggregates against 117,000 scored predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DIR)
    main(parser.parse_args().dir)
