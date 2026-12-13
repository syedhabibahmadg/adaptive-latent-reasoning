"""Export the exact paired latent subset used for seeded UMAP."""
import argparse
import json
from pathlib import Path

from analyze import read_trace

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("umap-input.json"))
    args = parser.parse_args()
    records = [row for row in read_trace(11) if row["split"] == "id"][:120]
    data = [{"item": r["index"], "exit": k+1, "features": r["trajectory"][k]["latent"]}
            for r in records for k in (0, 7)]
    args.out.write_text(json.dumps(data), encoding="utf-8")
