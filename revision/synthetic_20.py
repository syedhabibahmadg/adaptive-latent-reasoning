"""Prespecified 20 independent generator/calibration seeds for the original flow."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import experiment

SEEDS=(107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,211)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"synthetic-20")
    p.add_argument("--scale",type=float,default=.5)
    args=p.parse_args()
    experiment.SEEDS=SEEDS
    experiment.run(args.out,args.scale)
    for source in (args.out/"logs").glob("seed-*.jsonl"):
        final=source.with_suffix(".jsonl.gz")
        with source.open("rb") as inp,gzip.open(final,"wb",compresslevel=5) as dest:
            shutil.copyfileobj(inp,dest)
        with gzip.open(final,"rb") as f:
            assert sum(1 for _ in f)==3*max(30, int(experiment.COUNTS["id"]*args.scale))
        source.unlink()
