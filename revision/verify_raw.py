"""Recompute aggregate accuracy and evaluation counts directly from raw traces."""
import collections
import csv
import gzip
import json
from pathlib import Path
import statistics as st
import sys
from benchmarks import read_json,score
from synthetic_20 import SEEDS

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from experiment import evaluate

def table(p):return list(csv.DictReader(p.open()))

def verify_analytic():
    root=ROOT/"synthetic-20"
    data={(int(r["seed"]),r["split"],r["method"],int(r["target_steps"]),r["setting"]):r
          for r in table(root/"Experimental_Results.csv")}
    for seed in SEEDS:
        rules=json.loads((root/"checkpoints"/f"seed-{seed}.json").read_text())["policies"]
        with gzip.open(root/"logs"/f"seed-{seed}.jsonl.gz","rt") as stream:
            traces=list(map(json.loads,stream))
        for split in ("id","cross","ood"):
            split_rows=[r for r in traces if r["split"]==split]
            for method,target,label,params in rules:
                outcomes,_=evaluate(split_rows,method,params)
                r=data[seed,split,method,target,label]
                assert int(r["n"])==len(outcomes)
                assert float(r["accuracy"])==st.mean(x[0] for x in outcomes)
                assert float(r["mean_steps"])==st.mean(x[1] for x in outcomes)
    return len(data)

def verify_learned():
    root=ROOT/"learned-proposals"
    index={(int(r["seed"]),r["split"],r["method"],int(r["target_steps"])):r
           for r in table(root/"results.csv")}
    n=0
    for seed in SEEDS:
        counts=collections.defaultdict(lambda:[0,0,0])
        with gzip.open(root/f"predictions-{seed}.jsonl.gz","rt") as f:
            for split,method,target,item,gold,pred,calls in map(json.loads,f):
                bucket=counts[split,method,target]
                bucket[0]+=1
                bucket[1]+=gold==pred
                bucket[2]+=calls
        for key,(total,hits,steps) in counts.items():
            r=index[(seed,*key)]
            assert int(r["n"])==total and float(r["accuracy"])==hits/total
            assert float(r["mean_steps"])==steps/total
            n+=total
    return len(index),n

def verify_text():
    n=0
    for directory in (ROOT,ROOT/"matched-text",ROOT/"matched-expanded"):
        inputs={r["id"]:r for r in read_json(directory/"benchmark_subset.jsonl")}
        found=set()
        for row in read_json(directory/"ollama-qwen3-1.7b.jsonl"):
            key=(row["id"],row["method"])
            assert key not in found
            found.add(key)
            prediction,right=score(inputs[row["id"]],row["answer"])
            assert prediction==row["prediction"] and right==row["correct"],(directory,key)
            n+=1
    return n

if __name__=="__main__":
    data={"analytic_aggregates":verify_analytic(),"learned_aggregates_and_scored_outputs":verify_learned(),
          "recomputed_text_scores":verify_text()}
    (ROOT/"Aggregate_Verification.json").write_text(json.dumps(data,indent=2))
    print(json.dumps(data),flush=True)
