"""Aggregate text benchmarks, the 20-seed extension, and learned-flow results."""
import csv
import json
import math
from pathlib import Path
import statistics as st
from latent_analysis import bootstrap, exact_mcnemar, holm, permutation
from benchmarks import extract

ROOT=Path(__file__).resolve().parent

def write(path,header,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def text():
    files=[ROOT/"ollama-qwen3-1.7b.jsonl",ROOT/"matched-text"/"ollama-qwen3-1.7b.jsonl",ROOT/"matched-expanded"/"ollama-qwen3-1.7b.jsonl"]
    summary=[]; stats=[]
    for name,path in zip(("short-variable-cap","matched-generation-cap","expanded-math-equal-cap"),files):
        if not path.exists():continue
        data=list(map(json.loads,path.read_text().splitlines()))
        for dataset in ("gsm8k","math500","arc","planning"):
            indexes={}
            for method in ("direct","cot"):
                rows=[r for r in data if r["dataset"]==dataset and r["method"]==method]
                if not rows: continue
                indexes[method]={r["id"]:r for r in rows}
                n=len(rows); acc=st.mean(int(r["correct"]) for r in rows)
                host=st.median(r["wall_ms"] for r in rows)
                peak=max(r["eval_count"] for r in rows)
                length=st.mean(r["done_reason"]=="length" for r in rows)
                p_eval=st.mean(r["prompt_eval_count"] for r in rows)
                gen=st.mean(r["eval_count"] for r in rows)
                # A truncated string without any final marker is treated as invalid
                # in this sensitivity report. The original scores are preserved.
                strict=st.mean(bool(r["correct"] and (
                    r["done_reason"]!="length" or "final answer:" in r["answer"].lower()
                    or "####" in r["answer"] or "\\boxed" in r["answer"])) for r in rows)
                summary.append([name,dataset,method,n,acc,strict,host,p_eval,gen,length,peak])
            if len(indexes)==2:
                keys=sorted(indexes["cot"].keys()&indexes["direct"].keys())
                d=[int(indexes["cot"][k]["correct"])-int(indexes["direct"][k]["correct"]) for k in keys]
                ci=bootstrap(d,nrep=5000)
                stats.append([name,dataset,len(keys),st.mean(d),*ci,exact_mcnemar(d),""])
    for protocol in set(r[0] for r in stats):
        scope=[r for r in stats if r[0]==protocol]
        for r,p in zip(scope,holm([r[-2] for r in scope])):r[-1]=p
    write(ROOT/"Text_Benchmark_Results.csv",["protocol","dataset","method","n","accuracy","strict_accuracy",
          "median_wall_ms","mean_prompt_tokens","mean_generation_tokens","fraction_length_stopped","observed_max_tokens"],summary)
    write(ROOT/"Text_Paired.csv",["protocol","dataset","n_pairs","cot_minus_direct","ci_low","ci_high","p_raw","p_holm"],stats)

def synthetic():
    v=ROOT/"synthetic-20"/"Experimental_Results.csv"
    l=ROOT/"learned-proposals"/"results.csv"
    out=[]; tests=[]
    for tag,path,methods in (("analytic-20",v,["direct","fixed","gain","confidence","stability","gain-no-motion"]),
                             ("learned-candidates-20",l,["direct","fixed","gain","confidence","stability"])):
        if not path.exists():continue
        data=read(path)
        for split in ("id","cross","ood"):
            stats={}
            for method in methods:
                eligible=[r for r in data if r["split"]==split and r["method"]==method
                          and int(r["target_steps"])==(0 if method=="direct" else 4)
                          and not r["setting"].startswith("ridge=")]
                if len(eligible)!=20:continue
                stats[method]={r["seed"]:float(r["accuracy"]) for r in eligible}
                out.append([tag,split,method,len(eligible),st.mean(stats[method].values()),
                            st.mean(float(r["mean_steps"]) for r in eligible)])
            if "gain" in stats:
                for control in ("direct","fixed","confidence","stability"):
                    if control not in stats:continue
                    d=[a-stats[control][seed] for seed,a in stats["gain"].items()]
                    tests.append([tag,split,control,len(d),st.mean(d),*bootstrap(d,nrep=5000),
                                  permutation(d,repeats=40000),""])
    for tag in set(r[0] for r in tests):
        block=[r for r in tests if r[0]==tag]
        for row,p in zip(block,holm([r[-2] for r in block])):row[-1]=p
    write(ROOT/"Synthetic_20_Results.csv",["experiment","split","method","seeds","accuracy","mean_steps"],out)
    write(ROOT/"Synthetic_20_Paired.csv",["experiment","split","control","seeds","gain_delta","ci_low","ci_high","p_raw","p_holm"],tests)

if __name__=="__main__":
    text()
    synthetic()
