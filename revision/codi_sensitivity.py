"""Measure authored CODI depth effects and policy transfer from GSM8K to MATH-500."""
import csv
import json
from pathlib import Path
import re
from statistics import mean
from benchmarks import extract
from latent_analysis import bootstrap,exact_mcnemar,holm,result,permutation

R=Path(__file__).resolve().parent
def main():
    gsm=[r for r in map(json.loads,(R/"codi-gsm8k-prefixes.jsonl").read_text().splitlines()) if r["split"]=="test"]
    assert len(gsm)==40
    d0=[r["trajectory"][0]["answer"]==r["gold"] for r in gsm]
    rows=[]
    for j in range(1,7):
        cur=[r["trajectory"][j]["answer"]==r["gold"] for r in gsm]
        d=[int(b)-int(a) for a,b in zip(d0,cur)]
        rows.append([j,mean(cur),mean(d),*bootstrap(d,nrep=10000),exact_mcnemar(d),""])
    for row,p in zip(rows,holm([r[-2] for r in rows])):row[-1]=p
    with (R/"codi-eval"/"Depth_vs_Zero.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["depth","accuracy","delta","ci_low","ci_high","p_raw","p_holm"]);w.writerows(rows)
    math_source=R/"codi-math500-transfer.jsonl"
    if not math_source.exists(): return
    math_data=[json.loads(l) for l in math_source.read_text().splitlines()]
    if len(math_data)!=24:return
    marker=re.compile(r"\b(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*",re.I)
    for r in math_data:
        for state in r["trajectory"]:
            answer=marker.split(state["text"])[-1]
            state["answer"]=extract(answer,"math500")
    saved=json.loads((R/"codi-eval"/"LLM_Policies.json").read_text())
    mix=saved["mix"];policies=saved["policies"];weight=mix["weight"]
    report=[]
    for method in ("fixed-0","fixed-2","fixed-6","gain","gain-randomized","confidence","stability"):
        if method=="gain-randomized":
            candidates=[tuple((1-weight)*a+weight*b for a,b in zip(result(r,mix["lo"][3]),result(r,mix["hi"][3]))) for r in math_data]
        else:
            candidates=[result(r,policies[method]) for r in math_data]
        report.append([method,len(math_data),mean(v[0] for v in candidates),mean(v[1] for v in candidates)])
    with (R/"codi-eval"/"MATH500_Transfer.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["method","n","accuracy","mean_latent_depth"]);w.writerows(report)
if __name__=="__main__":main()
