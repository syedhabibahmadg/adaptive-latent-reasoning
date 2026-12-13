"""Describe where continuous feedback repairs, harms, or preserves answers."""
import csv
import json
from pathlib import Path
from statistics import median, mean
from latent_analysis import exact_mcnemar, bootstrap

R=Path(__file__).resolve().parent

def load(file):
    return [r for r in map(json.loads,(R/file).read_text(encoding="utf-8").splitlines()) if r["split"]=="test"]

def main():
    q=load("qwen-latent-main.jsonl")
    low=load("qwen-latent-low-scale.jsonl")
    alt={r["id"]:r for r in low}
    n=len(q)
    if n!=100 or len(alt)!=n: raise ValueError("Expected complete held-out slices")
    with (R/"LLM_Scale_Ablation.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["depth","n","accuracy_rms_015","accuracy_rms_005",
                                       "paired_delta_005_minus_015","ci_low","ci_high","p_mcnemar"])
        for j in range(6):
            a=[r["trajectory"][j]["answer"]==r["gold"] for r in q]
            b=[alt[r["id"]]["trajectory"][j]["answer"]==r["gold"] for r in q]
            d=[int(y)-int(x) for x,y in zip(a,b)]
            w.writerow([j,n,mean(a),mean(b),mean(d),*bootstrap(d,nrep=5000),exact_mcnemar(d)])
    with (R/"LLM_Confidence_Strata.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["first_confidence_quartile","depth","n","initial_accuracy",
                                    "repair_per_item","harm_per_item","net","median_probed_ms"])
        by_conf=sorted(q,key=lambda r:max(r["trajectory"][0]["prob"]))
        for k in range(4):
            sub=by_conf[k*n//4:(k+1)*n//4]
            for j in range(1,6):
                a=[r["trajectory"][0]["answer"]==r["gold"] for r in sub]
                b=[r["trajectory"][j]["answer"]==r["gold"] for r in sub]
                repair=mean(not x and y for x,y in zip(a,b))
                harm=mean(x and not y for x,y in zip(a,b))
                w.writerow([k+1,j,len(sub),mean(a),repair,harm,repair-harm,
                            median(r["trajectory"][j]["cumulative_ms"] for r in sub)])
    cases=[]
    for row in q:
        x,y=row["trajectory"][0],row["trajectory"][-1]
        if (x["answer"]==row["gold"])!=(y["answer"]==row["gold"]):
            cases.append(dict(id=row["id"],at_zero=x["answer"],at_five=y["answer"],
                             gold=row["gold"],confidence_zero=max(x["prob"]),confidence_five=max(y["prob"])))
    (R/"LLM_Answer_Reversal_Cases.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
