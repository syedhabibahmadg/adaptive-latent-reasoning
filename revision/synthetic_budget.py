"""Apply the original validation-budget interpolation to the 20 new seeds."""
import bisect
import csv
import gzip
import json
from pathlib import Path
import statistics as st
import sys

from latent_analysis import bootstrap,holm,permutation
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from experiment import evaluate
from synthetic_20 import SEEDS

def main():
    source=R/"synthetic-20"
    out=[]
    for seed in SEEDS:
        c=json.loads((source/"checkpoints"/f"seed-{seed}.json").read_text())
        grid={(m,b,k):p for m,b,k,p in c["policies"]}
        with gzip.open(source/"logs"/f"seed-{seed}.jsonl.gz","rt",encoding="utf-8") as f:
            traces=list(map(json.loads,f))
        for method in ("gain","stability","confidence"):
            val=[(1.,"fixed",1),(8.,"fixed",8)]
            val.extend((calls,method,grid[m,b,name]) for m,b,_,_,calls,name in c["validation_choices"] if m==method)
            val.sort(key=lambda e:e[0])
            for budget in (2,4,6):
                j=bisect.bisect_left([v[0] for v in val],budget)
                a,ma,pa=val[j-1];b,mb,pb=val[j]
                w=(budget-a)/(b-a)
                for split in ("id","cross","ood"):
                    records=[r for r in traces if r["split"]==split]
                    lo,_=evaluate(records,ma,pa);hi,_=evaluate(records,mb,pb)
                    fix,_=evaluate(records,"fixed",budget)
                    acc=st.mean((1-w)*x[0]+w*y[0] for x,y in zip(lo,hi))
                    cost=st.mean((1-w)*x[1]+w*y[1] for x,y in zip(lo,hi))
                    out.append([seed,method,split,budget,acc,cost,acc-st.mean(x[0] for x in fix),w])
    with (R/"Synthetic_20_BudgetMatched.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["seed","method","split","validation_target","expected_accuracy",
            "expected_realized_calls","delta_vs_fixed","upper_weight"]);w.writerows(out)
    report=[]
    for split in ("id","cross","ood"):
        rows=[r for r in out if r[1:4]==["gain",split,4]]
        diffs=[r[6] for r in rows]
        report.append([split,len(rows),st.mean(r[4] for r in rows),st.mean(r[5] for r in rows),
                       st.mean(diffs),*bootstrap(diffs),permutation(diffs,repeats=50000),""])
    for r,p in zip(report,holm([r[-2] for r in report])):r[-1]=p
    with (R/"Synthetic_20_BudgetMatched_Summary.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","seeds","accuracy","realized_calls","vs_fixed4_delta",
                                     "ci_low","ci_high","p","p_holm"]);w.writerows(report)

if __name__=="__main__":main()
