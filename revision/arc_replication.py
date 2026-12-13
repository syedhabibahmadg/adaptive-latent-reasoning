"""Replay frozen ARC rules on a disjoint replication slice without retuning."""
import csv
import json
from pathlib import Path
from statistics import mean,median
from latent_analysis import result,bootstrap,exact_mcnemar,permutation,holm

R=Path(__file__).resolve().parent
def load(name):
    return list(map(json.loads,(R/name).read_text().splitlines()))

def main():
    primary=load("qwen-latent-main.jsonl")
    replication=load("qwen-latent-replication.jsonl")
    policies=json.loads((R/"LLM_Policies.json").read_text())
    m=policies["mix"]
    lo,hi,w=m["lo"][3],m["hi"][3],m["weight"]
    pilot={r["id"] for r in primary}
    assert len(replication)==200,len(replication)
    assert len({r["id"] for r in replication})==200
    assert not (pilot&{r["id"] for r in replication})
    ref=[result(r,policies["policies"]["fixed-2"])[0] for r in replication]
    data=[]
    for name in ("fixed-0","fixed-2","fixed-5","gain","gain-randomized","confidence","stability"):
        policy=policies["policies"].get(name)
        if policy:
            values=[result(r,policy) for r in replication]
        else:
            values=[tuple((1-w)*a+w*b for a,b in zip(result(r,lo),result(r,hi))) for r in replication]
        delta=[a[0]-b for a,b in zip(values,ref)]
        rawp=permutation(delta) if name=="gain-randomized" else exact_mcnemar(delta)
        data.append([name,mean(v[0] for v in values),mean(v[1] for v in values),
                     mean(delta),*bootstrap(delta),rawp,""])
    finalists=data[3:]
    for row,p in zip(finalists,holm([r[-2] for r in finalists])):row[-1]=p
    with (R/"LLM_ARC_Replication.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["policy","accuracy","latent_depth","vs_fixed2","ci_low","ci_high","p","p_holm"])
        w.writerows(data)
    one=load("qwen-fixed2-one-readout.jsonl")
    first={r["id"]:r["trajectory"][2] for r in primary if r["split"]=="test"}
    pairs=[(r["trajectory"][0],first[r["id"]]) for r in one]
    audit=dict(items=len(pairs),answer_agreement=mean(a["answer"]==b["answer"] for a,b in pairs),
               median_terminal_only_ms=median(a["cumulative_ms"] for a,b in pairs),
               median_all_probes_ms=median(b["cumulative_ms"] for a,b in pairs),
               max_probability_delta=max(max(abs(a-b) for a,b in zip(x["prob"],y["prob"])) for x,y in pairs))
    (R/"LLM_Terminal_Probe_Audit.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":main()
