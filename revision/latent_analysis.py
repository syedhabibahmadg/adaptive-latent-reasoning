"""Fit, freeze, and compare ARC policies on paired pretrained LLM prefixes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, NormalDist
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from experiment import linear_solve, dot

PRICES=[-.12+i*.01 for i in range(26)]


def split(rows):
    train=sorted((r for r in rows if r["split"]=="train"),
                 key=lambda r:hashlib.sha256(("arc-continuation-protocol-v1:"+r["id"]).encode()).digest())
    if any(r["id"] in {x["id"] for x in train} for r in rows if r["split"]=="test"):
        raise ValueError("Train/test ID overlap")
    k=2*len(train)//3
    return train[:k],train[k:],[r for r in rows if r["split"]=="test"]


def features(state,ablation):
    f=state["features"]
    if ablation=="no-motion": f=f[:3]+f[5:]
    if ablation=="confidence-only": f=f[:1]
    return [1.]+f


def fit(rows,price,ablation):
    rev=[]
    utility=[float(r["trajectory"][-1]["answer"]==r["gold"]) for r in rows]
    horizon=len(rows[0]["trajectory"])
    for j in reversed(range(horizon-1)):
        x=[features(r["trajectory"][j],ablation) for r in rows]
        cur=[float(r["trajectory"][j]["answer"]==r["gold"]) for r in rows]
        y=[v-c-price for v,c in zip(utility,cur)]
        n=len(x[0])
        a=[[sum(u[i]*u[k] for u in x)+(.5 if i==k else 0.) for k in range(n)] for i in range(n)]
        b=[sum(u[i]*t for u,t in zip(x,y)) for i in range(n)]
        w=linear_solve(a,b)
        utility=[v-price if dot(w,u)>0 else c for u,v,c in zip(x,utility,cur)]
        rev.append(w)
    return list(reversed(rev))


def choose(row,policy):
    typ,p,ablation=policy
    if typ=="fixed": return p
    for j,s in enumerate(row["trajectory"][:-1]):
        if typ=="confidence" and s["features"][0]>=p: return j
        if typ=="stability" and j>0 and s["features"][3]<=p: return j
        if typ=="gain" and dot(p[j],features(s,ablation))<=0: return j
    return len(row["trajectory"])-1


def result(row,policy):
    j=choose(row,policy)
    s=row["trajectory"][j]
    # All policies in the replay table incur the same scheduled readouts through exit.
    return float(s["answer"]==row["gold"]), j, s["cumulative_ms"], sum(x["readout_tokens"] for x in row["trajectory"][:j+1])+j


def evaluate(rows,policy):
    return tuple(mean(col) for col in zip(*(result(r,policy) for r in rows)))


def select(grid,validation,budget):
    candidates=[]
    for label,p in grid:
        acc,depth,_,_=evaluate(validation,p)
        candidates.append((abs(depth-budget),-acc,depth,label,p))
    return min(candidates,key=lambda x:x[:4]),candidates


def mixed_policy(candidates,fixed,validation,target):
    options=[(d,-a,label,policy) for _,a,d,label,policy in candidates]
    for p in fixed:
        acc,depth,_,_=evaluate(validation,p)
        options.append((depth,acc,"fixed-"+str(p[1]),p))
    order=lambda x:(abs(x[0]-target),-x[1],x[2])
    lo=min((x for x in options if x[0]<=target),key=order)
    hi=min((x for x in options if x[0]>=target),key=order)
    weight=(target-lo[0])/(hi[0]-lo[0]) if hi[0]>lo[0] else 0.
    return lo,hi,weight


def exact_mcnemar(delta):
    a=sum(x>0 for x in delta); b=sum(x<0 for x in delta); n=a+b
    return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.


def permutation(delta,seed=731,repeats=20000):
    rng=Random(seed); actual=abs(sum(delta))
    if actual<1e-12:return 1.
    nonzero=[x for x in delta if abs(x)>1e-12]
    return (1+sum(abs(sum(x if rng.getrandbits(1) else -x for x in nonzero))>=actual-1e-12
                  for _ in range(repeats)))/(repeats+1)


def bootstrap(delta,seed=901,nrep=10000):
    rng=Random(seed); n=len(delta)
    values=sorted(sum(rng.choices(delta,k=n))/n for _ in range(nrep))
    return values[int(.025*nrep)],values[int(.975*nrep)-1]


def holm(pvalues):
    out=[1.]*len(pvalues); prev=0.
    for rank,i in enumerate(sorted(range(len(pvalues)),key=pvalues.__getitem__)):
        prev=max(prev,min(1.,(len(pvalues)-rank)*pvalues[i]))
        out[i]=prev
    return out


def calibration(section):
    # Top-choice reliability with fixed confidence bins.
    data=[]
    for j in range(len(section[0]["trajectory"])):
        observations=[(r["trajectory"][j]["features"][0],r["trajectory"][j]["answer"]==r["gold"]) for r in section]
        loss=mean((p-c)**2 for p,c in observations)
        ece=0.
        for index in range(10):
            bin=[(p,c) for p,c in observations if min(9,int(p*10))==index]
            if bin:
                ece+=len(bin)/len(observations)*abs(mean(p for p,c in bin)-mean(c for p,c in bin))
        data.append([j,mean(c for _,c in observations),mean(p for p,_ in observations),loss,ece])
    return data


def analyze(qwen,tiny,out,primary_name='qwen'):
    out.mkdir(parents=True,exist_ok=True)
    allrows=[json.loads(l) for l in qwen.read_text().splitlines() if l]
    calibration_rows, validation,test=split(allrows)
    assert len(calibration_rows)>=30 and len(validation)>=15 and len(test)>=40
    maxdepth=len(test[0]["trajectory"])-1
    target=2.
    grids={
        "gain": [(str(x),("gain",fit(calibration_rows,x,"full"),"full")) for x in PRICES],
        "gain-no-motion": [(str(x),("gain",fit(calibration_rows,x,"no-motion"),"no-motion")) for x in PRICES],
        "gain-confidence-only": [(str(x),("gain",fit(calibration_rows,x,"confidence-only"),"confidence-only")) for x in PRICES],
        "confidence": [(str(i),("confidence",i/50,"full")) for i in range(10,52)],
        "stability": [(str(i),("stability",i/25,"full")) for i in range(-1,51)],
    }
    policies={f"fixed-{j}":("fixed",j,"full") for j in range(maxdepth+1)}
    tuning={}
    for name,grid in grids.items():
        best,candidates=select(grid,validation,target)
        _,_,_,label,p=best
        policies[name]=p
        tuning[name]={"choice":label,"validation":[list(x[:4]) for x in candidates]}
    fixed=[policies["fixed-0"],policies[f"fixed-{maxdepth}"]]
    _, candidates=select(grids["gain"],validation,target)
    lo,hi,weight=mixed_policy(candidates,fixed,validation,target)
    x=(1-weight)*lo[0]+weight*hi[0]
    assert abs(x-target)<1e-8

    # Uniform finite-sample lower bound over the grid. No selected gate is certified
    # if even its best confidence bound is negative; leave the anchor untouched.
    alpha=.05; m=len(grids["gain"])
    slacks=[]
    for code,p in grids["gain"]:
        diffs=[result(r,p)[0]-result(r,policies["fixed-0"])[0] for r in validation]
        lower=mean(diffs)-math.sqrt(2*math.log(m/alpha)/len(diffs))
        slacks.append((code,lower,p))
    eligible=[x for x in slacks if x[1]>=0.]
    policies["certified-or-anchor"]=max(eligible,key=lambda x:x[1])[2] if eligible else policies["fixed-0"]
    (out/"LLM_Policies.json").write_text(json.dumps({"policies":policies,"tuning":tuning,
        "mix":{"lo":lo,"hi":hi,"weight":weight,"target":target},
        "certificate":{"eligible":len(eligible),"best_lower":max(x[1] for x in slacks),"alpha":alpha},
        "split":{"fit":[r["id"] for r in calibration_rows],"validation":[r["id"] for r in validation],
                 "test":[r["id"] for r in test]}},indent=2),encoding="utf-8")

    sections=[(primary_name,test)]
    if tiny and tiny.exists():
        transfer=[json.loads(line) for line in tiny.read_text().splitlines() if line]
        sections.append(("tiny-transfer",[r for r in transfer if r["split"]=="test"]))
    headers=["model","method","n","accuracy","mean_latent_steps","mean_probed_ms","mean_model_positions_after_prompt",
             "vs_fixed2_delta","ci_low","ci_high","p_raw","p_holm","diff_vs_direct"]
    summary=[]
    for model,section in sections:
        if not section: continue
        primary=[]
        ref=[result(r,policies["fixed-2"])[0] for r in section]
        direct=[result(r,policies["fixed-0"])[0] for r in section]
        for name in [*policies,"gain-randomized"]:
            if name=="gain-randomized":
                outputs=[tuple((1-weight)*a+weight*b for a,b in zip(result(r,lo[3]),result(r,hi[3])))
                         for r in section]
            else:
                outputs=[result(r,policies[name]) for r in section]
            acc,depth,ms,positions=[mean(c) for c in zip(*outputs)]
            delta=[o[0]-a for o,a in zip(outputs,ref)]
            ci0,ci1=bootstrap(delta)
            p=permutation(delta) if name=="gain-randomized" else exact_mcnemar(delta)
            row=[model,name,len(section),acc,depth,ms,positions,mean(delta),ci0,ci1,p,"",acc-mean(direct)]
            summary.append(row)
            if name in ("gain","gain-randomized","confidence","stability"): primary.append(row)
        for row,val in zip(primary,holm([r[10] for r in primary])):
            row[11]=val
        with (out/f"llm-calibration-{model}.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["depth","accuracy","mean_confidence","top_brier","ece10"])
            w.writerows(calibration(section))
        with (out/f"llm-reversals-{model}.csv").open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["depth","repairs","harms","both_right","both_wrong"])
            for j in range(maxdepth+1):
                y=[r["trajectory"][j]["answer"]==r["gold"] for r in section]
                w.writerow([j,sum(a==0 and b for a,b in zip(direct,y)),
                            sum(a and not b for a,b in zip(direct,y)),
                            sum(a and b for a,b in zip(direct,y)),
                            sum(not a and not b for a,b in zip(direct,y))])
        discordance=mean((a!=b) for a,b in zip(direct,ref))
        z=NormalDist().inv_cdf(1-.05/8)+NormalDist().inv_cdf(.8)
        print(model, "n",len(section),"discordance",discordance,
              "80%-power MDE approx",z*math.sqrt(discordance/len(section)),flush=True)
    with (out/"LLM_Latent_Results.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--qwen",type=Path,required=True)
    p.add_argument("--tiny",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--primary-name",default="qwen")
    a=p.parse_args()
    analyze(a.qwen,a.tiny,a.out,a.primary_name)

