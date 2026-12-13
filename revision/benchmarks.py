"""Deterministic benchmark subset preparation and local Qwen answer generation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
import time
from urllib.request import Request, urlopen

MODELS = ("qwen3:1.7b", "tinyllama:latest")
ROOT = Path(__file__).resolve().parent
NUM = re.compile(r"(?<![a-zA-Z0-9])-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?")
TAG = re.compile(r"(?:final\s*answer|answer)\s*[:=]\s*(.+)", re.I)


def decimal(value):
    text = value.strip().replace(",", "").replace("$", "").strip("{}")
    try:
        a, b = text.split("/") if "/" in text else (text,"1")
        numerator, denominator = Decimal(a), Decimal(b)
        if not (numerator.is_finite() and denominator.is_finite()) or not denominator:
            return None
        return str((numerator/denominator).normalize())
    except (ValueError, InvalidOperation):
        return None


def final_text(text):
    tags = TAG.findall(text)
    return tags[-1].strip() if tags else text.strip()


def extract(text, dataset):
    value = final_text(text)
    if dataset == "arc":
        found = re.match(r"\s*[\(\[]?([A-E1-5])(?:[\s).:\]]|$)",value,re.I)
        return found[1].upper() if found else None
    if dataset == "planning":
        route = re.findall(r"\b[A-H]\b", value.upper())
        return route or None
    if dataset == "gsm8k":
        if "####" in value:
            value = value.rsplit("####",1)[1]
        nums = NUM.findall(value)
        return decimal(nums[-1]) if nums else None
    box = re.search(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", value)
    if box:
        value=box[1]
    value = value.strip().rstrip(".").strip("$").strip()
    fraction = re.fullmatch(r"(-?)\\(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}",value)
    if fraction:
        return decimal(f"{fraction[1]}{fraction[2]}/{fraction[3]}")
    result = decimal(value)
    return result if result is not None else re.sub(r"\s+|\\left|\\right", "", value)


def score(record, text):
    pred = extract(text,record["dataset"])
    if record["dataset"] == "planning":
        cost = record["edges"]
        valid = (pred and len(set(pred))==len(pred) and pred[0]==record["start"]
                 and pred[-1]==record["end"] and all(a+b in cost for a,b in zip(pred,pred[1:])))
        return pred, bool(valid and sum(cost[a+b] for a,b in zip(pred,pred[1:]))==record["gold"])
    return pred, pred is not None and pred==record["gold"]


def read_json(path):
    text=path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def planning(n):
    import heapq
    result=[]
    for i in range(n):
        rng=random.Random(98021+i)
        nodes="ABCDEF" if i%3 else "ABCDEFGH"
        edges={}
        for j,a in enumerate(nodes):
            for k,b in enumerate(nodes):
                if j!=k and (k==j+1 or rng.random()<.26):
                    edges[a+b]=rng.randint(1,9)
        start,end=nodes[0],nodes[-1]
        best={start:0}
        heap=[(0,start)]
        while heap:
            d,a=heapq.heappop(heap)
            if d!=best[a]: continue
            for b in nodes:
                if a+b in edges and d+edges[a+b]<best.get(b,10**9):
                    best[b]=d+edges[a+b]
                    heapq.heappush(heap,(best[b],b))
        notation=", ".join(f"{a}->{b}:{w}" for (a,b),w in edges.items())
        q=f"Find a minimum total cost path from {start} to {end}. Directed edges with costs: {notation}. Return the node sequence."
        result.append(dict(id=f"plan-{i}",dataset="planning",question=q,gold=best[end],
                           start=start,end=end,edges=edges))
    return result


def choose(rows,n,namespace):
    return sorted(rows,key=lambda x: hashlib.sha256((namespace+str(x["id"])).encode()).digest())[:n]


def prepare(data,n,include_calibration=True):
    result=[]
    for filename,dataset,split in (("gsm-test.jsonl","gsm8k","test"),
                                   ("gsm-train.jsonl","gsm8k","calibration"),
                                   ("math500.jsonl","math500","test"),
                                   ("arc-test.jsonl","arc","test")):
        if split=="calibration" and not include_calibration: continue
        path=data/filename
        if not path.exists():
            print(f"Missing {path}",flush=True)
            continue
        subset=[]
        for i,row in enumerate(read_json(path)):
            row=row.get("row",row)
            identifier=f"{dataset}-{split}-{i}"
            q=row.get("question",row.get("problem"))
            answer=row.get("answerKey",row.get("answer"))
            if dataset=="arc":
                q+="\n"+"\n".join(f"{a}. {b}" for a,b in zip(row["choices"]["label"],row["choices"]["text"]))
                gold=answer.upper()
            else:
                gold=extract(answer,dataset)
            subset.append(dict(id=identifier,dataset=dataset,question=q,gold=gold,split=split))
        result.extend(choose(subset,n if split=="test" else 2*n,"revision-2026-12-13"))
    for j,row in enumerate(planning(n)):
        result.append(dict(row,split="test"))
    return result


def call(record,method,model,cap_override=None):
    instruction={"arc":"Give the option label.","planning":"Give only the path node sequence after the final answer marker.",
                 "gsm8k":"Give the numerical result.","math500":"Give the exact mathematical result."}[record["dataset"]]
    mode={"direct":"Answer directly without written reasoning.","cot":"Work step by step before giving the final answer."}[method]
    payload={"model":model,"prompt":f"{record['question']}\n{mode} {instruction} Use the format Final answer: <answer>.",
             "stream":False,"options":{"temperature":0,"seed":31,"num_predict":cap_override or (96 if method=="cot" else 24),
                                       "num_ctx":1024},"keep_alive":"15m"}
    if model.startswith("qwen"):
        payload["think"]=False
    request=Request("http://127.0.0.1:11434/api/generate",json.dumps(payload).encode(),{"Content-Type":"application/json"})
    started=time.perf_counter()
    with urlopen(request,timeout=150) as stream:
        resp=json.load(stream)
    pred,correct=score(record,resp["response"])
    fields={k:resp.get(k) for k in ("total_duration","load_duration","prompt_eval_count","prompt_eval_duration",
                                   "eval_count","eval_duration","done_reason")}
    return dict(id=record["id"],dataset=record["dataset"],model=model,method=method,
                answer=resp["response"],prediction=pred,gold=record["gold"],correct=correct,
                token_cap=payload["options"]["num_predict"],
                wall_ms=(time.perf_counter()-started)*1000,**fields)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path)
    p.add_argument("--prepared",type=Path)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--n",type=int,default=40)
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--test-only",action="store_true")
    p.add_argument("--datasets", nargs="+",default=["gsm8k","math500","arc","planning"])
    p.add_argument("--model",choices=MODELS,default=MODELS[0])
    p.add_argument("--cap",type=int)
    p.add_argument("--methods",nargs="+",choices=("direct","cot"),default=["direct","cot"])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not (args.data or args.prepared): p.error("Supply --data or --prepared")
    prepared=read_json(args.prepared) if args.prepared else prepare(args.data,args.n,include_calibration=not args.test_only)
    prepared=[r for r in prepared if r["dataset"] in args.datasets]
    (args.out/"benchmark_subset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in prepared),encoding="utf-8")
    if args.prepare_only: return
    path=args.out/("ollama-"+args.model.replace(":","-")+".jsonl")
    done={(r["id"],r["method"]) for r in read_json(path)} if path.exists() else set()
    with path.open("a",encoding="utf-8",buffering=1) as out:
        for record in prepared:
            if record["split"]!="test": continue
            modes=list(args.methods)
            if int(hashlib.sha256(record["id"].encode()).hexdigest(),16)%2:
                modes.reverse()
            for method in modes:
                if (record["id"],method) in done: continue
                row=call(record,method,args.model,args.cap)
                out.write(json.dumps(row)+"\n")
                print(f"{record['id']} {method} {row['correct']} {row['wall_ms']:.0f} ms",flush=True)

if __name__=="__main__":
    main()



