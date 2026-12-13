"""Interleave matched one-readout and scheduled-probe timing in one GPU context."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean,median
from native_latent import Engine,rollout,row_arc

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--runtime",type=Path,required=True)
 p.add_argument("--weights",type=Path,required=True)
 p.add_argument("--arc",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 args=p.parse_args()
 rows=json.loads(args.arc.read_text(encoding="utf-8"))["rows"]
 warm=[row_arc(r,"test") for r in rows[30:33]]
 questions=[row_arc(r,"test") for r in rows[:30]]
 engine=Engine(args.runtime,args.weights,layers=99)
 rng=Random(705)
 records=[]
 try:
  for row in warm:
   for only in (True,False):rollout(engine,row,2,.15,"qwen",only)
  for row in questions:
   order=[True,False];rng.shuffle(order)
   states={}
   for only in order:
    states["one" if only else "scheduled"]=rollout(engine,row,2,.15,"qwen",only)["trajectory"][-1]
   records.append(dict(id=row["id"],order=order,**states))
 finally:
  engine.shutdown()
 with args.out.open("w",encoding="utf-8") as f:
  for r in records:f.write(json.dumps(r)+"\n")
 ms=lambda r,key:r[key]["cumulative_ms"]
 audit=dict(items=len(records),answer_agreement=mean(r["one"]["answer"]==r["scheduled"]["answer"] for r in records),
            median_terminal_only_ms=median(ms(r,"one") for r in records),
            median_all_probes_ms=median(ms(r,"scheduled") for r in records),
            median_paired_ms_difference=median(ms(r,"scheduled")-ms(r,"one") for r in records),
            max_probability_delta=max(abs(a-b) for r in records for a,b in zip(r["one"]["prob"],r["scheduled"]["prob"])),
            warmup_questions=len(warm),same_context=True)
 (args.out.parent/"LLM_Paired_Probe_Timing.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
 print(json.dumps(audit,indent=2),flush=True)

if __name__=="__main__":main()
