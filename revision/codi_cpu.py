"""Author-checkpoint CODI GPT-2 CPU forward and a paired GSM8K prefix audit.

The evaluator uses the published six-thought setup and greedy EOS decoding,
with a separately documented FP32 CPU implementation and a local test slice.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F

from benchmarks import extract, read_json

SHA="fd223b14932b8b66605c2a688e7d7193058ff2b40b2c6f6c1547c227d06d8417"
PREFIX="codi.base_model.model."
# GPT-2 byte-BPE regex, written for the mostly English slice used here.
PATTERN=re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

class Tokenizer:
    def __init__(self,location):
        self.vocab=json.loads((location/"vocab.json").read_text(encoding="utf-8"))
        self.inverse={v:k for k,v in self.vocab.items()}
        visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
        code=visible.copy()
        for byte in range(256):
            if byte not in visible:
                visible.append(byte)
                code.append(256+sum(x>=256 for x in code))
        self.to_char=dict(zip(visible,map(chr,code)))
        self.to_byte={v:k for k,v in self.to_char.items()}
        self.merges={tuple(line.split()):n for n,line in enumerate(
            (location/"merges.txt").read_text(encoding="utf-8").splitlines()[1:]) if line.strip()}
        self.eos=self.vocab["<|endoftext|>"]

    @functools.lru_cache(maxsize=16000)
    def bpe(self,value):
        word=list(value)
        while len(word)>1:
            pairs=set(zip(word,word[1:]))
            pair=min(pairs,key=lambda p:self.merges.get(p,10**12))
            if pair not in self.merges: break
            buffer=[]
            i=0
            while i<len(word):
                if i+1<len(word) and (word[i],word[i+1])==pair:
                    buffer.append(word[i]+word[i+1]); i+=2
                else:
                    buffer.append(word[i]);i+=1
            word=buffer
        return word

    def encode(self,text):
        return [self.vocab[v] for token in PATTERN.findall(text)
                for v in self.bpe("".join(self.to_char[b] for b in token.encode("utf-8")))]

    def decode(self,ids):
        chars="".join(self.inverse[x] for x in ids if x in self.inverse and x!=self.eos)
        return bytes(self.to_byte[c] for c in chars).decode("utf-8",errors="replace")


class CODI:
    def __init__(self,checkpoint):
        with checkpoint.open("rb") as stream:
            sha=hashlib.sha256()
            for b in iter(lambda:stream.read(2**20),b""):sha.update(b)
        if sha.hexdigest()!=SHA:raise ValueError("Checkpoint mismatch with the published LFS SHA-256")
        raw=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.e,self.pos,self.out=[raw[PREFIX+n].float() for n in
             ("transformer.wte.weight","transformer.wpe.weight","lm_head.weight")]
        self.bot=len(self.e)-2; self.eot=len(self.e)-1
        assert self.bot==50258 and self.eot==50259 and self.e.shape[1]==768
        self.ln=[raw[PREFIX+"transformer.ln_f."+x].float() for x in ("weight","bias")]
        self.proj=[raw["prj."+x].float() for x in ("1.weight","1.bias","3.weight","3.bias","ln.weight","ln.bias")]
        self.layers=[]
        for i in range(12):
            prefix=PREFIX+f"transformer.h.{i}."
            def merged(key):
                a=raw[prefix+key+".lora_A.default.weight"].float()
                b=raw[prefix+key+".lora_B.default.weight"].float()
                w=raw[prefix+key+".base_layer.weight"].float()+.25*(a.T@b.T)
                bias=raw[prefix+key+".base_layer.bias"].float()
                return w,bias
            layer=[merged(name) for name in ("attn.c_attn","attn.c_proj","mlp.c_fc","mlp.c_proj")]
            layer.extend(tuple(raw[prefix+f"ln_{j}.{p}"].float() for p in ("weight","bias"))
                         for j in (1,2))
            self.layers.append(layer)

    def forward(self,inputs,state=None):
        length=inputs.shape[0]
        start=0 if state is None else state[0][0].shape[1]
        x=inputs+self.pos[start:start+length]
        next_state=[]
        mask=None if length==1 else torch.arange(start+length)[None,:]<=torch.arange(start,start+length)[:,None]
        for i,(wq,wa,wi,wo,ln1,ln2) in enumerate(self.layers):
            before=F.layer_norm(x,(768,),*ln1)
            q,k,v=(z.reshape(length,12,64).transpose(0,1) for z in (before@wq[0]+wq[1]).chunk(3,dim=-1))
            if state is not None:
                k=torch.cat((state[i][0],k),dim=1)
                v=torch.cat((state[i][1],v),dim=1)
            next_state.append((k,v))
            attention=F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(0,1).reshape(length,768)
            x=x+attention@wa[0]+wa[1]
            intermediate=F.layer_norm(x,(768,),*ln2)@wi[0]+wi[1]
            x=x+F.gelu(intermediate,approximate="tanh")@wo[0]+wo[1]
        return F.layer_norm(x,(768,),*self.ln),next_state

    def project(self,hidden):
        w1,b1,w2,b2,w3,b3=self.proj
        x=F.linear(F.gelu(F.linear(hidden,w1,b1)),w2,b2)
        return F.layer_norm(x,(768,),w3,b3)

    @torch.inference_mode()
    def rollout(self,record,tokenizer,cap):
        started=time.perf_counter_ns()
        prompt=tokenizer.encode(record["question"].strip().replace("  "," "))+[self.bot]
        h,state=self.forward(self.e[prompt])
        hidden=self.project(h[-1:])
        last_conf=None
        outputs=[]
        for depth in range(7):
            if depth:
                h,state=self.forward(hidden,state)
                hidden=self.project(h[-1:])
            trial_state=state
            token=self.e[self.eot:self.eot+1]
            decoded=[]; probs=[]
            for _ in range(cap):
                trial,trial_state=self.forward(token,trial_state)
                logits=(self.out[:-1]@trial[-1])
                p=logits.softmax(-1)
                idx=int(p.argmax())
                probs.append(float(p[idx]))
                if idx==tokenizer.eos:break
                decoded.append(idx)
                token=self.e[idx:idx+1]
            answer=tokenizer.decode(decoded)
            pred=extract(answer,record["dataset"])
            conf=probs[0]
            features=[conf,sum(probs)/len(probs),len(decoded)/cap,
                      1. if last_conf is None else abs(conf-last_conf),
                      float(hidden.norm()/768**.5),len(prompt)/384,1.]
            outputs.append(dict(depth=depth,answer=pred,text=answer,features=features,
                                hidden_sample=hidden[0,:128].tolist(),readout_tokens=len(probs),
                                cumulative_ms=(time.perf_counter_ns()-started)/1e6))
            last_conf=conf
        return dict(record,trajectory=outputs,prompt_tokens=len(prompt))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--benchmark-subset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--test-n",type=int,default=40)
    p.add_argument("--dataset",choices=("gsm8k","math500"),default="gsm8k")
    p.add_argument("--train-n",type=int,default=64)
    p.add_argument("--cap",type=int,default=20)
    args=p.parse_args()
    torch.set_num_threads(5)
    rows=[r for r in read_json(args.benchmark_subset) if r["dataset"]==args.dataset]
    model=CODI(args.checkpoint)
    tokenizer=Tokenizer(args.tokenizer)
    seen={(r["id"],r["split"]) for r in read_json(args.out)} if args.out.exists() else set()
    with args.out.open("a",encoding="utf-8",buffering=1) as file:
        for split,subset in (("train",[r for r in rows if r["split"]=="calibration"][:args.train_n]),
                             ("test",[r for r in rows if r["split"]=="test"][:args.test_n])):
            for record in subset:
                if (record["id"],split) in seen:continue
                scored=model.rollout(dict(record,split=split),tokenizer,args.cap)
                file.write(json.dumps(scored)+"\n")
                print(split,record["id"],record["gold"],[s["answer"] for s in scored["trajectory"]],flush=True)

if __name__=="__main__":main()

