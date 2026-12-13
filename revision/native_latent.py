"""Local, frozen LLM continuous-state intervention using llama.cpp b12973.

The feedback runs in the original transformer KV cache. It is not a
trained CODI/LaDiR checkpoint or a diffusion solver.
"""
import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import statistics
import time

I=C.c_int32; U=C.c_uint32; F=C.c_float; B=C.c_bool; P=C.c_void_p
IP=C.POINTER(I); FP=C.POINTER(F)


class ModelParams(C.Structure):
    _fields_=[(n,P) for n in ("devices","tensor_buft_overrides")]+[
        (n,I) for n in ("n_gpu_layers","split_mode","load_mode","lazy_mode","main_gpu")]+[
        (n,P) for n in ("tensor_split","progress_callback","progress_callback_user_data","kv_overrides")]+[
        (n,B) for n in ("vocab_only","check_tensors","use_extra_bufts","no_host","no_alloc","load_mtp")]


class ContextParams(C.Structure):
    _fields_=[(n,U) for n in ("n_ctx","n_batch","n_ubatch","n_seq_max","n_rs_seq","n_outputs_max",
                            "n_outputs_max_per_seq")]+[
        (n,I) for n in ("n_threads","n_threads_batch","ctx_type","rope_scaling_type","pooling_type",
                       "attention_type","flash_attn_type")]+[
        (n,F) for n in ("rope_freq_base","rope_freq_scale","yarn_ext_factor","yarn_attn_factor",
                       "yarn_beta_fast","yarn_beta_slow")]+[
        ("yarn_orig_ctx",U),("cb_eval",P),("cb_eval_user_data",P),("type_k",I),("type_v",I),
        ("moe_cache_size",C.c_size_t),("moe_cache_cpu_share",F),("abort_callback",P),("abort_callback_data",P)]+[
        (n,B) for n in ("embeddings","offload_kqv","no_perf","op_offload","swa_full","kv_unified")]+[
        ("samplers",P),("n_samplers",C.c_size_t),("ctx_other",P)]


class Batch(C.Structure):
    _fields_=[("n_tokens",I),("token",IP),("embd",FP),("pos",IP),("n_seq_id",IP),
              ("seq_id",C.POINTER(IP)),("logits",C.POINTER(C.c_int8))]


class Engine:
    def __init__(self, runtime, weights, layers=0, threads=5):
        self.dll_dir=os.add_dll_directory(str(runtime.resolve()))
        self.ll=C.CDLL(str(runtime.resolve()/"libllama.dll"))
        self.gg=C.CDLL(str(runtime.resolve()/"ggml.dll"))
        self.gg.ggml_backend_load_all_from_path.argtypes=[C.c_char_p]
        self.gg.ggml_backend_load_all_from_path(os.fsencode(runtime.resolve()))
        def bind(name, result, *args):
            fn=getattr(self.ll,"llama_"+name)
            fn.restype=result; fn.argtypes=list(args)
            setattr(self,name,fn)
        bind("backend_init",None); self.backend_init()
        bind("model_default_params",ModelParams)
        bind("context_default_params",ContextParams)
        bind("model_load_from_file",P,C.c_char_p,ModelParams)
        bind("init_from_model",P,P,ContextParams)
        bind("model_get_vocab",P,P)
        bind("model_n_embd_inp",I,P)
        bind("model_n_embd_out",I,P)
        bind("vocab_n_tokens",I,P)
        bind("tokenize",I,P,C.c_char_p,I,IP,I,B,B)
        bind("get_memory",P,P)
        bind("memory_clear",None,P,B)
        bind("memory_seq_rm",B,P,I,I,I)
        bind("decode",I,P,Batch)
        bind("get_embeddings_ith",FP,P,I)
        bind("get_logits_ith",FP,P,I)
        bind("free",None,P)
        bind("model_free",None,P)
        params=self.model_default_params()
        params.n_gpu_layers=layers
        self.model=self.model_load_from_file(os.fsencode(weights.resolve()),params)
        if not self.model: raise RuntimeError("Model load failed")
        ctx=self.context_default_params()
        ctx.n_ctx=1024; ctx.n_batch=384; ctx.n_ubatch=384
        ctx.n_threads=threads; ctx.n_threads_batch=threads
        ctx.pooling_type=0; ctx.embeddings=True
        self.ctx=self.init_from_model(self.model,ctx)
        if not self.ctx: raise RuntimeError("Context initialization failed")
        self.memory=self.get_memory(self.ctx)
        self.vocab=self.model_get_vocab(self.model)
        self.width=self.model_n_embd_inp(self.model)
        if self.width!=self.model_n_embd_out(self.model):
            raise ValueError("Input/output state dimensions differ")

    def tokens(self,text,add=False):
        raw=text.encode()
        output=(I*(len(raw)+16))()
        n=self.tokenize(self.vocab,raw,len(raw),output,len(output),add,True)
        if n<=0: raise ValueError(text)
        return list(output[:n])

    def submit(self,position,tokens=None,vector=None):
        if (tokens is None)==(vector is None): raise ValueError("Choose one input representation")
        n=len(tokens) if tokens is not None else 1
        token=(I*n)(*tokens) if tokens is not None else None
        emb=(F*self.width)(*vector) if vector is not None else None
        positions=(I*n)(*range(position,position+n))
        counts=(I*n)(*([1]*n))
        seq=(I*1)(0)
        seq_ids=(IP*n)(*([C.cast(seq,IP)]*n))
        flags=(C.c_int8*n)(*([0]*(n-1)+[1]))
        rc=self.decode(self.ctx,Batch(n,token,emb,positions,counts,seq_ids,flags))
        if rc!=0: raise RuntimeError(f"llama_decode returned {rc} at {position}")
        return self.get_logits_ith(self.ctx,-1), self.get_embeddings_ith(self.ctx,-1)

    def shutdown(self):
        self.free(self.ctx)
        self.model_free(self.model)


def prob(scores):
    peak=max(scores)
    weights=[math.exp(s-peak) for s in scores]
    total=sum(weights)
    return [v/total for v in weights]


def row_arc(row,split):
    row=row.get("row",row)
    original=row["choices"]["label"]
    labels=list("ABCDE"[:len(original)])
    if len(labels)!=len(original): raise ValueError("Too many ARC choices")
    gold=labels[original.index(row["answerKey"])]
    prompt=row["question"]+"\n"+"\n".join(f"{a}. {b}" for a,b in zip(labels,row["choices"]["text"]))
    return {"id":row["id"],"question":prompt,"labels":labels,"gold":gold,"split":split}


def rollout(engine,row,max_depth,feedback_scale,kind,terminal_only=False):
    engine.memory_clear(engine.memory,False)
    options=row["labels"]
    # Qwen's native template with an explicitly closed empty thinking region.
    if kind=="qwen":
        prefix=("<|im_start|>user\n"+row["question"]+"\nChoose the best option."
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    else:
        prefix="<|user|>\n"+row["question"]+"\nChoose the best option.</s>\n<|assistant|>\n"
    suffix=engine.tokens("\nFinal answer:")
    if kind=="tiny":
        contextual=[engine.tokens("\nFinal answer: "+a) for a in options]
        if any(ids[:len(suffix)]!=suffix for ids in contextual): raise RuntimeError("Option continuation retokenizes the suffix")
        label_tokens=[ids[len(suffix):] for ids in contextual]
    else:
        label_tokens=[engine.tokens(" "+a) for a in options]
    if any(len(ids)!=1 for ids in label_tokens): raise RuntimeError("Option label is not one token")
    prompt=engine.tokens(prefix,add=True)
    if len(prompt)>370: raise RuntimeError("Prompt longer than preset batch")
    start=time.perf_counter_ns()
    _, embedding=engine.submit(0,tokens=prompt)
    if not embedding: raise RuntimeError("No hidden embedding returned from the pretrained model")
    hidden=list(embedding[:engine.width])
    anchor=list(hidden)
    prefixes=[]; last=None; previous=None
    for depth in range(max_depth+1):
        position=len(prompt)+depth
        if depth:
            length=math.sqrt(sum(x*x for x in hidden)/len(hidden))
            feedback=[feedback_scale*x/max(length,1e-8) for x in hidden]
            _, embedding=engine.submit(position-1,vector=feedback)
            hidden=list(embedding[:engine.width])
        if terminal_only and depth<max_depth: continue
        logits,_=engine.submit(position,tokens=suffix)
        if not logits: raise RuntimeError("No option logits")
        p=prob([logits[t[0]] for t in label_tokens])
        if not engine.memory_seq_rm(engine.memory,0,position,-1):
            raise RuntimeError("Could not roll back answer-probe suffix")
        relation=0 if previous is None else sum(a*b for a,b in zip(hidden,previous))/(math.sqrt(sum(a*a for a in hidden)*sum(b*b for b in previous))+1e-8)
        order=sorted(p,reverse=True)
        features=[order[0],order[0]-order[1],-sum(a*math.log(a) for a in p if a>0),
                  1.0 if last is None else sum(abs(a-b) for a,b in zip(p,last)),
                  relation,len(prompt)/300,len(options)/5]
        prefixes.append({"depth":depth,"answer":options[p.index(max(p))],"prob":p,"features":features,
                         "cumulative_ms":(time.perf_counter_ns()-start)/1e6,
                         "hidden_sample":hidden[:128],"readout_tokens":len(suffix)})
        previous=list(hidden); last=p
    return dict(row,prompt_tokens=len(prompt),trajectory=prefixes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--arc-train",type=Path,required=True)
    p.add_argument("--arc-test",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--skip-train",action="store_true")
    p.add_argument("--terminal-only",action="store_true")
    p.add_argument("--depth",type=int,default=5)
    p.add_argument("--layers",type=int,default=0)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--scale",type=float,default=.15)
    p.add_argument("--kind",choices=("qwen","tiny"),default="qwen")
    args=p.parse_args()
    engine=Engine(args.runtime,args.weights,args.layers,args.threads)
    seen=set()
    if args.out.exists():
        seen={(r["split"],r["id"]) for r in map(json.loads,args.out.read_text().splitlines())}
    try:
        with args.out.open("a",encoding="utf-8",buffering=1) as out:
            for split,path in (("train",args.arc_train),("test",args.arc_test)):
                if split=="train" and args.skip_train: continue
                rows=json.loads(path.read_text(encoding="utf-8"))["rows"][:args.limit]
                for raw in rows:
                    r=row_arc(raw,split)
                    if (split,r["id"]) in seen: continue
                    x=rollout(engine,r,args.depth,args.scale,args.kind,args.terminal_only)
                    out.write(json.dumps(x)+"\n")
                    print(split,r["id"],r["gold"],"".join(d["answer"] for d in x["trajectory"]),
                          round(x["trajectory"][-1]["cumulative_ms"]),flush=True)
    finally:
        engine.shutdown()

if __name__=="__main__":
    main()




