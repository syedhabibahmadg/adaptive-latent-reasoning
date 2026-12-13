"""Generate manuscript tables and publication plots from measured outputs."""
import csv
import json
from pathlib import Path
import statistics as st
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import figures as f

f.DIR=ROOT/"figures"
f.DIR.mkdir(exist_ok=True)
methods={"fixed-0":"Direct","fixed-2":"Fixed 2","fixed-5":"Fixed 5",
         "gain":"Gain","gain-randomized":"Gain, randomized","confidence":"Confidence",
         "stability":"Stability","certified-or-anchor":"Certified or anchor",
         "gain-no-motion":"Gain without motion","gain-confidence-only":"Gain, confidence only"}
def read(name):
    with (ROOT/name).open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))
def save(name,lines):
    (ROOT/name).write_text("\n".join(lines)+"\n",encoding="utf-8")
def value(row,k):
    return float(row[k])
def pct(row,k="accuracy"):
    return f"{100*value(row,k):.1f}\\%"

def tables():
    text=read("Text_Benchmark_Results.csv")
    chosen=("matched-generation-cap" if sum(r["protocol"]=="matched-generation-cap" for r in text)==8
            else "short-variable-cap")
    out=[r"\begin{table}[ht]\centering\small",r"\caption{Local Qwen3 open-generation results. Accuracy is exact scored output; timing is per-item median wall time. Equal token caps do not imply equal realized compute.}",r"\begin{tabular}{lrrrrr}\toprule",
         r"Task & Pairs & Direct & CoT & Direct tok. & CoT tok. \\ \midrule"]
    labels={"gsm8k":"GSM8K","math500":"MATH-500","arc":"ARC-Challenge","planning":"Shortest path"}
    for key,label in labels.items():
        expanded=[r for r in text if r["protocol"]=="expanded-math-equal-cap" and r["dataset"]==key]
        protocol="expanded-math-equal-cap" if len(expanded)==2 and all(int(r["n"])==60 for r in expanded) else chosen
        a,b=[next(r for r in text if r["protocol"]==protocol and r["dataset"]==key and r["method"]==method)
             for method in ("direct","cot")]
        out.append(f"{label} & {a['n']} & {pct(a)} & {pct(b)} & {value(a,'mean_generation_tokens'):.1f} & {value(b,'mean_generation_tokens'):.1f} "+r"\\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    save("text_table.tex",out)

    n=read("LLM_Latent_Results.csv")
    q={r["method"]:r for r in n if r["model"]=="qwen"}
    tiny={r["method"]:r for r in n if r["model"]=="tiny-transfer"}
    out=[r"\begin{table}[ht]\centering\small",r"\caption{ARC-Challenge under continuous feedback. Columns report option accuracy, mean added latent positions, and online cumulative prefix time. TinyLlama reuses the fitted Qwen policy.}",
         r"\begin{tabular}{lrrrr}\toprule",
         r"Policy & Qwen acc. & Qwen depth & Qwen ms & Tiny acc. \\ \midrule"]
    for k in ("fixed-0","fixed-2","fixed-5","gain","gain-randomized","confidence","stability",
              "gain-no-motion","gain-confidence-only","certified-or-anchor"):
        r=q[k]
        tr=pct(tiny[k]) if k in tiny else "--"
        out.append(f"{methods[k]} & {pct(r)} & {value(r,'mean_latent_steps'):.2f} & {value(r,'mean_probed_ms'):.0f} & {tr} "+r"\\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    save("native_table.tex",out)
    d,g,m,a,b=[q[k] for k in ("fixed-0","gain","gain-randomized","fixed-2","fixed-5")]
    abs_line=(f"On the {d['n']}-question Qwen ARC slice, the standard controller reached {pct(g)} at "
              f"{value(g,'mean_latent_steps'):.2f} added continuous positions and the randomized budget-matched "
              f"controller reached {pct(m)} at {value(m,'mean_latent_steps'):.2f}. Direct depth zero reached {pct(d)}.")
    save("abstract_numbers.tex",[abs_line])
    ci=lambda r:f"{100*value(r,'ci_low'):.2f} to {100*value(r,'ci_high'):.2f}"
    p=lambda r:f"{value(r,'p_holm'):.3f}"
    rtext=[f"Depth zero reached {pct(d)} and fixed depths two and five reached {pct(a)} and {pct(b)}.",
           f"Relative to fixed depth two, standard gain changed accuracy by {100*value(g,'vs_fixed2_delta'):.2f} percentage points "
           f"(95\\% paired bootstrap interval {ci(g)}; Holm-adjusted $p={p(g)}$). ",
           f"The randomized gain mixture changed accuracy by {100*value(m,'vs_fixed2_delta'):.2f} points "
           f"(interval {ci(m)}; adjusted $p={p(m)}$). Its mean test depth was {value(m,'mean_latent_steps'):.2f}, "
           f"with mean modeled post-prompt positions {value(m,'mean_model_positions_after_prompt'):.2f}.",
           f"The corresponding standard controller spent {value(g,'mean_model_positions_after_prompt'):.2f} post-prompt positions on average. "]
    if tiny:
        rtext.append(f"On TinyLlama, depth zero achieved {pct(tiny['fixed-0'])}, standard gain {pct(tiny['gain'])}, "
                     f"and randomized gain {pct(tiny['gain-randomized'])}.")
    save("native_results.tex",rtext)

    stt=read("Synthetic_20_Results.csv")
    out=[r"\begin{table}[ht]\centering\small",r"\caption{Twenty independent seeds. Entries show mean accuracy at the nominal four-step setting, except the separate direct readout.}",
         r"\begin{tabular}{llrrr}\toprule",
         r"Model & Policy & IID & Path transfer & Noise shift \\ \midrule"]
    names={"analytic-20":"Exact flow","learned-candidates-20":"Learned flow"}
    for tag,label in names.items():
        for method in ("direct","fixed","gain"):
            rr=[next(r for r in stt if r["experiment"]==tag and r["split"]==split and r["method"]==method)
                for split in ("id","cross","ood")]
            out.append(f"{label} & {('Fixed 4' if method=='fixed' else method.title())} & "+ " & ".join(pct(r) for r in rr)+r" \\")
    out += [r"\bottomrule\end{tabular}\end{table}"]
    save("synthetic_table.tex",out)
    learn=[r for r in stt if r["experiment"]=="learned-candidates-20" and r["split"]=="id"]
    ld=next(r for r in learn if r["method"]=="direct")
    lg=next(r for r in learn if r["method"]=="gain")
    stext=f"The candidate-evidence model achieved {pct(ld)} in-distribution from the direct head and {pct(lg)} from standard gain. The seven-way random accuracy is 14.29\\%."
    save("synthetic_results.tex",[stext])

def prefix():
    q=read("llm-calibration-qwen.csv")
    t=read("llm-calibration-tiny-transfer.csv") if (ROOT/"llm-calibration-tiny-transfer.csv").exists() else []
    fig=f.Figure("native_prefix","Continuous feedback can change decision quality",
                 "ARC-Challenge, held-out test slice  |  Fixed prefix and label readout")
    x,y=f.axes(fig,list(range(len(q))),list(range(0,101,20)),"Added continuous positions","Mean percentage")
    for label,rows,key,col in [("Qwen accuracy",q,"accuracy",f.TEAL),
                               ("Qwen confidence",q,"mean_confidence",f.ORANGE),
                               ("Tiny accuracy",t,"accuracy",f.BLUE),
                               ("Tiny confidence",t,"mean_confidence",f.GRAY)]:
        if rows:f.series(fig,x,y,[(int(r["depth"]),100*float(r[key])) for r in rows],col)
    f.legend(fig,[("Qwen accuracy",f.TEAL),("Qwen confidence",f.ORANGE),
                  ("Tiny accuracy",f.BLUE),("Tiny confidence",f.GRAY)][:4 if t else 2])
    fig.finish()

def reversals():
    rr=read("llm-reversals-qwen.csv")
    peak=max(10,5*int(np.ceil(max(max(int(float(r[k])) for k in ("repairs","harms")) for r in rr)/5)))
    fig=f.Figure("native_reversals","Answer repairs and harms relative to depth zero",
                 "Qwen3-1.7B | paired ARC-Challenge test questions")
    x,y=f.axes(fig,list(range(len(rr))),list(range(0,peak+1,5)),"Added continuous positions","Number of questions")
    for key,col in (("repairs",f.TEAL),("harms",f.ORANGE)):
        f.series(fig,x,y,[(int(r["depth"]),int(float(r[key]))) for r in rr],col)
    f.legend(fig,[("Wrong to right",f.TEAL),("Right to wrong",f.ORANGE)])
    fig.finish()

def pca():
    rows=[json.loads(x) for x in (ROOT/"qwen-latent-main.jsonl").read_text().splitlines()]
    rr=[r for r in rows if r["split"]=="test"][:40]
    zs=np.array([r["trajectory"][d]["hidden_sample"] for r in rr for d in (0,5)])
    z=zs-zs.mean(0)
    _,s,v=np.linalg.svd(z,full_matrices=False)
    xyz=z@v[:2].T
    fraction=100*s*s/(s*s).sum()
    ticks=[np.linspace(np.floor(a.min()),np.ceil(a.max()),5) for a in xyz.T]
    fig=f.Figure("native_pca","Early and late Qwen hidden outputs",
                 "Pooled PCA on a logged 128-coordinate subset   |   40 held-out ARC-Challenge questions")
    xx,yy=f.axes(fig,*ticks,f"PC 1 ({fraction[0]:.1f}% explained)",f"PC 2 ({fraction[1]:.1f}% explained)",
                 xformat=lambda k:f"{k:.1f}",yformat=lambda k:f"{k:.1f}")
    for i,color in ((0,f.GRAY),(1,f.TEAL)):
        f.series(fig,xx,yy,xyz[i::2],color,3,False)
    f.legend(fig,[("Depth zero",f.GRAY),("Depth five",f.TEAL)])
    fig.finish()

def umap():
    points=read("LLM_UMAP_Coordinates.csv")
    fig=f.Figure("native_umap","UMAP of pretrained Qwen hidden outputs",
                 "Tracked 128-coordinate subset  |  40 held-out ARC questions")
    xy=[[float(r[key]) for r in points] for key in ("umap1","umap2")]
    ticks=[np.linspace(np.floor(min(a)),np.ceil(max(a)),5) for a in xy]
    x,y=f.axes(fig,*ticks,"UMAP 1 (arbitrary units)","UMAP 2 (arbitrary units)",
               xformat=lambda a:f"{a:.1f}",yformat=lambda a:f"{a:.1f}")
    for depth,col in ((0,f.GRAY),(5,f.TEAL)):
        coords=[(float(r["umap1"]),float(r["umap2"])) for r in points if int(r["exit"])==depth]
        f.series(fig,x,y,coords,col,2.8,False)
    f.legend(fig,[("Depth zero",f.GRAY),("Depth five",f.TEAL)])
    fig.finish()

def text_chart():
    table=read("Text_Benchmark_Results.csv")
    matched=[r for r in table if r["protocol"]=="matched-generation-cap"]
    choice=matched if len(matched)==8 and all(int(r["n"])==24 for r in matched) else [
        r for r in table if r["protocol"]=="short-variable-cap"]
    if choice is matched:
        expanded=[r for r in table if r["protocol"]=="expanded-math-equal-cap" and int(r["n"])==60]
        complete={k for k in ("gsm8k","math500") if sum(r["dataset"]==k for r in expanded)==2}
        choice=[r for r in matched if r["dataset"] not in complete]+[r for r in expanded if r["dataset"] in complete]
    subtitle=("Qwen3, equal generation cap  |  Per-dataset sample sizes in the manuscript" if matched
              else "Qwen3, short variable caps  |  40 questions per dataset")
    fig=f.Figure("text_benchmarks","Direct and chain-of-thought text decoding",subtitle)
    labels=["GSM8K","MATH-500","ARC-Challenge","Shortest path"]
    x,y=f.axes(fig,[0,1,2,3,4,5],[0,20,40,60,80,100],"Held-out task","Exact scored accuracy (%)",
               xformat=lambda a: labels[a-1] if 1<=a<=4 else "")
    for i,dataset in enumerate(("gsm8k","math500","arc","planning"),1):
        for name,col,shift in (("direct",f.BLUE,-.15),("cot",f.ORANGE,.15)):
            point=next(r for r in choice if r["dataset"]==dataset and r["method"]==name)
            p=100*float(point["accuracy"])
            if p:
                fig.box(x(i+shift)-9,y(p),18,y(0)-y(p),col)
            else:
                fig.point(x(i+shift),y(0),col,2.5)
    f.legend(fig,[("Direct",f.BLUE),("Chain of thought",f.ORANGE)])
    fig.finish()


def native_cost():
    data=[r for r in read("LLM_Latent_Results.csv") if r["model"]=="qwen"]
    vmax=max(80, int(np.ceil(max(100*value(r,"accuracy") for r in data)/5))*5)
    vmin=min(60, int(np.floor(min(100*value(r,"accuracy") for r in data)/5))*5)
    fig=f.Figure("native_cost", "Pretrained Qwen accuracy versus achieved compute",
                 "100 ARC-Challenge test items  |  Same forward and probe schedule")
    x,y=f.axes(fig,[0,1,2,3,4,5],list(range(vmin,vmax+1,5)),
               "Mean added continuous positions per question","Exact accuracy (%)")
    fixed=[r for r in data if r["method"].startswith("fixed")]
    f.series(fig,x,y,[(value(r,"mean_latent_steps"),100*value(r,"accuracy")) for r in fixed],f.GRAY)
    keys={"gain":("Standard gain",f.TEAL),"gain-randomized":("Randomized gain",f.VIOLET),
          "confidence":("Confidence",f.BLUE),"stability":("Stability",f.ORANGE)}
    for key,(_,col) in keys.items():
        r=next(r for r in data if r["method"]==key)
        fig.point(x(value(r,"mean_latent_steps")),y(100*value(r,"accuracy")),col,5)
    f.legend(fig,[("Fixed depth",f.GRAY),*keys.values()])
    fig.finish()


def codi_prefix():
    data=read("codi-eval/llm-calibration-codi-gpt2.csv")
    fig=f.Figure("codi_prefix","Early trained latent computation improves GSM8K accuracy",
                 "Author CODI GPT-2 weights  |  Local CPU port  |  40 held-out questions")
    x,y=f.axes(fig,list(range(len(data))),[0,10,20,30,40,50,60],
               "Continuous decoded positions","Exact endpoint accuracy (%)")
    values=[(int(r["depth"]),100*value(r,"accuracy")) for r in data]
    f.series(fig,x,y,values,f.TEAL)
    fig.finish()


def architecture():
    fig=f.Figure("native_architecture","Decision control over a frozen transformer",
                 "An option readout probes each prefix, then rolls back temporary cache entries")
    steps=[(32,("Question + options","Shared prompt"),"#eaf1f8"),
           (208,("Frozen transformer","Persistent KV state"),"#eaf1f8"),
           (384,("Signed gain policy","Continue or answer"),"#e7f3ee")]
    for x,labels,col in steps:
        fig.box(x,100,145,60,col)
        fig.text(x+72.5,124,labels[0],size=10,bold=True,anchor="middle")
        fig.text(x+72.5,143,labels[1],size=9,anchor="middle")
    for x in (177,353):
        fig.line((x,129),(x+28,129),f.MUTED)
        fig.text(x+23,132,">",color=f.MUTED)
    fig.box(209,212,145,48,"#f2edf8")
    fig.text(281,233,"RMS-scaled hidden state",bold=True,anchor="middle")
    fig.text(281,247,"Next continuous position",size=9,anchor="middle")
    fig.line((457,160),(457,235),f.TEAL)
    fig.line((457,235),(354,235),f.TEAL)
    fig.line((282,213),(282,160),f.TEAL)
    fig.text(382,226,"Continue",size=9,color=f.TEAL)
    fig.text(34,294,"Offline: paired correct/incorrect outcomes supervise the gain model. The LLM remains frozen.",size=9)
    fig.finish()

if __name__=="__main__":
    tables()
    prefix()
    reversals()
    pca()
    architecture()
    text_chart()
    native_cost()
    codi_prefix()
    if (ROOT/'LLM_UMAP_Coordinates.csv').exists(): umap()


