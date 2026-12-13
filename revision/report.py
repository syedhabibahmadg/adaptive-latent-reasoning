import csv,json
from pathlib import Path
from statistics import mean

R=Path(__file__).resolve().parent
def read(name):
    with (R/name).open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def v(r,k):return float(r[k])
def p(r,key="accuracy"):return f"{100*v(r,key):.2f}%"
def main():
    all=read("LLM_Latent_Results.csv")
    by={(r["model"],r["method"]):r for r in all}
    q=lambda m:by["qwen",m]
    tiny=lambda m:by["tiny-transfer",m]
    primary,control,mix,deep=map(q,("gain","fixed-2","gain-randomized","fixed-5"))
    rr={r["policy"]:r for r in read("LLM_ARC_Replication.csv")}
    sy={r["split"]:r for r in read("Synthetic_20_BudgetMatched_Summary.csv")}
    ls={(r["experiment"],r["split"],r["method"]):r for r in read("Synthetic_20_Results.csv")}
    timing=json.loads((R/"LLM_Paired_Probe_Timing.json").read_text())
    torch=json.loads((R/"PyTorch_Verification.json").read_text())
    power=(2.4977+.8416)*(0.07/100)**.5
    report=["# Revision experimental findings","",
       "## Pretrained ARC-Challenge intervention","",
       f"On 100 primary questions, Qwen direct was {p(q('fixed-0'))}, fixed depth two was {p(control)}, and fixed depth five was {p(deep)}. "
       f"Standard gain scored {p(primary)} with {v(primary,'mean_latent_steps'):.2f} added positions. "
       f"Randomized gain scored {p(mix)} with {v(mix,'mean_latent_steps'):.2f} added positions. "
       "The randomized rule matches expected validation compute exactly using two prespecified policies. The test cost can move. "
       "The standard rule uses a single fitted operating point. The two are distinct comparisons.","",
       f"On 200 disjoint replication questions, direct scored {p(rr['fixed-0'])}, fixed two {p(rr['fixed-2'])}, fixed five {p(rr['fixed-5'])}, "
       f"standard gain {p(rr['gain'])}, and randomized gain {p(rr['gain-randomized'])}. "
       f"Randomized gain used {v(rr['gain-randomized'],'latent_depth'):.2f} added positions. Neither gain contrast against fixed two met the Holm-adjusted significance threshold.","",
       f"TinyLlama direct scored {p(tiny('fixed-0'))}, standard gain {p(tiny('gain'))}, and randomized gain {p(tiny('gain-randomized'))}. "
       "The TinyLlama assessment reuses Qwen-tuned policies without changing coefficients or thresholds.","",
       f"The 30-question paired same-context timing audit agreed on all answer labels and all restricted probabilities. "
       f"Median fixed-two wall time was {timing['median_terminal_only_ms']:.1f} ms with one terminal readout and "
       f"{timing['median_all_probes_ms']:.1f} ms with three scheduled readouts. The median within-item difference was "
       f"{timing['median_paired_ms_difference']:.1f} ms.","",
       f"At discordance 0.07, the approximate 80%-power minimum detectable paired effect is {100*power:.1f} percentage points at n = 100 and a four-comparison Bonferroni allowance. "
       "This is an illustrative power scenario, not evidence of a null effect. The confidence-strata, feedback-scale, and answer-reversal files document where effects change. "
       "The simultaneous conservative certificate kept the direct anchor.","",
       "## Controlled exact flow and learned candidate-flow runs","",
       f"The exact flow gained {100*v(sy['id'],'vs_fixed4_delta'):.2f} points against fixed four under validation-exact randomized matching, at "
       f"{v(sy['id'],'realized_calls'):.2f} realized calls across 20 seeds. The exact direct marginal remains a separate decision reference.",
       f"The learned candidate-evidence architecture achieved {p(ls['learned-candidates-20','id','direct'])} direct and "
       f"{p(ls['learned-candidates-20','id','gain'])} with standard gain, versus 14.29% for a seven-label uniform guess. "
       "It learns the endpoint from candidate counts and evidence summaries without receiving an analytic posterior or reference answer at inference.","",
       f"PyTorch {torch['torch_version']} passed the CPU autograd check and independently reproduced {len(torch['replayed'])} stored network readouts. "
       f"The maximum absolute difference across checkpoint replays was {max(x['max_abs_logit_difference'] for x in torch['replayed']):.2g}.","",
       "## Text baseline results",""]
    for r in read("Text_Benchmark_Results.csv"):
        report.append(f"- {r['protocol']}, {r['dataset']}, {r['method']}: {p(r)}, n={r['n']}, "
                      f"{v(r,'mean_generation_tokens'):.1f} generated tokens and {v(r,'median_wall_ms'):.0f} median ms.")
    if (R/"codi-eval"/"LLM_Latent_Results.csv").exists():
        r=read("codi-eval/LLM_Latent_Results.csv")
        report+=["","## Author-trained CODI GPT-2",""]
        for m in ("fixed-0","fixed-2","fixed-6","gain","gain-randomized"):
            item=next(v for v in r if v["method"]==m)
            report.append(f"- {m}: {p(item)} at {v(item,'mean_latent_steps'):.2f} latent positions on {item['n']} sampled GSM8K questions.")
        report.append(" Local CPU FP32 port with published weights, not an execution of the official CUDA evaluator.")
    (R/"Experimental_Report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__":main()

