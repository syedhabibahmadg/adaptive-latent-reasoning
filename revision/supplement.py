"""Render measured supplemental results and write a compact report."""
import csv
import json
from pathlib import Path
from statistics import mean

R=Path(__file__).resolve().parent
def read(p):
    with (R/p).open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def put(name,lines):
    (R/name).write_text("\n".join(lines)+"\n",encoding="utf-8")
def v(r,k):return float(r[k])
def percentage(r,k):return f"{100*v(r,k):.2f}\\%"

def main():
    if (R/"LLM_ARC_Replication.csv").exists():
        rr={r["policy"]:r for r in read("LLM_ARC_Replication.csv")}
        a,b,g,m=[rr[k] for k in ("fixed-0","fixed-2","gain","gain-randomized")]
        p=R/"LLM_Paired_Probe_Timing.json"
        x=json.loads((p if p.exists() else R/"LLM_Terminal_Probe_Audit.json").read_text())
        timing=("The comparison alternated readout order within a single warmed model context."
                if x.get("same_context") else
                "The two timings came from separate runs with different warm-up and concurrent workload states.")
        gpu=json.loads((R/"Resource_Audit.json").read_text())
        cb=gpu["buffer_allocations"].get("qwen-latent-main",{})
        put("replication_results.tex",[
            r"\paragraph{Disjoint replication slice.}",
            f"Using the frozen Qwen policy on another 200 ARC-Challenge questions, depth zero reached {percentage(a,'accuracy')} "
            f"and fixed depth two {percentage(b,'accuracy')}. Standard gain achieved {percentage(g,'accuracy')} at "
            f"{v(g,'latent_depth'):.2f} latent steps; randomized gain achieved {percentage(m,'accuracy')} at "
            f"{v(m,'latent_depth'):.2f}. Its contrast with fixed depth two was {100*v(m,'vs_fixed2'):.2f} points "
            f"(paired 95\\% interval {100*v(m,'ci_low'):.2f} to {100*v(m,'ci_high'):.2f}; "
            f"Holm-adjusted $p={v(m,'p_holm'):.3f}$). This slice was evaluated without retraining or selecting a new interpolation.",
            r"\paragraph{Cost audit.}",
            f"On {x['items']} of the primary items, fixed depth two with one answer readout agreed with the scheduled-probe "
            f"terminal answer on {100*x['answer_agreement']:.0f}\\% of items. It processed two continuous positions and "
            "one four-token suffix, compared with two positions and three suffixes in the scheduled-probe protocol. "
            f"The independently measured median wall times were {x['median_terminal_only_ms']:.0f} and "
            f"{x['median_all_probes_ms']:.0f} ms, respectively. "+timing,
            f"The runtime reported {cb.get('model_mib',0):.1f} MiB for the Vulkan model buffer, "
            f"{cb.get('KV_mib',0):.1f} MiB for the KV buffer and {cb.get('compute_mib',0):.1f} MiB for compute."
        ])
    if (R/"Synthetic_20_BudgetMatched_Summary.csv").exists():
        q=next(r for r in read("Synthetic_20_BudgetMatched_Summary.csv") if r["split"]=="id")
        put("synthetic_budget_results.tex",[
            f"The separate randomized matched policy in the exact-flow study achieved {percentage(q,'accuracy')} "
            f"at {v(q,'realized_calls'):.2f} evaluations per in-distribution test item, against the four-call comparator. "
            f"Its seed-paired contrast was {100*v(q,'vs_fixed4_delta'):.2f} points "
            f"(95\\% bootstrap interval {100*v(q,'ci_low'):.2f} to {100*v(q,'ci_high'):.2f}). "
            "This is an expectation over an independently selected policy per item, distinct from the standard policy row."
        ])
if __name__=="__main__":main()
