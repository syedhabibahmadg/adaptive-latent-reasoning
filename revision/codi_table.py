from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent
def render():
    path=ROOT/"codi-eval"/"LLM_Latent_Results.csv"
    with path.open(newline="") as f:
        rows={r["method"]:r for r in csv.DictReader(f)}
    comparator=rows["fixed-6"]; base=rows["fixed-0"]; gain=rows["gain"]; lottery=rows["gain-randomized"]
    as_pct=lambda r:100*float(r["accuracy"])
    as_cost=lambda r:float(r["mean_latent_steps"])
    outcomes=[
        r"\subsection{Author-trained CODI GPT-2 on GSM8K}",
        r"We also ran the published CODI GPT-2 checkpoint \citep{codi} after verifying the author's artifact SHA-256. A CPU PyTorch port of the authored forward computation uses the GPT-2 weights, merged LoRA adapters, trained latent projector, beginning/end-of-thought embeddings and greedy readout. The port uses FP32, the documented six-iteration configuration, and a 20-token answer cap. These diagnostic slices are not a full rerun of the authors' CUDA benchmark.",
        f"At depth zero CODI achieved {as_pct(base):.1f}\\%, and at the author-configured depth six it achieved {as_pct(comparator):.1f}\\% on {base['n']} GSM8K test questions. "
        f"Standard gain reached {as_pct(gain):.1f}\\% at {as_cost(gain):.2f} latent positions and randomized gain reached {as_pct(lottery):.1f}\\% at {as_cost(lottery):.2f}. "
        "This is a separate calibration on GSM8K training questions. Costs include trial answer decoding at visited prefixes and do not match the ARC restricted-choice readout.",
        r"\begin{table}[ht]\centering\small",
        r"\caption{Published CODI GPT-2 weights, CPU forward port. The paired reference for $p$-values is fixed depth two.}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Policy & Accuracy & Latent positions & Post-prompt pos. & Holm $p$ \\ \midrule",
    ]
    names=[("fixed-0","Direct"),("fixed-2","Fixed 2"),("fixed-6","Fixed 6"),("gain","Gain"),("gain-randomized","Gain, randomized"),
           ("confidence","Confidence"),("stability","Stability")]
    for key,label in names:
        r=rows[key]
        p=f"{float(r['p_holm']):.3f}" if r["p_holm"] else "--"
        outcomes.append(f"{label} & {as_pct(r):.1f}\\% & {as_cost(r):.2f} & {float(r['mean_model_positions_after_prompt']):.2f} & {p} "+r"\\")
    outcomes += [r"\bottomrule\end{tabular}\end{table}"]
    (ROOT/"codi_results.tex").write_text("\n".join(outcomes)+"\n",encoding="utf-8")

if __name__=="__main__":render()

