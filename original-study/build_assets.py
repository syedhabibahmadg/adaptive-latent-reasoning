"""Build the literature matrix, bibliography, and manuscript data tables."""
import csv
import statistics as st
from pathlib import Path

from analyze import interval, exact_signflip

ROOT = Path(__file__).resolve().parent


def literature():
    author_updates = {
        "ladirl": "Kang, Haoqiang and Zhang, Yizhe and Kuang, Nikki Lijing and Ma, Yi-An and Qin, Lianhui",
        "halo": "Zhang, Micah",
        "pogp": "Salla, Rohit Kumar and Saravanan, Manoj and Stepputtis, Simon",
        "justintime": "Kohut, Zakhar and others",
    }
    full = {"ladir", "ladirl", "adaanchor"}
    primary = full | {"halo", "latstop", "appleadaptive", "cww", "pogp", "wustop", "justintime",
                      "coconut", "soft", "softprobe", "calm", "branchy", "solver", "lsm"}
    tex_bib = []
    matrix = ["""# Research gap analysis

## Search and screening record

Search date 13 December 2026 (Asia/Karachi). The search seeded with LaDiR and LaDi-RL, followed citation trails and used query families combining latent reasoning, latent diffusion, early exit, compute allocation, prefix value, and reasoning benchmarks. Consulted arXiv, ICLR proceedings and Apple Research directly. Domain-targeted discovery included Google Scholar, Semantic Scholar, IEEE Xplore, ACM Digital Library and university repositories. IEEE and university hits were inspected through indexed results. The direct OpenReview LaDiR PDF returned a browser verification challenge. The revised arXiv HTML and the ICLR proceedings supplied the paper text and venue confirmation. Google Scholar and Semantic Scholar did not furnish an independently exportable corpus for this review. ACM-directed results did not supply a distinct closest comparator.

The inclusion rule was relevance to intermediate representation, stopping, conditional diffusion, or paired evaluation, with an identifiable title and public locator. Exclusions included duplicate versions, blog-only claims, and off-topic hits. The retained set has 45 papers. This is a targeted literature mapping with multiple evidence levels, rather than an exhaustive systematic review with exportable database counts or independent double screening. “Citation trail” means publisher/preprint metadata or bibliographic references were screened for eligibility. Fine-grained claims are limited to accessible full texts or abstracts. The year identifies the cited version or venue year and may differ from first posting.

## Gap matrix

| Work | Year | Theme | Evidence | Implication for this study |
|---|---:|---|---|---|"""]
    for line in (ROOT/"literature.psv").read_text(encoding="utf-8-sig").splitlines():
        key, year, who, title, loc, theme, gap = line.split("|")
        who = author_updates.get(key, who)
        link = loc if loc.startswith("https://") else f"https://arxiv.org/abs/{loc}"
        level = "Methods" if key in full else "Primary abstract or excerpt" if key in primary else "Citation trail"
        matrix.append(f"| [{title}]({link}) | {year} | {theme} | {level} | {gap} |")
        entry = [f"@misc{{{key},", f"  title = {{{{{title}}}}},", f"  year = {{{year}}},"]
        if who:
            entry.append(f"  author = {{{who}}},")
        if not loc.startswith("https://"):
            entry.append(f"  eprint = {{{loc}}},")
        if key == "ladir":
            entry.append("  howpublished = {International Conference on Learning Representations},")
        entry.extend([f"  url = {{{link}}},", f"  note = {{\\url{{{link}}}}}", "}"])
        tex_bib.append("\n".join(entry))
    assert len(tex_bib) == 45, len(tex_bib)
    matrix.append("""
## Synthesis

- Expressive capacity and intermediate computation are separate. Explicit traces encode decisions as discrete tokens that can be audited. Continuous traces can preserve soft alternatives and support joint refinement, but hidden geometry need not correspond to multiple faithful reasoning branches.
- Convergence and correctness can diverge. Distribution-quality and text-commitment studies establish that mature-looking trajectories can still deliver a worse decision. Signed paired endpoint changes make that distinction observable.
- Compute comparability is an open measurement issue. A flow call, a recurrent layer application, and an autoregressive token are distinct units. Compare calls only within a common architecture, and pair them with real latency when possible.
- The controlled contribution is the exact-flow decision ceiling plus a matched-backbone diagnostic across clean and shifted generators. It does not establish priority for an adaptive architecture.
""")
    (ROOT/"Research_Gap_Analysis.md").write_text("\n".join(matrix), encoding="utf-8")
    (ROOT/"references.bib").write_text("\n\n".join(tex_bib)+"\n", encoding="utf-8")


def rows(file):
    with (ROOT/file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def close_table(path, lines):
    (ROOT/path).write_text("\n".join(lines)+"\n", encoding="ascii")


def tables():
    metrics = rows("Summary.csv")
    ordering = [("direct", "Direct marginal"), ("token-trace", "Greedy discrete trace"),
                ("fixed", "Fixed 4"), ("gain", "Continuation gain"),
                ("confidence", "Confidence"), ("stability", "Stability"),
                ("gain-no-motion", "Gain without motion")]
    for filename, data, learned in (("tables_main.tex", metrics, ""),
                                     ("tables_learned.tex", [], "learned"),
                                     ("tables_structured.tex", [], "learned_structured")):
        if learned:
            if not (ROOT/learned/"results.csv").exists():
                continue
            data = rows(f"{learned}/results.csv")
            if len(set(r["seed"] for r in data)) != 5:
                continue
        lines = [r"\begin{tabular}{lrrr}\toprule",
                 r"Method & In distribution & Path transfer & Noise shift \\ \midrule"]
        for method, label in ordering:
            if learned and method in ("token-trace", "gain-no-motion"):
                continue
            values = []
            for split in ("id", "cross", "ood"):
                if learned:
                    selected = [r for r in data if r["split"] == split and r["method"] == method
                                and int(r["target_steps"]) == (0 if method == "direct" else 4)]
                    accuracy = 100*st.mean(float(r["accuracy"]) for r in selected)
                    calls = st.mean(float(r["mean_steps"]) for r in selected)
                else:
                    target = 0 if method in ("direct", "token-trace") else 4
                    r = next(r for r in data if r["split"] == split and r["method"] == method
                             and int(r["target"]) == target)
                    accuracy, calls = 100*float(r["mean_accuracy"]), float(r["mean_steps"])
                values.append(f"{accuracy:.2f} / {calls:.2f}" if calls else f"{accuracy:.2f} / --")
            lines.append(" & ".join([label, *values])+r" \\")
        close_table(filename, lines+[r"\bottomrule\end{tabular}"])

    online = ROOT/"Online_Results.csv"
    if online.exists():
        data = rows(online.name)
        lines = [r"\begin{tabular}{lrrrr}\toprule",
                 r"Method & Pass@1 & Pass@4 & Distinct share & Median ($\mu$s) \\ \midrule"]
        for method, label in ordering:
            if method in ("token-trace", "gain-no-motion"):
                continue
            sub = [r for r in data if r["split"] == "id" and r["method"] == method]
            if len(sub) != 5:
                continue
            values = [100*st.mean(float(r[key]) for r in sub)
                      for key in ("pass1", "pass4", "distinct_answer_fraction")]
            latency = st.mean(float(r["median_us"]) for r in sub)
            lines.append(f"{label} & {values[0]:.1f} & {values[1]:.1f} & {values[2]:.1f} & {latency:.1f}"+r" \\")
        close_table("tables_online.tex", lines+[r"\bottomrule\end{tabular}"])


if __name__ == "__main__":
    literature()
    tables()
