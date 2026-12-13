"""Render vector figures in SVG and PDF, then rasterize at 300 dpi."""
import csv
import html
import shutil
import statistics as st
import subprocess
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas

from analyze import read_trace

ROOT = Path(__file__).resolve().parent
DIR = ROOT/"figures"
INK, MUTED, GRID = "#152a3a", "#516779", "#dbe4eb"
BLUE, TEAL, ORANGE, GRAY, VIOLET = "#245e94", "#087e78", "#ba501f", "#6b7688", "#754c9a"
PALETTE = (BLUE, TEAL, ORANGE, GRAY, VIOLET, "#8a313a", "#5c7019")
WIDTH, HEIGHT = 560, 335


class Figure:
    def __init__(self, name, title, subtitle):
        self.name = name
        self.pdf = canvas.Canvas(str(DIR/f"{name}.pdf"), pagesize=(WIDTH, HEIGHT))
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">',
                    '<rect width="100%" height="100%" fill="white"/>']
        self.text(32, 30, title, size=18, bold=True)
        self.text(32, 48, subtitle, size=9, color=MUTED)

    def text(self, x, y, value, size=10, color=INK, anchor="start", bold=False):
        font = "Helvetica-Bold" if bold else "Helvetica"
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(color)
        drawer = {"start": self.pdf.drawString, "middle": self.pdf.drawCentredString,
                  "end": self.pdf.drawRightString}[anchor]
        drawer(x, HEIGHT-y, str(value))
        weight = 700 if bold else 400
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" '
                        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                        f'fill="{color}">{html.escape(str(value))}</text>')

    def line(self, a, b, color=GRID, width=1):
        x, y = a
        xx, yy = b
        self.pdf.setStrokeColor(color)
        self.pdf.setLineWidth(width)
        self.pdf.line(x, HEIGHT-y, xx, HEIGHT-yy)
        self.svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" '
                        f'stroke="{color}" stroke-width="{width}"/>')

    def point(self, x, y, color, radius=3.5):
        self.pdf.setFillColor(color)
        self.pdf.circle(x, HEIGHT-y, radius, stroke=0, fill=1)
        self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def box(self, x, y, width, height, color):
        self.pdf.setFillColor(color)
        self.pdf.rect(x, HEIGHT-y-height, width, height, fill=1, stroke=0)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')

    def finish(self):
        self.pdf.showPage()
        self.pdf.save()
        (DIR/f"{self.name}.svg").write_text("\n".join(self.svg+["</svg>"]), encoding="utf-8")
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile",
                        str(DIR/f"{self.name}.pdf"), str(DIR/self.name)], check=True)


def axes(fig, xs, ys, xlabel, ylabel, xformat=str, yformat=str, bounds=None):
    left, right, top, bottom = bounds or (72, 532, 84, 265)
    x = lambda a: left+(a-xs[0])/(xs[-1]-xs[0])*(right-left)
    y = lambda a: bottom-(a-ys[0])/(ys[-1]-ys[0])*(bottom-top)
    for t in ys:
        fig.line((left, y(t)), (right, y(t)))
        fig.text(left-8, y(t)+3, yformat(t), anchor="end", size=9)
    for t in xs:
        fig.text(x(t), bottom+15, xformat(t), anchor="middle", size=9)
    fig.text(left, top-9, ylabel, size=9, bold=True)
    fig.text((left+right)/2, bottom+32, xlabel, size=9, anchor="middle")
    return x, y


def series(fig, xs, ys, pairs, color, radius=3.5, connect=True):
    points = [(xs(a), ys(b)) for a, b in pairs]
    if connect:
        for a, b in zip(points, points[1:]):
            fig.line(a, b, color, 1.7)
    for a, b in points:
        fig.point(a, b, color, radius)


def legend(fig, entries, y=320):
    x = 33
    for label, color in entries:
        fig.point(x, y-3, color, 3)
        fig.text(x+8, y, label, size=9)
        x += 19 + 4.9*len(label)


def rows(name):
    with name.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tradeoff(data):
    fig = Figure("accuracy_cost", "Accuracy versus denoising cost",
                 "Controlled modular-path task  |  In distribution  |  Means over five seeds")
    x, y = axes(fig, list(range(9)), list(range(45, 71, 5)), "Mean flow evaluations per item",
                "Exact endpoint accuracy (%)")
    entries = [("Fixed", "fixed", GRAY), ("Continuation gain", "gain", TEAL),
               ("Confidence", "confidence", BLUE), ("Stability", "stability", ORANGE)]
    for _, method, color in entries:
        selected = [r for r in data if r["split"] == "id" and r["method"] == method]
        pairs = [(float(r["mean_steps"]), 100*float(r["mean_accuracy"])) for r in selected]
        series(fig, x, y, pairs, color)
    baseline = 100*float(next(r["mean_accuracy"] for r in data if r["split"] == "id" and r["method"] == "direct"))
    fig.line((x(0), y(baseline)), (x(8), y(baseline)), VIOLET, 1)
    legend(fig, [(n, c) for n, _, c in entries]+[("Direct reference", VIOLET)])
    fig.finish()


def comparison(data):
    fig = Figure("benchmark", "Endpoint accuracy across distribution shifts",
                 "Four-call validation target  |  Error bars are seed-level 95% t intervals")
    x, y = axes(fig, [0, 1, 2, 3, 4], [30, 40, 50, 60, 70], "Test condition",
                "Exact endpoint accuracy (%)", xformat=lambda k: {1:"In distribution", 2:"Path transfer", 3:"Noise shift"}.get(k, ""))
    options = [("direct", VIOLET), ("fixed", GRAY), ("gain", TEAL), ("confidence", BLUE), ("stability", ORANGE)]
    for i, split in enumerate(("id", "cross", "ood"), 1):
        for j, (method, color) in enumerate(options):
            r = next(r for r in data if r["split"] == split and r["method"] == method
                     and int(r["target"]) == (0 if method == "direct" else 4))
            cx = x(i+(j-2)*.105)
            low, high = [y(100*float(r[k])) for k in ("t95_lo", "t95_hi")]
            fig.line((cx, low), (cx, high), color, 1.4)
            fig.line((cx-3, low), (cx+3, low), color)
            fig.line((cx-3, high), (cx+3, high), color)
            fig.point(cx, y(100*float(r["mean_accuracy"])), color, 4)
    legend(fig, [(method.capitalize(), color) for method, color in options])
    fig.finish()


def convergence(records):
    fig = Figure("convergence", "Denoising confidence increases as accuracy falls",
                 "3,000 in-distribution test items  |  Same stochastic trajectories at each exit")
    x, y = axes(fig, list(range(1, 9)), [40, 50, 60, 70, 80, 90, 100],
                "Flow evaluation index", "Percentage (%)")
    for kind, color in (("Top answer probability", ORANGE), ("Endpoint accuracy", TEAL)):
        vals = []
        for k in range(8):
            vals.append(100 * st.mean(
                r["trajectory"][k]["features"][0] if kind.startswith("Top") else
                r["trajectory"][k]["answer"] == r["answer"] for r in records))
        series(fig, x, y, zip(range(1, 9), vals), color)
    legend(fig, [("Top answer probability", ORANGE), ("Endpoint accuracy", TEAL)])
    fig.finish()


def pca(records):
    sample = records[:120]
    pairs = np.array([r["trajectory"][k]["latent"] for r in sample for k in (0, 7)])
    centered = pairs-pairs.mean(axis=0)
    _, sig, vectors = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vectors[:2].T
    explained = 100*sig**2/(sig**2).sum()
    limit = int(np.ceil(np.abs(projected).max()/2))*2
    ticks = list(range(-limit, limit+1, 2))
    fig = Figure("latent_pca", "Latent states before and late in denoising",
                 "Pooled PCA fit to paired exit 1 and exit 8 vectors  |  120 in-distribution items")
    x, y = axes(fig, ticks, ticks, f"PC1 ({explained[0]:.1f}% variance)", f"PC2 ({explained[1]:.1f}% variance)")
    for k, color in ((0, GRAY), (1, TEAL)):
        series(fig, x, y, projected[k::2], color, 2, False)
    legend(fig, [("Exit 1", GRAY), ("Exit 8", TEAL)])
    fig.finish()

    fig = Figure("trajectories", "Four example trajectories in latent space",
                 "First four seed-11 test items  |  Projected with the pooled PCA basis")
    x, y = axes(fig, ticks, ticks, f"PC1 ({explained[0]:.1f}% variance)", f"PC2 ({explained[1]:.1f}% variance)")
    for i, record in enumerate(sample[:4]):
        latent = np.array([s["latent"] for s in record["trajectory"]])
        projected_path = (latent-pairs.mean(axis=0)) @ vectors[:2].T
        series(fig, x, y, projected_path, PALETTE[i], 2.5)
        final_x, final_y = projected_path[-1]
        fig.point(x(final_x), y(final_y), PALETTE[i], 5)
    legend(fig, [(f"Item {i+1}", PALETTE[i]) for i in range(4)]+[("Large dot marks exit 8", INK)])
    fig.finish()


def ablation():
    raw = rows(ROOT/"Experimental_Results.csv")
    fig = Figure("ablation", "Continuation policy sensitivity and ablation",
                 "In-distribution test  |  Four-call validation target  |  Five-seed means")
    x, y = axes(fig, [3, 4, 5, 6, 7], [55, 57, 59, 61, 63, 65], "Realized mean flow evaluations",
                "Exact endpoint accuracy (%)")
    options = [("Full, ridge 2", "gain", "lambda=", TEAL),
               ("No motion", "gain-no-motion", "lambda=", BLUE),
               ("Ridge 0.2", "gain", "ridge=0.2,", ORANGE),
               ("Ridge 20", "gain", "ridge=20.0,", VIOLET)]
    entries = []
    for label, method, setting, color in options:
        data = [r for r in raw if r["split"] == "id" and r["target_steps"] == "4"
                and r["method"] == method and r["setting"].startswith(setting)]
        assert len(data) == 5
        entries.append((label, color))
        series(fig, x, y, [(st.mean(float(r["mean_steps"]) for r in data),
                            100*st.mean(float(r["accuracy"]) for r in data))], color, 5)
    legend(fig, entries)
    fig.finish()


def failures():
    raw = rows(ROOT/"Failure_Transitions.csv")
    fig = Figure("failure_transitions", "Extra steps can repair or damage a correct decision",
                 "In-distribution test  |  Relative to the direct endpoint decision  |  3,000 items")
    names = ["Fixed", "Gain", "Confidence", "Stability"]
    x, y = axes(fig, [0, 1, 2, 3, 4, 5], [0, 5, 10, 15, 20, 25, 30], "Four-call validation target",
                "Share of all test items (%)", xformat=lambda k: names[k-1] if 1 <= k <=4 else "")
    for i, method in enumerate(names, 1):
        sub = [r for r in raw if r["split"] == "id" and r["method"] == method.lower()]
        for delta, key, color in ((-.14, "wrong_right", TEAL), (.14, "right_wrong", ORANGE)):
            rate = sum(int(r[key]) for r in sub)/30
            fig.box(x(i+delta)-8, y(rate), 16, y(0)-y(rate), color)
    legend(fig, [("Recovered error", TEAL), ("Lost correct answer", ORANGE)])
    fig.finish()


def architecture():
    fig = Figure("architecture", "Continuation control over a conditional path flow",
                 "One continuous trajectory per draw  |  The terminal decision decodes the endpoint only")
    for x, labels, color in [(35, ("Observed increments", "and noisy evidence"), "#eaf1f8"),
                             (212, ("Conditional flow", "posterior + Euler step"), "#eaf1f8"),
                             (389, ("Continuation score", "student ridge policy"), "#e7f3ee")]:
        fig.box(x, 99, 137, 64, color)
        fig.text(x+68.5, 124, labels[0], anchor="middle", bold=True)
        fig.text(x+68.5, 142, labels[1], anchor="middle", size=9)
    for x in (172, 349):
        fig.line((x+3, 131), (x+37, 131), MUTED)
        fig.text(x+33, 134, ">", color=MUTED)
    fig.box(389, 213, 137, 45, "#f2edf8")
    fig.text(457.5, 239, "Return endpoint", anchor="middle", bold=True)
    fig.line((458, 164), (458, 211), MUTED)
    fig.text(468, 196, "Stop or cap", size=9, color=MUTED)
    fig.line((389, 154), (371, 154), TEAL)
    fig.line((371, 154), (371, 194), TEAL)
    fig.line((371, 194), (280, 194), TEAL)
    fig.line((280, 194), (280, 163), TEAL)
    fig.text(292, 210, "Continue", size=9, color=TEAL)
    fig.text(34, 295, "Offline: fit the controller on labeled full-rollout gains. Online: score only the current prefix.",
             size=10, color=MUTED)
    fig.finish()


def learned_loss():
    path = ROOT/"learned"
    files = sorted(path.glob("loss-*.csv"))
    if len(files) != 5 or not all(len(rows(file)) >= 10 for file in files):
        return
    logs = [rows(file) for file in files]
    updates = [int(r["update"]) for r in logs[0]]
    if any([int(r["update"]) for r in run] != updates for run in logs):
        return
    fig = Figure("training_loss", "Learned flow training and validation losses",
                 "Five CPU seeds  |  Training logs are sampled minibatches at each reported update")
    ys = [0, .5, 1, 1.5, 2, 2.5]
    xs = sorted(set([0, updates[-1], *range(150, updates[-1], 150)]))
    x, y = axes(fig, xs, ys, "Training update", "Loss (objective units)")
    entries = [("train_flow", "Train flow MSE", GRAY),
               ("validation_flow", "Validation flow MSE", BLUE),
               ("train_exit_ce", "Train exit CE", ORANGE),
               ("validation_exit_ce", "Validation exit CE", TEAL)]
    for key, _, color in entries:
        series(fig, x, y, zip(updates, [st.mean(float(run[i][key]) for run in logs)
                                      for i in range(len(updates))]), color, 2)
    legend(fig, [(label, color) for _, label, color in entries])
    fig.finish()


def umap_projection():
    data = rows(ROOT/"UMAP_Coordinates.csv")
    fig = Figure("latent_umap", "UMAP of paired early and late latent states",
                 "120 held-out seed-11 items  |  Euclidean UMAP  |  Neighbors 15, minimum distance 0.2")
    aligned = [[float(r[k]) for r in data] for k in ("umap1", "umap2")]
    ticks = [np.linspace(np.floor(min(a)), np.ceil(max(a)), 5) for a in aligned]
    x, y = axes(fig, *ticks, "UMAP coordinate 1 (arbitrary units)", "UMAP coordinate 2 (arbitrary units)",
                xformat=lambda t: f"{t:.1f}", yformat=lambda t: f"{t:.1f}")
    for exit_index, color in ((1, GRAY), (8, TEAL)):
        points = [(float(r["umap1"]), float(r["umap2"])) for r in data if int(r["exit"]) == exit_index]
        series(fig, x, y, points, color, 2.3, False)
    legend(fig, [("Exit 1", GRAY), ("Exit 8", TEAL)])
    fig.finish()


def scaling():
    data = rows(ROOT/"Scaling_Results.csv")
    fig = Figure("scaling", "Exact path enumeration scales exponentially",
                 "CPU microbenchmark  |  Eight flow calls per item  |  80 timing trials per depth")
    x, y = axes(fig, list(range(1, 9)), [1, 2, 3, 4, 5], "Path length (stages)",
                "Median wall time (log10 microseconds)",
                yformat=lambda v: f"10^{v}")
    pairs = []
    for depth in range(1, 9):
        elapsed = st.median(float(r["elapsed_us"]) for r in data if int(r["depth"]) == depth)
        pairs.append((depth, float(np.log10(elapsed))))
    series(fig, x, y, pairs, BLUE)
    fig.finish()


if __name__ == "__main__":
    if not shutil.which("pdftoppm"):
        raise SystemExit("pdftoppm is required to render PNG copies")
    DIR.mkdir(exist_ok=True)
    summary = rows(ROOT/"Summary.csv")
    traces = [row for seed in (11, 29, 47, 83, 101) for row in read_trace(seed)
              if row["split"] == "id"]
    tradeoff(summary)
    comparison(summary)
    convergence(traces)
    pca(traces)
    ablation()
    failures()
    architecture()
    learned_loss()
    scaling()
    umap_projection()
