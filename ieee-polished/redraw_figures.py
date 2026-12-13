"""Regenerate the IEEE figure PDFs from the archived revision data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("data", type=Path)
PARSER.add_argument("--font", type=Path, required=True, help="Times-compatible regular TrueType font")
PARSER.add_argument("--bold", type=Path, required=True, help="Matching bold TrueType font")
ARGS = PARSER.parse_args()
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont("Paper", ARGS.font))
pdfmetrics.registerFont(TTFont("PaperBold", ARGS.bold))

INK, GRID = "#222222", "#d7d7d7"
BLUE, ORANGE, GREEN, PURPLE, GRAY = "#005A8D", "#A33C13", "#087353", "#65418A", "#505050"


def rows(path):
    with (ARGS.data / path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class Figure:
    def __init__(self, name, width=252, height=158):
        self.width = width
        self.height = height
        self.pdf = Canvas(str(OUT / f"{name}.pdf"), pagesize=(width, height),
                          initialFontName="Paper", invariant=True)
        self.pdf.setTitle(name.replace("_", " "))

    def text(self, x, y, label, size=9, bold=False, align="left", color=INK):
        self.pdf.setFont("PaperBold" if bold else "Paper", size)
        self.pdf.setFillColor(color)
        draw = {"left": self.pdf.drawString, "center": self.pdf.drawCentredString,
                "right": self.pdf.drawRightString}[align]
        draw(x, y, str(label))

    def line(self, points, color=INK, width=0.8, dash=()):
        self.pdf.setStrokeColor(color)
        self.pdf.setLineWidth(width)
        self.pdf.setDash(list(dash))
        path = self.pdf.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        self.pdf.drawPath(path)
        self.pdf.setDash([])

    def marker(self, x, y, color, shape="circle", radius=2.3):
        self.pdf.setStrokeColor(color)
        self.pdf.setFillColor(color)
        self.pdf.setLineWidth(0.8)
        if shape in ("circle", "open"):
            self.pdf.circle(x, y, radius, stroke=1, fill=shape=="circle")
        elif shape == "square":
            self.pdf.rect(x-radius, y-radius, 2*radius, 2*radius, stroke=0, fill=1)
        else:
            points = [(x,y+radius),(x+radius,y),(x,y-radius),(x-radius,y)] if shape=="diamond" else [
                (x,y+radius),(x+radius,y-radius),(x-radius,y-radius)]
            path = self.pdf.beginPath()
            path.moveTo(*points[0])
            for point in points[1:]:
                path.lineTo(*point)
            path.close()
            self.pdf.drawPath(path, stroke=0, fill=1)

    def axes(self, xt, yt, xlabel, ylabel, xformat=str, yformat=str, left=37, headroom=20):
        right, bottom, top = self.width-12, 36, self.height-headroom
        def x(v):
            return left + (v-xt[0])/(xt[-1]-xt[0])*(right-left)
        def y(v):
            return bottom + (v-yt[0])/(yt[-1]-yt[0])*(top-bottom)
        for tick in yt:
            self.line([(left,y(tick)),(right,y(tick))], GRID, .45)
            self.text(left-5, y(tick)-3, yformat(tick), align="right")
        for tick in xt:
            self.line([(x(tick),bottom),(x(tick),bottom-3)], width=.6)
            self.text(x(tick),bottom-13,xformat(tick),align="center")
        self.line([(left,top),(left,bottom),(right,bottom)])
        self.text((left+right)/2, 9, xlabel, align="center")
        self.pdf.saveState()
        self.pdf.translate(9,(bottom+top)/2)
        self.pdf.rotate(90)
        self.text(0,0,ylabel,align="center")
        self.pdf.restoreState()
        return x, y

    def legend(self, entries, columns=2, y=None):
        y = self.height-10 if y is None else y
        for i, (label, color, shape, dash) in enumerate(entries):
            x = 13 + (i%columns)*(self.width-20)/columns
            row_y = y - 12*(i//columns)
            if dash is not None:
                self.line([(x,row_y+3),(x+14,row_y+3)], color,1.2,dash)
            self.marker(x+7,row_y+3,color,shape)
            self.text(x+19,row_y,label)

    def series(self, axes, points, color, shape, dash=()):
        x,y = axes
        coordinates = [(x(a), y(b)) for a,b in points]
        if dash is not None:
            self.line(coordinates,color,1.2,dash)
        for a,b in coordinates:
            self.marker(a,b,color,shape)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()


def prefix():
    styles = [("Qwen accuracy",BLUE,"circle",()),("Qwen confidence",BLUE,"open",(4,2)),
              ("TinyLlama accuracy",ORANGE,"square",()),("TinyLlama confidence",ORANGE,"diamond",(4,2))]
    f = Figure("native_prefix",height=176)
    axes = f.axes(range(6),range(0,101,20),"Added latent positions","Mean percentage",headroom=34)
    for i,(name,color,shape,dash) in enumerate(styles):
        data = rows("llm-calibration-qwen.csv" if i<2 else "llm-calibration-tiny-transfer.csv")
        metric = "accuracy" if i%2==0 else "mean_confidence"
        f.series(axes,[(int(r["depth"]),100*float(r[metric])) for r in data],color,shape,dash)
    f.legend(styles)
    f.save()


def reversals():
    f = Figure("native_reversals")
    data = rows("llm-reversals-qwen.csv")
    axes = f.axes(range(6),range(0,11,2),"Added latent positions","Number of questions")
    styles = [("Repair",BLUE,"circle",()),("Harm",ORANGE,"square",(4,2))]
    for key,(_,color,shape,dash) in zip(("repairs","harms"),styles):
        f.series(axes,[(int(r["depth"]),float(r[key])) for r in data],color,shape,dash)
    f.legend(styles)
    f.save()


def codi():
    f = Figure("codi_prefix",height=143)
    data = rows("codi-eval/llm-calibration-codi-gpt2.csv")
    axes = f.axes(range(len(data)),range(0,61,10),"Added latent positions","Exact accuracy (%)")
    f.series(axes,[(int(r["depth"]),100*float(r["accuracy"])) for r in data],BLUE,"circle")
    f.save()


def projection(name, coords, labels):
    f = Figure(name,height=149)
    ticks = [np.linspace(np.floor(a.min()),np.ceil(a.max()),5) for a in coords.T]
    axes = f.axes(*ticks,*labels,xformat=lambda x:f"{x:.1f}",yformat=lambda x:f"{x:.1f}")
    styles = [("Depth 0",GRAY,"open",None),("Depth 5",BLUE,"diamond",None)]
    for i,(_,color,shape,dash) in enumerate(styles):
        f.series(axes,coords[i::2],color,shape,dash)
    f.legend(styles)
    f.save()


def projections():
    data = [json.loads(line) for line in (ARGS.data/"qwen-latent-main.jsonl").read_text().splitlines()]
    test = [r for r in data if r["split"]=="test"][:40]
    z = np.array([r["trajectory"][d]["hidden_sample"] for r in test for d in (0,5)])
    z -= z.mean(0)
    _,s,v = np.linalg.svd(z,full_matrices=False)
    explained = 100*s*s/(s*s).sum()
    projection("native_pca",z@v[:2].T,
               (f"PC 1 ({explained[0]:.1f}% variance)",f"PC 2 ({explained[1]:.1f}% variance)"))
    data = rows("LLM_UMAP_Coordinates.csv")
    grouped = {(r["item"],int(r["exit"])):(float(r["umap1"]),float(r["umap2"])) for r in data}
    items = list(dict.fromkeys(r["item"] for r in data))
    coords = np.array([grouped[item,depth] for item in items for depth in (0,5)])
    projection("native_umap",coords,("UMAP 1 (arbitrary units)","UMAP 2 (arbitrary units)"))


def cost():
    f = Figure("native_cost",height=171)
    data = {r["method"]:r for r in rows("LLM_Latent_Results.csv") if r["model"]=="qwen"}
    styles = [("Fixed depth",GRAY,"open",(3,2)),("Standard gain",BLUE,"circle",None),
              ("Randomized gain",PURPLE,"diamond",None),("Confidence",GREEN,"square",None),
              ("Stability",ORANGE,"triangle",None)]
    axes = f.axes(range(6),range(60,85,5),"Mean added latent positions","Exact accuracy (%)",headroom=34)
    fixed = sorted((r for k,r in data.items() if k.startswith("fixed")),key=lambda r:float(r["mean_latent_steps"]))
    for records,(_,color,shape,dash) in zip([fixed,*([data[k]] for k in ("gain","gain-randomized","confidence","stability"))],styles):
        f.series(axes,[(float(r["mean_latent_steps"]),100*float(r["accuracy"])) for r in records],color,shape,dash)
    f.legend(styles,columns=3)
    f.save()


def benchmarks():
    f = Figure("text_benchmarks",height=171)
    data = rows("Text_Benchmark_Results.csv")
    tasks = ("gsm8k","math500","arc","planning")
    labels = ("GSM8K","MATH-500","ARC-C","Shortest path")
    x,y = f.axes(range(6),range(0,101,20),"Benchmark","Exact accuracy (%)",
                 xformat=lambda a:labels[a-1] if 1<=a<=4 else "")
    styles = [("Direct",BLUE,"circle",None),("Chain of thought",ORANGE,"square",None)]
    for i,task in enumerate(tasks,1):
        protocol = "expanded-math-equal-cap" if i<=2 else "matched-generation-cap"
        for method,shift,(_,color,shape,_) in zip(("direct","cot"),(-.16,.16),styles):
            r = next(r for r in data if (r["dataset"],r["method"],r["protocol"])==(task,method,protocol))
            score = 100*float(r["accuracy"])
            f.line([(x(i+shift),y(0)),(x(i+shift),y(score))],color,1)
            f.marker(x(i+shift),y(score),color,shape)
    f.legend(styles)
    f.save()


def architecture():
    f = Figure("native_architecture",width=510,height=123)
    def box(x,y,w,title,subtitle):
        f.pdf.setStrokeColor(INK)
        f.pdf.setLineWidth(.75)
        f.pdf.rect(x,y,w,33)
        f.text(x+w/2,y+19,title,10,bold=True,align="center")
        f.text(x+w/2,y+7,subtitle,8.5,align="center")

    def arrow(points,color=INK):
        f.line(points,color,1)
        x,y = points[-1]
        a,b = points[-2]
        dx,dy = x-a,y-b
        size = (dx*dx+dy*dy)**.5
        u,v = dx/size,dy/size
        f.line([(x-4*u+2*v,y-4*v-2*u),(x,y),(x-4*u-2*v,y-4*v+2*u)],color,1)

    box(2,75,78,"Prompt","Question and options")
    box(94,75,102,"Frozen transformer","Persistent KV cache")
    box(210,75,98,"Answer readout","Probe suffix, roll back")
    box(322,75,106,"Continuation controller","Estimate signed gain")
    box(442,75,66,"Stop","Emit answer")
    for a,b in ((80,94),(196,210),(308,322),(428,442)):
        arrow([(a,91.5),(b,91.5)])
    box(94,12,170,"Continuous latent feedback","RMS-scale hidden state and reinsert")
    arrow([(375,75),(375,28),(264,28)],BLUE)
    arrow([(145,45),(145,75)],BLUE)
    f.text(383,50,"Continue",9,color=BLUE)
    f.text(435,114,"Stop / max depth",8.5,align="center")
    f.save()


for draw in (prefix,reversals,codi,projections,cost,benchmarks,architecture):
    draw()
