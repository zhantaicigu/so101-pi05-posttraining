"""Rebuild the nine figures from public summaries. Run with Matplotlib 3.10."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
NAVY, MUTED, GRID = "#112D42", "#4B6574", "#DCE6EB"
TEAL, BLUE, ORANGE, VIOLET = "#007A71", "#275DA7", "#B44D21", "#7654A5"
COLORS = [TEAL, VIOLET, BLUE, ORANGE]
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": NAVY,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "svg.hashsalt": "so101-pi05", "axes.axisbelow": True,
})


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


RUNS = table(EXP / "runs.csv")
TIMES = table(EXP / "timing.csv")


def figure(number, title, caption, height=4.5):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.045, 1-.36/height, f"{number:02d}", color=TEAL, weight="bold", size=16)
    fig.text(.094, 1-.36/height, title, weight="bold", size=18)
    fig.text(.045, .18/height, caption, color=MUTED, size=10)
    return fig


def export(fig, name, diagram=False):
    folder = ROOT / "assets" / ("diagrams" if diagram else "figures")
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(folder / (name + ".png"), dpi=180)
    svg = folder / (name + ".svg")
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def canvas(fig):
    ax = fig.add_axes([.045, .13, .91, .70])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, color, top, bottom):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.9",
                               ec="none", fc=color + "12"))
    ax.text(x+w/2, y+.61*h, top, ha="center", color=color, weight="bold", size=13)
    ax.text(x+w/2, y+.25*h, bottom, ha="center", color=NAVY, size=11)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6))


def system():
    f = figure(1, "From paired demonstrations to SO-101 control",
               "Training uses recorded demonstrations. The deployment loop refreshes its observations at each prediction.")
    a = canvas(f)
    for y, title, color, items in [
        (17, "TRAIN", TEAL, [("Record", "Top + wrist RGB"), ("Prepare", "Split by scene"),
                             ("Fine-tune", "OpenPI / JAX"), ("Export", "20k + statistics")]),
        (2, "DEPLOY", BLUE, [("Observe", "Images + state + text"), ("Predict", "50 × 6 targets"),
                            ("Schedule", "Prefetch + blend"), ("Execute", "Checks + feedback")])]:
        a.text(0, y+5, title, color=color, weight="bold", va="center")
        for i, (head, detail) in enumerate(items):
            x = 10 + i*23
            box(a, x, y, 20, 10, color, head, detail)
            if i:
                arrow(a, (x-3, y+5), (x, y+5))
    export(f, "system", True)


def composition():
    f = figure(2, "Which demonstrations were reused?",
               "346 manifest entries across four runs · 246 distinct data hashes · Dotted outlines mark the reused subsets.", 4.7)
    a = f.add_axes([.11, .16, .81, .68])
    a.set_xlim(0, 118)
    a.set_ylim(3.55, -.55)
    a.axis("off")
    cats = {"A": ("A", TEAL), "B": ("B", BLUE), "original_B": ("B", BLUE),
            "new_B": ("New B", VIOLET), "new_C": ("New C", ORANGE),
            "recaptured_A": ("Recollected A", "#006977"), "recaptured_B": ("Recollected B", "#4472AD")}
    for i, r in enumerate(RUNS):
        a.text(-2, i, r["model"], ha="right", va="center", weight="bold", size=13)
        rows = table(EXP / r["model"] / "sampling.csv")
        rows.sort(key=lambda t: t["source"] == "original_B")
        x = 0
        for row in rows:
            width = int(row["episodes_total"])
            label, color = cats[row["source"]]
            a.barh(i, width, left=x, height=.63, color=color, edgecolor="white")
            a.text(x+width/2, i, f"{label}  ·  {width}", color="white", ha="center", va="center", weight="bold")
            if row["source"] == "original_B" or (i == 3 and row["source"] == "recaptured_A"):
                a.barh(i, width+.6, left=x-.3, height=.72, color="none", edgecolor=NAVY, ls=":", lw=1.7)
            x += width
        a.text(x+1.5, i, str(x), weight="bold", va="center", size=12)
    export(f, "dataset")


def curves(validation):
    title = "Validation loss by run" if validation else "Training loss by run"
    note = ("Each dot marks the lowest recorded validation loss. The validation sets and normalization vary across runs."
            if validation else "Each point averages 100 consecutive optimizer updates. Vertical axis uses a log scale.")
    f = figure(4 if validation else 3, title, note, 6.8)
    axes = f.subplots(2, 2)
    f.subplots_adjust(left=.085, right=.965, bottom=.14, top=.835, wspace=.23, hspace=.56)
    for a, run, color in zip(axes.flat, RUNS, COLORS):
        m, pid = run["model"], run["public_id"]
        if validation:
            path = ROOT / "evaluation" / f"model_{pid}_validation.csv" if pid else EXP / m / "validation.csv"
        else:
            path = EXP / m / "loss.csv"
        x, y = zip(*(map(float, row.values()) for row in table(path)))
        a.plot(x, y, color=color, lw=1.7)
        if validation:
            idx = y.index(min(y))
            a.scatter(x[idx], y[idx], s=55, edgecolor="white", color=color, zorder=3)
            label = f"min {y[idx]:.4f} at {int(x[idx]):,} steps"
        else:
            a.set_yscale("log")
            a.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1, 2, 5)))
            a.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}"))
            a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            label = f"last 100 updates  ·  {y[-1]:.4f}"
        a.set_title(m, loc="left", color=color, weight="bold", size=13)
        a.set_title(label, loc="right", color=MUTED, size=10)
        a.set_xticks(range(0, 20001, 5000), ["0", "5k", "10k", "15k", "20k"])
        a.set_xlim(0, 20100)
        a.grid(axis="y", color=GRID)
        a.tick_params(labelsize=10, length=0, pad=5)
    f.text(.52, .072, "Optimizer updates", color=MUTED, ha="center")
    export(f, "validation" if validation else "training")


def pair(n, title, caption, series, name):
    f = figure(n, title, caption, 4.6)
    for i, (label, names, values, fmt, color) in enumerate(series):
        a = f.add_axes([.125+.47*i, .17, .345, .60])
        a.set_title(label, loc="left", weight="bold", color=NAVY, size=12, pad=10)
        a.barh(names, values, height=.55, color=color)
        a.set_xlim(0, max(values)*1.3)
        a.invert_yaxis()
        a.xaxis.set_visible(False)
        a.spines["bottom"].set_visible(False)
        a.tick_params(length=0, pad=7)
        for j, val in enumerate(values):
            a.text(val + max(values)*.025, j, fmt.format(val), va="center", weight="bold", color=color)
    export(f, name)


def metrics():
    hist = json.loads((ROOT / "evaluation/model_1_historical_offline_results.json").read_text())
    rows = hist["source_summary"]["offline_results"]
    labels = ["Base" if x["label"] == "base" else str(x["label"]//1000)+"k" for x in rows]
    pair(5, "M01   /   Offline action reconstruction",
         "Ten held-out trajectories · Lower is better for each metric · The gripper uses a separate unit.",
         [("Five-joint MAE  /  degrees", labels, [x["arm_MAE_degrees"] for x in rows], "{:.2f}", TEAL),
          ("Gripper MAE  /  percentage points", labels, [x["gripper_MAE_percentage_points"] for x in rows], "{:.2f}", BLUE)], "offline")
    names = [x["model"] for x in RUNS]
    pair(6, "Training cost   /   Single RTX PRO 5000",
         "One run per configuration · 20,000 FP32 updates each · Peak memory is the allocator peak reported in the run log.",
         [("Elapsed time  /  hours", names, [float(x["elapsed_hours"]) for x in RUNS], "{:.2f}", TEAL),
          ("Peak memory  /  GiB", names, [float(x["peak_gib"]) for x in RUNS], "{:.2f}", BLUE)], "cost")
    names = [x["model"]+" · "+x["step"][:-3]+"k" for x in TIMES]
    pair(8, "Control timing   /   Selected hardware sessions",
         "One session per row · Inference overlaps execution. Host wall time includes overhead and differs from GPU kernel time.",
         [("Control period P95  /  ms", names, [float(x["period_p95_ms"]) for x in TIMES], "{:.2f}", TEAL),
          ("Mean host inference  /  ms", names, [float(x["host_inference_mean_ms"]) for x in TIMES], "{:.2f}", BLUE)], "timing")


def chunks():
    f = figure(7, "Prefetch and blend   /   Scheduled actions",
               "Teal marks prefetch time. Blue marks the start of the next chunk. The timeline omits any wait at the boundary.", 4.4)
    a = canvas(f)
    for row, y in zip(TIMES[:2], [22, 8]):
        n, o = int(row["execute"]), int(row["overlap"])
        a.text(0, y, row["model"], weight="bold", size=14, va="center")
        for i in range(n+o):
            color = TEAL if i < n else BLUE
            a.bar(10+3.1*i, 4, bottom=y-2, width=2.86, color=GRID if i<n-o else color)
        for x, label, c in [(n-o, "Request next", TEAL), (n, "Activate", BLUE)]:
            pos = 8.45+3.1*x
            a.plot([pos,pos],[y-2.5,y+3],color=c)
            a.text(pos,y+3.8,label,ha="center",color=c,weight="bold",size=10)
        a.text(9,y-5.3,f"{n} executed steps   /   prefetch with {o} left   /   blend the first {o} new targets",color=MUTED)
    export(f, "chunks", True)


def cases():
    f = figure(9, "M04   /   Same instruction, different outcomes",
               "Two selected clips from one session · Evaluate the chosen object as well as the destination.", 4.1)
    a = canvas(f)
    for y, label, c, obj, outcome in [(17, "Clip A", TEAL, "Green cube", "Matches both"), (2, "Clip B", BLUE, "Blue cube", "Wrong object")]:
        a.text(0,y+5,label,weight="bold",va="center",size=12)
        box(a, 11, y, 24, 10, TEAL, "Instruction", "Green into pink")
        arrow(a, (35,y+5),(39,y+5))
        box(a, 39, y, 25, 10, c, obj, "Placed in pink cup")
        arrow(a, (64,y+5),(68,y+5))
        box(a,68,y,31,10,TEAL if label=="Clip A" else ORANGE,outcome,"Selected example")
    export(f, "selection", True)


if __name__ == "__main__":
    system()
    composition()
    curves(False)
    curves(True)
    metrics()
    chunks()
    cases()
