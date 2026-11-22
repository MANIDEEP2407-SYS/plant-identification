"""Render the paper figures from results/ into IRIS2027_submission/figures/.

Every number is read from the result JSON/CSV files, so the figures cannot
drift from the measurements. Output is 600 dpi greyscale PNG sized to the
Springer text width (12.2 cm), legible when printed in black and white.
"""

import json
import csv
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "IRIS2027_submission", "figures")
os.makedirs(OUT, exist_ok=True)

TEXT_W_IN = 12.2 / 2.54  # Springer text width

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.linewidth": 0.6,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
})


def load(tag):
    with open(os.path.join(RES, f"{tag}_results.json")) as fh:
        return json.load(fh)


def metrics(setting):
    """model -> (top1, lo, hi, p) merged across the three experiment scripts."""
    out = {}
    for script in ("matchaware", "mt", "combined"):
        d = load(f"{script}_{setting}")
        pv = (d.get("paired_bootstrap_pvalues_vs_baseline_dropout")
              or d.get("paired_bootstrap_pvalues_vs_C1") or {})
        for e in d["results"]:
            out.setdefault(e["model"], (
                e["top1"] * 100, e["top1_ci"][0] * 100, e["top1_ci"][1] * 100,
                pv.get(e["model"]),
            ))
    return out


# Display name -> result key, in the order the paper's tables use.
ROWS = [
    ("Aerial only", "baseline_aerial"),
    ("Street only", "baseline_street"),
    ("Concatenation", "baseline_concat"),
    ("Dropout baseline", "baseline_dropout"),
    ("SoftGate", "soft_gate"),
    ("HardGate", "hard_gate"),
    ("CrossAttn", "cross_attn"),
    ("Mean pool", "B_mean"),
    ("Attention pool", "B_attn"),
    ("Transformer", "B_txf"),
    ("Gate over pool", "Combined_softgate_temporal"),
]


# ---------------------------------------------------------------- figure 1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(TEXT_W_IN, 1.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, label, fill="white", fs=6.0):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2",
            linewidth=0.7, edgecolor="black", facecolor=fill))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=fs, linespacing=1.3)

    def arrow(pts, ls="-"):
        for (x1, y1), (x2, y2) in zip(pts, pts[1:-1]):
            ax.plot([x1, x2], [y1, y2], color="black", linewidth=0.7, ls=ls)
        ax.add_patch(FancyArrowPatch(
            pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=5.5,
            linewidth=0.7, color="black", linestyle=ls, shrinkA=0, shrinkB=0))

    # column 1: inputs
    box(0, 28, 23, 10, "NAIP aerial crop\n20 m, 60 cm GSD", fill="0.90")
    box(0, 15, 23, 10, "Mapillary street view\n(pose filtered)", fill="0.90")
    box(0, 1.5, 23, 9.5, "pair geometry $c$:\ndistance, heading,\npano, recency",
        fill="0.78")

    # column 2: frozen backbone
    box(30, 15, 15, 23, "frozen\nDINOv2\nViT-B/14\n\n(never\nfine-tuned)")
    arrow([(23, 33), (30, 31)])
    arrow([(23, 20), (30, 22)])

    # column 3: heads
    box(55, 28, 22, 10, "two-view head\n$f_{\\mathrm{fused}}([a;s])$")
    box(55, 15, 22, 10, "aerial-only head\n$f_{\\mathrm{aerial}}([a;0])$")
    arrow([(45, 31), (55, 33)])
    arrow([(45, 22), (55, 20)])
    ax.text(50, 35.2, "$a$", ha="center", va="center", fontsize=7)
    ax.text(50, 17.6, "$s$", ha="center", va="center", fontsize=7)

    # gate
    box(30, 1.5, 28, 9.5, "gate MLP:  $g=\\sigma(h(c))$", fill="0.78")
    arrow([(23, 6.25), (30, 6.25)])

    # mixing and output
    box(83, 21, 17, 11, "logits $z$\nover 10\nspecies")
    arrow([(77, 33), (80.5, 33), (80.5, 29), (83, 29)])
    arrow([(77, 20), (80.5, 20), (80.5, 24), (83, 24)])
    arrow([(58, 6.25), (80.5, 6.25), (80.5, 21)])
    ax.text(82.5, 13, "$g$", ha="left", va="center", fontsize=7)

    ax.text(68, 13.8, "$g\\!\\rightarrow\\!0$: aerial only",
            ha="center", va="center", fontsize=5.8, style="italic")

    fig.savefig(os.path.join(OUT, "fig1_pipeline.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_accuracy():
    within, cross = metrics("within"), metrics("cross_DC")
    names = [n for n, _ in ROWS]
    y = np.arange(len(ROWS))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, 2.5), sharey=True)
    for ax, data, title, chance in (
        (axes[0], within, "(a) within city ($n=799$)", 10.0),
        (axes[1], cross, "(b) cross city, test on DC ($n=1{,}804$)", 10.0),
    ):
        for yi, (_, key) in zip(y, ROWS):
            t, lo, hi, p = data[key]
            sig = p is not None and p < 0.05
            ax.errorbar(
                t, yi, xerr=[[t - lo], [hi - t]], fmt="o",
                markersize=3.4 if sig else 2.8,
                color="black",
                markerfacecolor="black" if sig else "white",
                markeredgewidth=0.7, elinewidth=0.7, capsize=1.6,
                capthick=0.7,
            )
        ax.axvline(chance, color="0.45", linestyle=(0, (3, 2)), linewidth=0.7)
        ax.text(chance, len(ROWS) - 0.15, " chance", fontsize=6.2,
                color="0.3", va="top", ha="left")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlabel("top-1 accuracy (%)")
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.grid(axis="x", linewidth=0.35, color="0.85")
        ax.set_axisbelow(True)
        ax.set_ylim(-0.8, len(ROWS) - 0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].set_xlim(8, 24)
    axes[1].set_xlim(8, 24)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(os.path.join(OUT, "fig2_accuracy.png"))
    plt.close(fig)


# ------------------------------------------------------- figure 2 (variant)
SHORT = ["A. rubrum", "G. biloba", "G. triacanthos", "L. indica",
         "L. styraciflua", "M. grandiflora", "P. acerifolia",
         "P. calleryana", "U. parvifolia", "Z. serrata"]


def fig_confusion():
    d = load("mt_within")
    e = [x for x in d["results"] if x["model"] == "B_attn"][0]
    C = np.array(e["confusion"], dtype=float)
    R = C / C.sum(axis=1, keepdims=True) * 100
    f1 = np.array([e["per_class"][k]["f1"] for k in d["labels"]]) * 100

    fig, axes = plt.subplots(
        1, 2, figsize=(TEXT_W_IN, 2.35),
        gridspec_kw={"width_ratios": [1.0, 0.34], "wspace": 0.04})

    ax = axes[0]
    im = ax.imshow(R, cmap="Greys", vmin=0, vmax=28)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(SHORT, rotation=90, fontsize=5.6)
    ax.set_yticklabels(SHORT, fontsize=5.6)
    ax.set_xlabel("predicted", fontsize=7)
    ax.set_ylabel("true species", fontsize=7)
    ax.set_title("(a) row-normalized confusion (%)", fontsize=7.5, pad=3)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center",
                    fontsize=4.6,
                    color="white" if R[i, j] > 16 else "black")
    for side in ax.spines.values():
        side.set_linewidth(0.6)

    ax = axes[1]
    y = np.arange(10)[::-1]
    ax.barh(y, f1, height=0.68, facecolor="0.45", edgecolor="black",
            linewidth=0.6)
    ax.axvline(100 / 10, color="0.45", linestyle=(0, (3, 2)), linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(-0.7, 9.7)
    ax.set_xlabel("per-species F1 (%)", fontsize=7)
    ax.set_title("(b) F1", fontsize=7.5, pad=3)
    ax.tick_params(labelsize=6)
    ax.grid(axis="x", linewidth=0.35, color="0.85")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.savefig(os.path.join(OUT, "fig2_confusion.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_quartiles():
    fig, ax = plt.subplots(figsize=(TEXT_W_IN * 0.62, 1.72))
    width = 0.38
    for off, setting, hatch, fc in (
        (-width / 2, "within", "", "0.35"),
        (+width / 2, "cross_DC", "///", "white"),
    ):
        path = os.path.join(RES, f"matchaware_{setting}_quartile_table.csv")
        rows = list(csv.DictReader(open(path)))
        q = np.array([int(r["quartile"]) for r in rows])
        gain = np.array([float(r["gain_soft_vs_dropout"]) for r in rows]) * 100
        ax.bar(q + off, gain, width, facecolor=fc, edgecolor="black",
               linewidth=0.7, hatch=hatch,
               label="within city" if setting == "within" else "cross city")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Q1\nworst", "Q2", "Q3", "Q4\nbest"])
    ax.set_xlabel("match-confidence quartile")
    ax.set_ylabel("SoftGate $-$ baseline\n(accuracy, pp)")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4)
    ax.grid(axis="y", linewidth=0.35, color="0.85")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(os.path.join(OUT, "fig3_quartiles.png"))
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def fig_quantification():
    def pick(setting, keys):
        path = os.path.join(RES, f"quantification_{setting}.csv")
        rows = {(r["script"], r["model"]): r for r in csv.DictReader(open(path))}
        return [(float(rows[k]["cc_mae"]) * 100, float(rows[k]["ac_mae"]) * 100)
                for k in keys]

    keys = [("matchaware", "baseline_dropout"), ("mt", "B_attn"),
            ("matchaware", "cross_attn")]
    labels = ["Dropout", "Attn pool", "CrossAttn"]

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN * 0.66, 1.78),
                             sharey=True)
    x = np.arange(len(labels))
    width = 0.36
    for ax, setting, title in ((axes[0], "within", "(a) within city"),
                               (axes[1], "cross_DC", "(b) cross city")):
        vals = pick(setting, keys)
        ax.bar(x - width / 2, [v[0] for v in vals], width, facecolor="0.35",
               edgecolor="black", linewidth=0.7, label="classify and count")
        ax.bar(x + width / 2, [v[1] for v in vals], width, facecolor="white",
               edgecolor="black", linewidth=0.7, hatch="///",
               label="adjusted count")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_title(title, fontsize=7.5, pad=2)
        ax.grid(axis="y", linewidth=0.35, color="0.85")
        ax.set_axisbelow(True)
        ax.set_ylim(0, 17.5)
        ax.set_yticks([0, 5, 10, 15])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("per-species MAE (pp)")
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.3,
                   fontsize=6.0, borderpad=0.1, labelspacing=0.25,
                   handletextpad=0.5)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(os.path.join(OUT, "fig4_quantification.png"))
    plt.close(fig)


# ------------------------------------------------- table data for the paper
def dump_tables():
    """Print the exact table rows so the .docx cannot drift from results/."""
    for setting, label in (("within", "TABLE 1 within"),
                           ("cross_DC", "TABLE 2 cross-city")):
        d = metrics(setting)
        print(f"===== {label} =====")
        for name, key in ROWS:
            t, lo, hi, p = d[key]
            ps = "--" if p is None else f"{p:.3f}"
            print(f'["{name}", "{t/100:.3f}", "[{lo/100:.3f}, {hi/100:.3f}]", '
                  f'"{p if p is not None else ""}"]  p={ps}')

    print("===== TABLE 3 quantification =====")
    keys = [("matchaware", "baseline_dropout"), ("mt", "B_attn"),
            ("matchaware", "cross_attn")]
    for setting in ("within", "cross_DC"):
        path = os.path.join(RES, f"quantification_{setting}.csv")
        rows = {(r["script"], r["model"]): r for r in csv.DictReader(open(path))}
        for k in keys:
            r = rows[k]
            print(f"{setting:<9}{k[1]:<20}CC={float(r['cc_mae'])*100:5.2f}  "
                  f"ACC={float(r['ac_mae'])*100:6.2f}")


if __name__ == "__main__":
    fig_pipeline()
    fig_accuracy()
    fig_confusion()
    fig_quartiles()
    fig_quantification()
    print("figures written to", OUT)
    for f in sorted(os.listdir(OUT)):
        print("  ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")
    print()
    dump_tables()
