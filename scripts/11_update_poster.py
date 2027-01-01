"""Swap sharp vector figures and revised text into the IRIS '27 poster PDF.

Usage: python scripts/11_update_poster.py <source_poster.pdf> <output.pdf>

Figures are drawn at 1:1 print size from results/, using the same inputs as
the paper figures (10_make_figures.py), so the values match the paper.
"""
import csv
import io
import json
import sys
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RES = Path(__file__).resolve().parents[1] / "results"
INK, GREEN, GOLD, GRID = "#23333b", "#086b5d", "#f4cd85", "#dfe6e3"
plt.rcParams.update({
    "font.family": "Segoe UI", "mathtext.fontset": "custom",
    "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic",
    "pdf.fonttype": 42, "font.size": 22, "text.color": INK,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.linewidth": 1.8,
    "xtick.color": INK, "ytick.color": INK, "hatch.linewidth": 2,
    "xtick.major.width": 1.8, "ytick.major.width": 1.8,
})

# Slots on the poster page, in points.
SLOTS = {
    "fig1": fitz.Rect(86, 1426, 1242, 1897),
    "fig2": fitz.Rect(86, 2285, 1242, 3076),
    "fig3": fitz.Rect(1350, 2200, 1980, 2625),
    "fig4": fitz.Rect(1350, 2806, 1980, 3200),
}


def canvas(slot):
    r = SLOTS[slot]
    return plt.figure(figsize=(r.width / 72, r.height / 72))


def place(fig, slot, x, y, w, h):
    """Axes from a top-left origin box in points."""
    r = SLOTS[slot]
    return fig.add_axes([x / r.width, 1 - (y + h) / r.height,
                         w / r.width, h / r.height])


def clean(ax, grid):
    ax.grid(axis=grid, color=GRID, linewidth=1.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def rows(name):
    with open(RES / name) as fh:
        return list(csv.DictReader(fh))


def fig1():
    fig = canvas("fig1")
    ax = place(fig, "fig1", 0, 0, 1156, 471)
    ax.set(xlim=(0, 1156), ylim=(471, 0))
    ax.axis("off")

    def box(x, y, w, h, text, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fill, edgecolor=INK,
                     boxstyle="round,pad=0,rounding_size=12", linewidth=2.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=24, linespacing=1.25)

    def arrow(*pts):
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=INK, linewidth=2.4)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                     mutation_scale=24, linewidth=2.4, color=INK,
                     shrinkA=0, shrinkB=0))

    box(3, 20, 265, 115, "NAIP aerial crop\n20 m, 60 cm GSD", "#a3d1c7")
    box(3, 175, 265, 115, "Mapillary street\n(pose filtered)", "#a3d1c7")
    box(3, 335, 265, 125, "pair geometry $c$:\ndistance, heading,\npano, recency", "#e2c592")
    box(340, 20, 180, 270, "frozen\nDINOv2\nViT-B/14\n\n(never\nfine-tuned)", "#e5eaf3")
    box(625, 20, 255, 115, "two-view head\n$f_{fused}([a; s])$", "#e4f1ea")
    box(625, 175, 255, 115, "aerial-only head\n$f_{aerial}([a; 0])$", "#e4f1ea")
    box(340, 335, 330, 125, "gate MLP\n$g = σ(h(c))$", "#e2c592")
    box(965, 75, 188, 160, "logits $z$\nover 10\nspecies", GOLD)
    arrow((268, 77), (340, 77))
    arrow((268, 232), (340, 232))
    arrow((520, 77), (625, 77))
    arrow((520, 232), (625, 232))
    ax.text(572, 50, "$a$, $s$", ha="center", va="center", fontsize=27)
    ax.text(572, 205, "$a$", ha="center", va="center", fontsize=27)
    arrow((880, 77), (922, 77), (922, 120), (965, 120))
    arrow((880, 232), (922, 232), (922, 190), (965, 190))
    arrow((268, 397), (340, 397))
    arrow((670, 397), (1059, 397), (1059, 235))
    ax.text(1076, 320, "$g$", va="center", fontsize=27)
    ax.text(865, 430, "$g$ → 0: aerial only", ha="center", va="center", fontsize=23)
    return fig


def fig2():
    d = json.load(open(RES / "mt_within_results.json"))
    e = next(x for x in d["results"] if x["model"] == "B_attn")
    c = np.array(e["confusion"], float)
    r = c / c.sum(1, keepdims=True) * 100
    f1 = [e["per_class"][k]["f1"] * 100 for k in d["labels"]]
    names = []
    for k in d["labels"]:
        parts = k.replace(" x ", " ").split()
        names.append(f"{parts[0][0].upper()}. {parts[1]}")

    fig = canvas("fig2")
    ax = place(fig, "fig2", 222, 42, 540, 540)
    ax.imshow(r, vmin=0, vmax=28, aspect="auto",
              cmap=LinearSegmentedColormap.from_list("p", ["#e9f5ee", "#5fa595", "#06463d"]))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{r[i, j]:.0f}", ha="center", va="center", fontsize=23,
                    weight="bold" if i == j else "normal",
                    color="white" if r[i, j] > 13.5 else INK)
    ax.set_xticks(range(10), names, rotation=90, style="italic")
    ax.set_yticks(range(10), names, style="italic")
    ax.set_xlabel("predicted species", fontsize=24)
    ax.set_ylabel("true species", fontsize=24)
    ax.set_title("(a) Row-normalized confusion (%)", fontsize=25, pad=9)

    ax = place(fig, "fig2", 830, 42, 290, 540)
    ax.barh(range(10), f1, height=0.68, color=GREEN)
    for i, v in enumerate(f1):
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=21)
    ax.axvline(10, color=GOLD, linestyle="--", linewidth=3)
    ax.set(ylim=(9.5, -0.5), xlim=(0, 32), xticks=[0, 10, 20, 30])
    ax.set_yticks([])
    ax.set_xlabel("per-species F1 (%)", fontsize=24)
    ax.set_title("(b) F1", fontsize=25, pad=9)
    clean(ax, "x")
    return fig


def fig3():
    fig = canvas("fig3")
    ax = place(fig, "fig3", 92, 12, 530, 300)
    for off, tag, lab, col, hatch in ((-.19, "within", "within city", GREEN, ""),
                                      (.19, "cross_DC", "cross city", GOLD, "/")):
        g = [float(x["gain_soft_vs_dropout"]) * 100
             for x in rows(f"matchaware_{tag}_quartile_table.csv")]
        ax.bar(np.arange(4) + off, g, .38, color=col, hatch=hatch,
               edgecolor=INK, linewidth=1.8, label=lab)
    ax.axhline(0, color=INK, linewidth=1.8)
    ax.set_xticks(range(4), ["Q1\nworst", "Q2", "Q3", "Q4\nbest"])
    ax.set(ylim=(-3.2, 5.8), yticks=[-2, 0, 2, 4])
    ax.set_xlabel("match-confidence quartile")
    ax.set_ylabel("SoftGate − baseline\n(accuracy, pp)")
    ax.legend(frameon=False, loc="upper left", fontsize=21, ncols=2,
              borderaxespad=0, columnspacing=1)
    clean(ax, "y")
    return fig


def fig4():
    fig = canvas("fig4")
    keys = [("matchaware", "baseline_dropout"), ("mt", "B_attn"),
            ("matchaware", "cross_attn")]
    for k, (tag, title) in enumerate((("within", "(a) within city"),
                                      ("cross_DC", "(b) cross city"))):
        q = {(x["script"], x["model"]): x for x in rows(f"quantification_{tag}.csv")}
        ax = place(fig, "fig4", 78 + k * 281, 72, 265, 240)
        for off, col, hatch, lab, f in ((-.19, "cc_mae", "", "classify and count", GREEN),
                                        (.19, "ac_mae", "/", "adjusted count", GOLD)):
            ax.bar(np.arange(3) + off, [float(q[m][col]) * 100 for m in keys], .38,
                   color=f, hatch=hatch, edgecolor=INK, linewidth=1.8, label=lab)
        ax.set_xticks(range(3), ["Dropout", "Attn\npool", "Cross\nAttn"], fontsize=20)
        ax.set(ylim=(0, 15), yticks=[0, 5, 10, 15])
        ax.set_title(title, fontsize=22, pad=6)
        clean(ax, "y")
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("per-species MAE (pp)", fontsize=21)
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncols=2,
                       loc="upper center", fontsize=21, borderaxespad=0)
    return fig


def main(src, out):
    doc = fitz.open(src)
    page = doc[0]
    text_boxes = [fitz.Rect(2000, 2205, 2506, 2550),
                  fitz.Rect(2000, 2815, 2506, 3095)]
    for r in [*SLOTS.values(), *text_boxes]:
        page.add_redact_annot(r, fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_REMOVE)

    for name, draw in (("fig1", fig1), ("fig2", fig2), ("fig3", fig3), ("fig4", fig4)):
        fig, buf = draw(), io.BytesIO()
        fig.savefig(buf, format="pdf")
        plt.close(fig)
        page.show_pdf_page(SLOTS[name], fitz.open("pdf", buf.getvalue()), 0)

    def write(lines, y, face, color):
        for line in lines:
            page.insert_text((2009, y), line, fontsize=31, color=color,
                             fontname=face, fontfile=f"C:/Windows/Fonts/{face}.ttf")
            y += 37.3
        return y

    y = write(["No. Gains did not rise", "with match confidence."], 2246, "segoeuib",
              (0.031, 0.42, 0.365))
    write(["Within cities, SoftGate gained", "about 2.5 percentage points",
           "in the two weakest quartiles", "and lost in the two strongest.",
           "In DC, it gained most in Q3", "and lost 2.7 points in Q1."],
          y + 24, "segoeui", (0.137, 0.2, 0.231))
    y = write(["Not yet. In DC, counts were", "worse than equal shares."], 2856, "segoeuib",
              (0.031, 0.42, 0.365))
    write(["Counting predicted labels gave", "1.0–2.0 points of error within",
           "cities but 4.7–8.6 in DC, where", "guessing equal shares gives 1.3.",
           "Forman correction amplified", "noise, yielding 9.2–10.3 points."],
          y + 24, "segoeui", (0.137, 0.2, 0.231))
    doc.subset_fonts()
    doc.save(out, garbage=4, deflate=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
