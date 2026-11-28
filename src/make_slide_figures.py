"""Bigger, simpler versions of the paper figures for the video slides (figures/slide_*.pdf).

Same data and colours as the paper; larger text so it stays readable in a screen recording.
Run:  .venv/bin/python src/make_slide_figures.py
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from common import FIGURES, RESULTS  # noqa: E402
from make_paper_figures import (COLORS, CORE, INK, INK2, MARKERS, ORDER, QUAD, SHORT,  # noqa: E402
                                line_kw, pct, style)

FS = 13


def n_axis(ax, sizes, labelled=(10, 20, 50, 100, 200, 400, 800)):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) if n in labelled else "" for n in sizes])
    ax.set_xlabel("Training notes (log scale)", fontsize=FS)


def big(ax):
    style(ax)
    ax.tick_params(labelsize=FS - 2)


def kw(m):
    k = line_kw(m)
    k.update(lw=k["lw"] * 1.5, ms=k["ms"] * 1.5)
    return k


def curves(s, methods, name, ylim=(0.04, 35)):
    fig, ax = plt.subplots(figsize=(8, 4.3))
    sizes = sorted(s.n_train.unique())
    for m in methods:
        g = s[s.method == m].sort_values("n_train")
        g = g[g["mean"] > 0]
        ax.errorbar(g.n_train, 100 * g["mean"], yerr=200 * g.se, capsize=2.5, elinewidth=1,
                    label=SHORT[m], **kw(m))
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.text(10.5, 1.08, "1% error", fontsize=FS - 3, color=INK2, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    n_axis(ax, sizes)
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylabel("Error on held-out notes (log)", fontsize=FS)
    ax.legend(frameon=False, fontsize=FS - 2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    big(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)


def specimen(s, g, nb):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    sizes = sorted(set(g.n_train) & set(nb.n_train))
    for m in CORE:
        r = s[(s.method == m) & s.n_train.isin(sizes)].sort_values("n_train")
        h = g[(g.method == m) & g.n_train.isin(sizes)].sort_values("n_train")
        a.plot(r.n_train, 100 * r["mean"], color=COLORS[m], lw=2.6, marker=MARKERS[m], ms=7,
               mec="white", label=f"{SHORT[m]}, random")
        a.errorbar(h.n_train, 100 * h["mean"], yerr=200 * h.se, color=COLORS[m], lw=2,
                   ls=(0, (4, 2)), marker=MARKERS[m], ms=7, mfc="white", capsize=2.5,
                   label=f"{SHORT[m]}, specimens kept apart")
    a.set_yscale("log")
    n_axis(a, sizes)
    a.yaxis.set_major_formatter(pct)
    a.set_ylabel("Error (log)", fontsize=FS)
    a.set_title("Error: random vs. grouped draws", fontsize=FS, loc="left")
    a.legend(frameon=False, fontsize=FS - 4, loc="lower left")
    for kind, col, ls, lab, c in [("random", "median_dist_forged", "-", "Forged, random", "#eb6834"),
                                  ("grouped", "median_dist_forged", (0, (4, 2)),
                                   "Forged, specimens apart", "#eb6834"),
                                  ("random", "median_dist_genuine", (0, (1, 1.2)),
                                   "Genuine, random", INK2)]:
        h = nb[(nb.kind == kind) & nb.n_train.isin(sizes)].sort_values("n_train")
        b.plot(h.n_train, h[col], color=c, lw=2.2, ls=ls, marker="o", ms=6,
               mfc="white" if kind == "grouped" else c, label=lab)
    b.set_yscale("log")
    n_axis(b, sizes)
    b.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.5, 0.8]))
    b.yaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.set_ylabel("Distance to nearest\ntraining note (SD units)", fontsize=FS)
    b.set_title("Nearest training neighbour", fontsize=FS, loc="left")
    b.legend(frameon=False, fontsize=FS - 4, loc="upper right")
    for ax in (a, b):
        big(ax)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIGURES / "slide_specimen.pdf")
    fig.savefig(FIGURES / "slide_specimen.png", dpi=200)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42})
    s = pd.read_csv(RESULTS / "learning_curves_summary.csv")
    g = pd.read_csv(RESULTS / "learning_curves_grouped_summary.csv")
    nb = pd.read_csv(RESULTS / "neighbour_check_summary.csv")
    curves(s, CORE, "slide_core")                         # the crossover
    curves(s, ["Logistic regression", QUAD, "kNN"], "slide_bias")  # why the baseline stalls
    curves(s, [m for m in ORDER if m != QUAD], "slide_all")        # with the extensions
    specimen(s, g, nb)
    print("wrote slide figures to", FIGURES)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
