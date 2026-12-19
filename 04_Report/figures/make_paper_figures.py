# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : make_paper_figures.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Redraw the journal-style figures of the IEEE paper and of the 3-minute deck from the saved results.
# Inputs  : 03_Results/ and 01_Data/02_Images/
# Outputs : PNG figures next to this script
# Usage   : python 04_Report/figures/make_paper_figures.py
# ==================================================================================================
"""Redraw the journal-style figures of the IEEE paper and the 3-minute deck from the saved results.

Run from anywhere:  python 04_Report/figures/make_paper_figures.py
Reads 03_Results/ and 01_Data/02_Images/; writes PNG files (400 dpi) next to this script.
Needs numpy, pandas, matplotlib and Pillow (all in 02_Code/requirements.txt).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RES, IMG = PROJECT / "03_Results", PROJECT / "01_Data" / "02_Images"
FOCAL, BLUE, GREY, TEAL, INK = "#D9541A", "#2F6DB5", "#8A8F98", "#0E8C73", "#3A4150"


# Journal figure style: sans-serif font sizes, open axes, 400-dpi saving.
def style(sizes=(9, 8, 7)):
    base, mid, small = sizes
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


# Bold lower-case panel letter at the top left of an axes.
def letter(ax, s, dx=-0.24):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# Read the result files that the figures plot.
def load():
    fm = pd.read_csv(RES / "cnn/cv_fold_metrics.csv")
    fr = fm[(fm.level == "frame") & fm.model.isin(["logreg", "tinycnn", "stringnet"])]
    dt = pd.read_csv(RES / "cnn/detection_timeline.csv")
    sp = pd.read_csv(RES / "novel/sprt_prints.csv")
    cm = pd.read_csv(RES / "comparison/comparison_methods.csv").set_index("key")
    bl = pd.read_csv(RES / "comparison/comparison_baselines.csv").set_index("reference")
    nov = json.loads((RES / "novel/summary.json").read_text(encoding="utf-8"))
    pts = {
        "VISOR (proposed)": (cm.loc["novel", "campaign_material"], cm.loc["novel", "campaign_success"], "m"),
        "Double DQN": (cm.loc["dqn", "campaign_material"], cm.loc["dqn", "campaign_success"], "m"),
        "CNN + settings": (cm.loc["cnn", "campaign_material"], cm.loc["cnn", "campaign_success"], "m"),
        "Q-learning": (cm.loc["qlearning", "campaign_material"], cm.loc["qlearning", "campaign_success"], "m"),
        "Q-learning (earlier)": (cm.loc["qlearning_v1", "campaign_material"], cm.loc["qlearning_v1", "campaign_success"], "m"),
        "VISOR, no early stop": (nov["ablations"]["no_abort"]["material"], nov["ablations"]["no_abort"]["success"], "a"),
        "No tuning": (bl.loc["No tuning (start recipe)", "material"], bl.loc["No tuning (start recipe)", "success"], "r"),
        "Random moves": (bl.loc["Random tuning moves", "material"], bl.loc["Random tuning moves", "success"], "r"),
        "DP optimum": (bl.loc["Optimal plan on CNN world (DP)", "material"], bl.loc["Optimal plan on CNN world (DP)", "success"], "r"),
        "Oracle": (bl.loc["Oracle optimum (measured labels)", "material"], bl.loc["Oracle optimum (measured labels)", "success"], "r"),
    }
    return fr, dt, sp, pts


# Fig. 1: three layer photographs and the framework diagram.
def fig1_framework():
    style()
    photos = [("low", "low/run_001_G1_C0_layer_0097.jpg", "label 0"), ("medium", "medium/run_033_G1_C2_layer_0097.jpg", "label 2"),
              ("high", "high/run_046_G1_C3_layer_0097.jpg", "label 3")]
    fig = plt.figure(figsize=(7.16, 2.0))
    for i, (cls, f, lab) in enumerate(photos):
        a = fig.add_axes([0.012 + i * 0.108, 0.17, 0.102, 0.62])
        a.imshow(Image.open(IMG / f).convert("L"), cmap="gray"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True); s.set_linewidth(0.5); s.set_color("#666666")
        a.set_title(f"{cls} ({lab})", fontsize=7, pad=2)
    fig.text(0.012, 0.06, "Rubric: 0 none, 1 light, 2 moderate, 3 severe", fontsize=7, color="#555555")
    fig.text(0.0, 0.95, "a", fontsize=10, weight="bold", va="top")
    fig.text(0.35, 0.95, "b", fontsize=10, weight="bold", va="top")
    ax = fig.add_axes([0.355, 0.0, 0.645, 1.0]); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    C = dict(cam="#EEF2F7", cnn="#DCE7F5", m1="#E8F3EE", rl="#FBEFE4", vis="#FBE3D6", ink="#1F2937")

    # Rounded box with centred text.
    def box(x, y, w, h, text, fc, bold=False, ec="#5B6472"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=C["ink"], weight="bold" if bold else "normal", linespacing=1.1)

    # Arrow between two points.
    def arr(p, q, color="#5B6472"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=color, shrinkA=0, shrinkB=0))

    box(0.5, 16, 10.5, 8.5, "FFF\nprinter +\ncamera", C["cam"]); box(14, 16, 12.5, 8.5, "StringNet\nCNN\n(ordinal +\ncoverage)", C["cnn"])
    arr((11.3, 20.2), (13.7, 20.2))
    box(30.5, 28.5, 15.5, 7, "Settings\nmodel (GP)", C["m1"]); box(49.5, 28.5, 18, 7, "M1: one-step\ngreedy", C["m1"])
    box(30.5, 18.2, 15.5, 7, "CNN-built\nsimulator", C["rl"]); box(49.5, 18.2, 18, 7, "M2: Double DQN\nM3: Q-learning", C["rl"])
    box(30.5, 5.5, 13, 8.5, "SPRT:\nstop each\nprint early", C["vis"], ec=FOCAL); box(47, 5.5, 14.5, 8.5, "Physics prior\n+ GP update", C["vis"], ec=FOCAL)
    box(65, 5.5, 9, 8.5, "DP\nre-plan", C["vis"], ec=FOCAL)
    ax.text(52.5, 15.0, "VISOR (proposed)", ha="center", fontsize=7, color="#B0420F", weight="bold")
    box(83, 16, 16, 8.5, "Next test\nrecipe\n(at most 10)", "#F3F4F6", bold=True)
    for p, q in [((26.8, 22.8), (30.2, 30.8)), ((26.8, 20.5), (30.2, 21.4)), ((26.8, 18), (30.2, 10.5)), ((46.3, 32), (49.2, 32)),
                 ((38.25, 28.2), (38.25, 25.5)), ((46.3, 21.7), (49.2, 21.7)), ((43.8, 9.8), (46.7, 9.8)), ((61.8, 9.8), (64.7, 9.8)),
                 ((67.8, 32), (86, 24.8)), ((67.8, 21.7), (82.7, 20.6)), ((74.3, 9.8), (86, 15.7))]:
        arr(p, q)
    ax.plot([91, 91, 5.75], [15.8, 1.8, 1.8], color="#B0420F", lw=0.8, ls="--"); arr((5.75, 1.8), (5.75, 15.7), color="#B0420F")
    ax.text(48, 2.6, "every test print is graded and starts the next decision", fontsize=7, color="#B0420F", ha="center")
    fig.savefig(HERE / "fig1_framework.png"); plt.close(fig)


# Fig. 2: leakage strip plot, early detection and SPRT stopping points.
def fig2_recognition_sprt(fr, dt, sp):
    style(); rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0], wspace=0.5))
    ax = axs[0]
    models = [("logreg", "Logistic\nregression"), ("tinycnn", "TinyCNN"), ("stringnet", "StringNet")]
    for i, (m, _) in enumerate(models):
        for off, prot, col, fc in [(-0.18, "random", GREY, "white"), (0.18, "grouped", FOCAL, FOCAL)]:
            v = 100 * fr[(fr.model == m) & (fr.protocol == prot)].accuracy.values
            ax.scatter(i + off + rng.uniform(-0.06, 0.06, len(v)), v, s=12, facecolors=fc, edgecolors=col, linewidths=0.8, zorder=3)
            ax.plot([i + off - 0.11, i + off + 0.11], [np.median(v)] * 2, color="black", lw=1.6, zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in models])
    ax.set_ylabel("Frame accuracy (%)"); ax.set_ylim(64, 101.5); ax.set_xlim(-0.55, 2.55)
    ax.set_title("Random splits inflate accuracy")
    ax.scatter([], [], s=12, facecolors="white", edgecolors=GREY, linewidths=0.8, label="random photo split")
    ax.scatter([], [], s=12, facecolors=FOCAL, edgecolors=FOCAL, label="recipe held out")
    ax.legend(loc="lower center", handletextpad=0.2, borderaxespad=0.1, fontsize=7)
    ax = axs[1]
    for m, lab, col, mk, lw in [("stringnet", "StringNet", FOCAL, "o", 1.6), ("stringnet_compact", "StringNet-Compact", BLUE, "s", 1.0),
                                ("tinycnn", "TinyCNN (earlier)", GREY, "^", 1.0)]:
        d = dt[dt.model == m].sort_values("progress")
        ax.plot(100 * d.progress, 100 * d.run_accuracy_causal, color=col, marker=mk, ms=3.2, lw=lw, label=lab)
    ax.axvline(50, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    ax.set_xlabel("Print progress (% of layers)"); ax.set_ylabel("Prints graded correctly (%)")
    ax.set_xlim(5, 100); ax.set_ylim(0, 100); ax.set_xticks([10, 30, 50, 70, 90]); ax.set_title("StringNet decides early")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.1, fontsize=7, handlelength=1.6)
    ax = axs[2]
    names = {0: "Low", 1: "Medium", 2: "High"}
    for c in (0, 1, 2):
        d = sp[sp.mclass == c]
        for dec, col, mk, fc in [(-1, TEAL, "o", TEAL), (1, FOCAL, "^", "white")]:
            e = d[d.decision == dec]
            ax.scatter(c + rng.uniform(-0.2, 0.2, len(e)), 100 * e.fraction, s=11, marker=mk, facecolors=fc, edgecolors=col, linewidths=0.8, zorder=3)
        ax.plot([c - 0.27, c + 0.27], [100 * d.fraction.median()] * 2, color="black", lw=1.6, zorder=4)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels([f"{names[c]}\n(n = {(sp.mclass == c).sum()})" for c in (0, 1, 2)])
    ax.set_xlabel("Measured stringing class"); ax.set_ylabel("Layers printed at decision (%)")
    ax.set_ylim(-2, 75); ax.set_xlim(-0.5, 2.5); ax.set_title("Test prints stop early")
    ax.scatter([], [], s=11, facecolors=TEAL, edgecolors=TEAL, label="accepted (low)")
    ax.scatter([], [], s=11, marker="^", facecolors="white", edgecolors=FOCAL, linewidths=0.8, label="aborted (not low)")
    ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=7)
    for a, l in zip(axs, "abc"):
        letter(a, l)
    fig.savefig(HERE / "fig2_recognition_sprt.png"); plt.close(fig)


# Fig. 3 (paper or slide size): campaign success against filament per campaign.
def tradeoff(pts, figsize, fs, msz, labels, name, title=None, xlabel="Filament per campaign (full-print equivalents)",
             ylabel="Campaigns ending low-stringing (%)", note_pos=(1.45, 62.0)):
    fig, ax = plt.subplots(figsize=figsize)
    for k, (x, y, t) in pts.items():
        y = 100 * y
        if t == "m":
            col = FOCAL if k.startswith("VISOR") else (GREY if "earlier" in k else BLUE)
            ax.scatter(x, y, s=(34 if k.startswith("VISOR") else 22) * msz, color=col, zorder=4, edgecolors="white", linewidths=0.5)
        elif t == "a":
            ax.scatter(x, y, s=22 * msz, facecolors="white", edgecolors=FOCAL, linewidths=1.0 * msz ** 0.5, zorder=4)
        else:
            ax.scatter(x, y, s=20 * msz, marker="s", facecolors="white", edgecolors=INK, linewidths=0.9 * msz ** 0.5, zorder=4)
    xa, ya = pts["VISOR, no early stop"][:2]; xv, yv = pts["VISOR (proposed)"][:2]
    ax.annotate("", xy=(xv + 0.1, 100 * yv), xytext=(xa - 0.1, 100 * ya),
                arrowprops=dict(arrowstyle="-|>", color=FOCAL, lw=0.9 * msz ** 0.5, mutation_scale=8 * msz ** 0.5), zorder=3)
    ax.text(*note_pos, f"early stopping\n{xa / xv:.1f}x less filament", color="#B0420F", fontsize=fs, ha="center", va="top")
    for k, ((tx, ty), ha) in labels.items():
        x, y = pts[k][0], 100 * pts[k][1]
        ax.annotate(k, xy=(x, y), xytext=(tx, ty), ha=ha, va="center", fontsize=fs, color="#B0420F" if k.startswith("VISOR") else INK,
                    arrowprops=dict(arrowstyle="-", color="#9AA0A8", lw=0.5 * msz ** 0.3, shrinkA=1, shrinkB=3))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_xlim(0, 4.45); ax.set_ylim(28, 82)
    if title:
        ax.set_title(title)
    fig.savefig(HERE / name); plt.close(fig)


LAB = {"VISOR (proposed)": ((0.12, 70.0), "left"), "Oracle": ((1.78, 77.5), "right"), "Double DQN": ((1.72, 73.6), "right"),
       "DP optimum": ((2.75, 72.5), "left"), "CNN + settings": ((2.95, 68.6), "left"), "VISOR, no early stop": ((2.95, 64.6), "left"),
       "Q-learning": ((2.95, 60.6), "left"), "Q-learning (earlier)": ((2.55, 48.0), "left"), "Random moves": ((4.12, 53.0), "right"),
       "No tuning": ((1.12, 32.4), "left")}
LAB_SLIDE = {"VISOR (proposed)": ((0.1, 72.0), "left"), "Oracle": ((1.75, 78.5), "right"), "DP optimum": ((2.6, 77.0), "left"),
             "Double DQN": ((2.6, 72.0), "left"), "CNN + settings": ((2.95, 67.4), "left"), "VISOR, no early stop": ((2.95, 62.8), "left"),
             "Q-learning": ((2.95, 58.0), "left"), "Q-learning (earlier)": ((2.55, 44.5), "left"), "Random moves": ((4.15, 51.0), "right"),
             "No tuning": ((1.15, 32.4), "left")}

if __name__ == "__main__":
    fr, dt, sp, pts = load()
    fig1_framework()
    fig2_recognition_sprt(fr, dt, sp)
    style(); tradeoff(pts, (3.5, 2.9), 7, 1.0, LAB, "fig3_tradeoff.png", title="Same success, under a fifth of the filament")
    style((16, 15, 14)); tradeoff(pts, (5.8, 3.9), 14, 2.5, LAB_SLIDE, "slide_tradeoff.png", xlabel="Filament per campaign (full prints)",
                                  ylabel="Campaigns ending low (%)", note_pos=(1.4, 61.5))
    print("figures written to", HERE)
