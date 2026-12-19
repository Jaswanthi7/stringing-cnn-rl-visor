# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 5b_compare_figs_no_visor.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Redraw the comparison figures without VISOR (for the presentation that shows VISOR as future work).
# Inputs  : 03_Results/comparison/summary.json, 03_Results/cnn/summary.json
# Outputs : 03_Results/comparison_no_visor/ (figures)
# Usage   : python 5b_compare_figs_no_visor.py
# ==================================================================================================
"""Redraw the comparison figures WITHOUT the VISOR row, for the deck that presents VISOR only as future work.

No training and no campaigns are re-run: every number is read from the saved 03_Results/comparison/summary.json
(written by 5_compare_all.py) and 03_Results/cnn/summary.json. The cost and prediction figures reuse the drawing
functions of 5_compare_all.py unchanged; the outcome chart (wording: 'setting combination' for 'recipe'), the trade-off
chart (label positions) and the pipeline chart (three lanes) are redrawn here in the same style. Writes 03_Results/comparison_no_visor/ (same file names); nothing else is
touched.
"""
import importlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import common as K
import plotstyle as ps

C = importlib.import_module('5_compare_all')      # the original drawing functions (import has no side effects)
R = K.RESULTS
OUT = R / 'comparison_no_visor'


def fig_outcome(df, base, out):
    """As 5_compare_all.fig_outcome, worded with 'setting combination' instead of 'recipe'."""
    names = list(df.short) + list(base.keys())
    succ = list(df.campaign_success) + [b['success'] for b in base.values()]
    lab = list(df.campaign_measured_final) + [b['measured_final'] for b in base.values()]
    cols = [ps.SERIES[i % len(ps.SERIES)] for i in range(len(df))] + [ps.MUTED] * len(base)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
    y = np.arange(len(names))
    for ax, vals, title, fmt in [(axs[0], np.array(succ) * 100, 'Campaigns ending on a measured-low setting combination (%)', '{:.0f}%'),
                                 (axs[1], lab, 'Measured label of the recommended combination (0-3, lower is better)', '{:.2f}')]:
        ax.barh(y, vals, color=cols, height=.62)
        for yy, v in zip(y, vals):
            ax.text(v + (1 if '%' in fmt else .03), yy, fmt.format(v), va='center', fontsize=8, color=ps.INK2)
        ax.set_title(title, fontsize=10); ax.grid(axis='y', visible=False)
    axs[0].set_yticks(y, names); axs[0].invert_yaxis(); axs[0].set_xlim(0, 105); axs[1].set_xlim(0, 3.2)
    n = int(df.campaign_campaigns.iloc[0]) if 'campaign_campaigns' in df and pd.notna(df.campaign_campaigns.iloc[0]) else ''
    fig.suptitle(f'Outcome on real measured prints (all {n} start setting combinations)', x=.01, ha='left', fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_outcome.png'); plt.close(fig)


def fig_tradeoff(df, base, out):
    """As 5_compare_all.fig_tradeoff, with label offsets re-placed for the methods that remain."""
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    offsets = {'CNN + settings': (14, -16), 'Deep RL (DQN)': (-14, 16), 'Q-learning': (-12, -18), 'Q-learning v1': (10, -2),
               'Optimal plan on CNN world (DP)': (16, 16), 'Oracle optimum (measured labels)': (10, -2),
               'Random tuning moves': (-8, 10)}
    arrow = dict(arrowstyle='-', color=ps.INK2, lw=.6, shrinkA=0, shrinkB=4)
    for i, (_, r) in enumerate(df.iterrows()):
        x, y = r.campaign_material, r.campaign_success * 100
        ax.scatter(x, y, s=90, color=ps.SERIES[i % len(ps.SERIES)], zorder=3, edgecolor='white')
        dx, dy = offsets.get(r.short, (6, 4))
        ax.annotate(r.short, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=8.5, va='center',
                    ha='right' if dx < 0 else 'left', arrowprops=arrow if abs(dx) + abs(dy) > 20 else None)
    for k, b in base.items():
        if k.startswith('No tuning'):
            continue
        dx, dy = offsets.get(k, (6, -10))
        ax.scatter(b['material'], b['success'] * 100, s=60, color=ps.MUTED, zorder=2, marker='s', edgecolor='white')
        ax.annotate(k, (b['material'], b['success'] * 100), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color=ps.INK2,
                    va='center', ha='right' if dx < 0 else 'left', arrowprops=arrow if abs(dx) + abs(dy) > 20 else None)
    xs = list(df.campaign_material) + [b['material'] for k, b in base.items() if not k.startswith('No tuning')]
    ys = list(df.campaign_success * 100) + [b['success'] * 100 for k, b in base.items() if not k.startswith('No tuning')]
    ax.set_xlim(min(xs) - .35, max(xs) + .45)
    ax.set_ylim(min(ys) - 5, max(ys) + 5)
    ax.set(xlabel='Filament per campaign (full-print equivalents)', ylabel='Campaigns ending low-stringing (%)',
           title='Success vs material: up and to the left is better')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_tradeoff.png'); plt.close(fig)


def fig_pipeline(out):
    """As 5_compare_all.fig_pipeline, with the three methods only."""
    lanes = [('1  CNN + settings model', ['Layer photos', 'StringNet CNN\n(ordinal + coverage)', 'Stringing verdict\n0-3', 'Settings model\nspeed, distance, temp', 'One-step\nsuggestion']),
             ('2  Deep RL (DQN)', ['CNN-built world\n(settings -> stringing)', 'Q-network\n64-64 MLP', 'Q-values =\npredicted stringing', 'Greedy policy\nover 10 moves', 'Multi-step\nsuggestion']),
             ('3  Q-learning', ['CNN-built world\n(settings -> stringing)', 'Q-table\n10 x 108 x 7', 'Q-values =\npredicted stringing', 'Greedy policy\nover 10 moves', 'Multi-step\nsuggestion'])]
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.set_xlim(0, 13); ax.set_ylim(0, len(lanes)); ax.axis('off')
    for i, (name, boxes) in enumerate(lanes):
        yy = len(lanes) - 1 - i + .5
        ax.text(0.05, yy, name, va='center', fontsize=10, fontweight='semibold', color=ps.INK)
        for j, b in enumerate(boxes):
            x0 = 2.55 + j * 2.1
            ax.add_patch(FancyBboxPatch((x0, yy - .32), 1.75, .64, boxstyle='round,pad=0.02,rounding_size=0.08',
                                        fc='#f3f8fe' if j < 4 else '#fff4ee', ec=ps.SERIES[i], lw=1.2))
            ax.text(x0 + .875, yy, b, ha='center', va='center', fontsize=8, color=ps.INK)
            if j < len(boxes) - 1:
                ax.annotate('', xy=(x0 + 2.08, yy), xytext=(x0 + 1.77, yy), arrowprops=dict(arrowstyle='->', color=ps.INK2, lw=1))
    ax.set_title('How each method turns camera data into settings suggestions', loc='left')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_pipeline.png'); plt.close(fig)


# Read the comparison summary and redraw its figures without the VISOR row.
def main():
    s = json.loads((R / 'comparison' / 'summary.json').read_text(encoding='utf-8'))
    cnn_p = R / 'cnn' / 'summary.json'
    cnn = json.loads(cnn_p.read_text(encoding='utf-8')) if cnn_p.exists() else {}
    df = pd.DataFrame(s['methods'])
    df = df[df.key != 'novel'].reset_index(drop=True)     # cnn, dqn, qlearning, qlearning_v1: same order and colours as before
    # display names only: 'recipe' -> 'setting combination' wording (values unchanged)
    base = {k.replace('(start recipe)', '(start settings)'): v for k, v in s['baselines'].items()}
    OUT.mkdir(parents=True, exist_ok=True)
    ps.apply()
    main_df = df[df.key != 'qlearning_v1'].reset_index(drop=True)
    fig_outcome(df, base, OUT)
    C.fig_cost(df, base, OUT)
    C.fig_prediction(main_df, cnn, OUT)
    fig_tradeoff(df, base, OUT)
    fig_pipeline(OUT)
    K.log('VISOR-free comparison figures ->', OUT, '| methods:', ', '.join(df.short))


if __name__ == '__main__':
    main()
