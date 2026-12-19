# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 5_compare_all.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Step-by-step comparison of all methods and reference baselines on the same 108 start recipes.
# Inputs  : 03_Results/cnn, dqn, qlearning, novel (summary.json files)
# Outputs : 03_Results/comparison/ (comparison tables, summary.json, figures)
# Usage   : python 5_compare_all.py [--results-dir DIR]
# ==================================================================================================
"""STEP-BY-STEP COMPARISON of every method on the same data, the same CNN and the same tuning-campaign protocol.

Methods                                                      Reference points
  1  CNN + settings model  (one-step suggestions)              no tuning (print the start recipe only)
  2  Deep RL (Double DQN)  (learned multi-step policy)         random tuning moves
  3  Q-learning (tabular)  (learned multi-step policy)         optimal plan on the CNN-built world (dynamic programming)
  N  VISOR (novel)         (closed loop + early abort)         oracle: the optimal plan on the measured labels (its success
                                                               rate is the best the campaign rules allow; its label is not a bound)

Every method is scored on the MEASURED rubric label of the recipe it finally recommends, from all 108 start recipes.
Reads 03_Results/{cnn,dqn,qlearning,novel}; writes 03_Results/comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as K
import plotstyle as ps
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

log = K.log


# Read a JSON file, or return an empty dict if it does not exist.
def read_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


# Reference policy: move to a random untried neighbouring recipe.
def random_chooser(nb, rng):
    # Pick a random neighbouring recipe that this campaign has not printed yet.
    def choose(s, path, verdicts, moves_left):
        cands = [int(x) for x in nb[s, 1:] if int(x) != s and int(x) not in path]
        return int(rng.choice(cands)) if cands else s
    return choose


# Reference results: no tuning, random moves, optimal plan on the CNN world and oracle on measured labels.
def baselines(rec, world, nb, streams):
    measured, sev = rec.measured.to_numpy(), world.world_severity.to_numpy()
    out = {}
    out['No tuning (start recipe)'] = dict(success=float((K.label_class(measured) == 0).mean()), measured_final=float(measured.mean()),
                                           prints=1.0, material=1.0, false_accept=np.nan, campaigns=len(rec))
    rows = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        rows += [K.run_campaign(s, random_chooser(nb, rng), streams, measured) for s in range(len(rec))]
    out['Random tuning moves'] = K.campaign_summary(rows)
    P, _ = K.dp_plan(sev, nb)
    out['Optimal plan on CNN world (DP)'] = K.campaign_summary([K.run_campaign(s, K.policy_chooser(P, nb), streams, measured) for s in range(len(rec))])
    P, _ = K.dp_plan(measured, nb)
    out['Oracle optimum (measured labels)'] = K.campaign_summary([K.run_campaign(s, K.policy_chooser(P, nb), streams, measured) for s in range(len(rec))])
    return out


def method_rows(R, cnn, rec, world, nb):
    """One dict per method with the numbers of every comparison step."""
    measured, sev = rec.measured.to_numpy(), world.world_severity.to_numpy()
    rows = []
    cs = cnn.get('campaign', {})
    v = cnn.get('cnn_verdict_vs_measured', {})
    sm = pd.read_csv(R / 'cnn' / 'settings_models.csv') if (R / 'cnn' / 'settings_models.csv').exists() else pd.DataFrame()
    wm = sm[sm.model == cnn.get('world_model')].iloc[0] if len(sm) and cnn.get('world_model') in set(sm.model) else None
    P_greedy = np.tile(np.argmin(sev[nb], 1), (K.H + 1, 1))
    _, V_opt = K.dp_plan(sev, nb)
    plan1 = K.evaluate_plan(P_greedy, nb, sev, measured, V_opt)
    cv = pd.read_csv(R / 'cnn' / 'cv_summary.csv') if (R / 'cnn' / 'cv_summary.csv').exists() else pd.DataFrame()
    f1 = cv[(cv.protocol == 'grouped') & (cv.level == 'run') & (cv.model == K.PRIMARY_CNN)].macro_f1_mean
    rows.append(dict(key='cnn', method='1  CNN + settings model', short='CNN + settings',
                     input='layer photos (CNN) + retraction speed, distance, temperature (settings model)',
                     predicts='stringing class of a printed part; stringing of untried settings',
                     prediction_mae=float(wm.mae_vs_measured) if wm is not None else np.nan,
                     prediction_spearman=float(wm.spearman_vs_measured) if wm is not None else np.nan,
                     cnn_print_mae=v.get('mae', np.nan), cnn_print_f1=float(f1.iloc[0]) if len(f1) else np.nan,
                     suggests='one step: best neighbouring recipe by predicted stringing',
                     training='2 x 5-fold recipe-held-out CV on 124 prints (GPU)', parameters=cnn.get('parameters', {}).get(K.PRIMARY_CNN),
                     plan_measured_final=plan1['measured_final'], plan_success=plan1['success'], **{f'campaign_{k}': v_ for k, v_ in cs.items()}))
    for key, name, short, inp, predicts, suggests in [
        ('dqn', '2  Deep RL (Double DQN)', 'Deep RL (DQN)', 'state = settings + nozzle + moves left; reward = CNN-built world',
         'stringing of the next print after each move (Q-network)', 'multi-step policy from a neural Q-function'),
        ('qlearning', '3  Q-learning (tabular)', 'Q-learning', 'state = recipe index + moves left; reward = CNN-built world',
         'stringing of the next print after each move (Q-table)', 'multi-step policy from a Q-table'),
        ('novel', 'N  VISOR (novel)', 'VISOR (novel)', 'CNN layer stream + physics-informed prior + every verdict so far',
         'stringing of every recipe, updated after each print (Bayesian)',
         'stops each test print once the camera evidence is decisive (abort or early accept); re-plans after every print')]:
        s = read_json(R / key / 'summary.json')
        if not s:
            log(f'missing {key}/summary.json - skipped')
            continue
        pr, pl, ca, tr = s.get('prediction', {}), s.get('plan', {}), s.get('campaign', {}), s.get('training', {})
        rows.append(dict(key=key, method=name, short=short, input=inp, predicts=predicts,
                         prediction_mae=pr.get('mae_vs_measured', np.nan), prediction_spearman=pr.get('spearman_vs_measured', np.nan),
                         suggests=suggests, training=f"{tr.get('episodes', '')} episodes x {tr.get('seeds', '')} seeds" if tr.get('episodes') else 'no RL training',
                         training_seconds=tr.get('seconds'), parameters=tr.get('parameters'),
                         plan_measured_final=pl.get('measured_final', np.nan), plan_success=pl.get('success', np.nan),
                         **{f'campaign_{k}': v_ for k, v_ in ca.items()}))
        if key == 'qlearning':
            v1 = s.get('configs', {}).get('v1', {})
            c1 = v1.get('campaign', {})
            if c1:
                c1 = {k: (v_['mean'] if isinstance(v_, dict) and 'mean' in v_ else v_) for k, v_ in c1.items()}
                p1 = v1.get('prediction', {})
                rows.append(dict(key='qlearning_v1', method='3a Q-learning, v1 settings', short='Q-learning v1', input=rows[-1]['input'],
                                 predicts=rows[-1]['predicts'], suggests=rows[-1]['suggests'], training='1,500 episodes',
                                 prediction_mae=p1.get('mae_vs_measured', np.nan), prediction_spearman=p1.get('spearman_vs_measured', np.nan),
                                 **{f'campaign_{k}': v_ for k, v_ in c1.items()}))
    return rows


# Bar chart of campaign success and measured label for every method and reference.
def fig_outcome(df, base, out):
    names = list(df.short) + list(base.keys())
    succ = list(df.campaign_success) + [b['success'] for b in base.values()]
    lab = list(df.campaign_measured_final) + [b['measured_final'] for b in base.values()]
    cols = [ps.SERIES[i % len(ps.SERIES)] for i in range(len(df))] + [ps.MUTED] * len(base)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
    y = np.arange(len(names))
    for ax, vals, title, fmt in [(axs[0], np.array(succ) * 100, 'Campaigns ending on a measured-low recipe (%)', '{:.0f}%'),
                                 (axs[1], lab, 'Measured label of the recommended recipe (0-3, lower is better)', '{:.2f}')]:
        ax.barh(y, vals, color=cols, height=.62)
        for yy, v in zip(y, vals):
            ax.text(v + (1 if '%' in fmt else .03), yy, fmt.format(v), va='center', fontsize=8, color=ps.INK2)
        ax.set_title(title, fontsize=10); ax.grid(axis='y', visible=False)
    axs[0].set_yticks(y, names); axs[0].invert_yaxis(); axs[0].set_xlim(0, 105); axs[1].set_xlim(0, 3.2)
    fig.suptitle('Outcome on real measured prints (all 108 start recipes)', x=.01, ha='left', fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_outcome.png'); plt.close(fig)


# Bar chart of test prints and filament per campaign.
def fig_cost(df, base, out):
    keep = {k: v for k, v in base.items() if not k.startswith('No tuning')}
    names = list(df.short) + list(keep.keys())
    prints = list(df.campaign_prints) + [b['prints'] for b in keep.values()]
    mat = list(df.campaign_material) + [b['material'] for b in keep.values()]
    cols = [ps.SERIES[i % len(ps.SERIES)] for i in range(len(df))] + [ps.MUTED] * len(keep)
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.3), sharey=True)
    y = np.arange(len(names))
    for ax, vals, title in [(axs[0], prints, 'Test prints per tuning campaign'), (axs[1], mat, 'Filament used per campaign (full-print equivalents)')]:
        ax.barh(y, vals, color=cols, height=.62)
        for yy, v in zip(y, vals):
            ax.text(v + .05, yy, f'{v:.2f}', va='center', fontsize=8, color=ps.INK2)
        ax.set_title(title, fontsize=10); ax.grid(axis='y', visible=False)
    axs[0].set_yticks(y, names); axs[0].invert_yaxis()
    fig.suptitle('Cost of tuning (lower is better)', x=.01, ha='left', fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_cost.png'); plt.close(fig)


# Bar chart of each method's prediction error against the measured labels.
def fig_prediction(df, cnn, out):
    items = [('CNN verdict of a printed part\n(photos, out of fold)', cnn.get('cnn_verdict_vs_measured', {}).get('mae', np.nan))]
    for _, r in df.iterrows():
        if r.key in ('cnn', 'dqn', 'qlearning', 'novel') and pd.notna(r.prediction_mae):
            lab = {'cnn': 'Settings model (Method 1)\nuntried settings', 'dqn': 'Deep RL Q-network\nnext print',
                   'qlearning': 'Q-table\nnext print', 'novel': 'VISOR physics prior\nuntried settings'}[r.key]
            items.append((lab, r.prediction_mae))
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(items))
    bars = ax.bar(x, [v for _, v in items], color=[ps.SERIES[i] for i in range(len(items))], width=.6)
    ps.bar_labels(ax, bars, [v for _, v in items])
    ax.set_xticks(x, [n for n, _ in items], fontsize=8.5); ax.grid(axis='x', visible=False)
    ax.set(ylabel='Mean absolute error vs measured label (0-3)', title='How well each method predicts stringing (lower is better)')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_prediction.png'); plt.close(fig)


# Scatter of campaign success against filament per campaign (up and left is better).
def fig_tradeoff(df, base, out):
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    # Hand-placed label offsets (points) so neighbouring markers do not overprint each other's labels.
    offsets = {'CNN + settings': (8, -12), 'Deep RL (DQN)': (8, 6), 'Q-learning': (8, -10), 'Q-learning v1': (8, 4), 'VISOR (novel)': (8, 4),
               'Optimal plan on CNN world (DP)': (-6, 10), 'Oracle optimum (measured labels)': (8, -4), 'Random tuning moves': (-6, 8)}
    for i, (_, r) in enumerate(df.iterrows()):
        ax.scatter(r.campaign_material, r.campaign_success * 100, s=90, color=ps.SERIES[i % len(ps.SERIES)], zorder=3, edgecolor='white')
        ax.annotate(r.short, (r.campaign_material, r.campaign_success * 100), xytext=offsets.get(r.short, (6, 4)), textcoords='offset points', fontsize=8.5)
    for k, b in base.items():
        if k.startswith('No tuning'):
            continue
        ax.scatter(b['material'], b['success'] * 100, s=60, color=ps.MUTED, zorder=2, marker='s', edgecolor='white')
        dx, dy = offsets.get(k, (6, -10))
        ax.annotate(k, (b['material'], b['success'] * 100), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color=ps.INK2,
                    ha='right' if dx < 0 else 'left')
    ax.set(xlabel='Filament per campaign (full-print equivalents)', ylabel='Campaigns ending low-stringing (%)',
           title='Success vs material: up and to the left is better')
    fig.tight_layout(); fig.savefig(out / 'fig_compare_tradeoff.png'); plt.close(fig)


# Diagram of how each method turns camera data into settings suggestions.
def fig_pipeline(out):
    lanes = [('1  CNN + settings model', ['Layer photos', 'StringNet CNN\n(ordinal + coverage)', 'Stringing verdict\n0-3', 'Settings model\nspeed, distance, temp', 'One-step\nsuggestion']),
             ('2  Deep RL (DQN)', ['CNN-built world\n(settings -> stringing)', 'Q-network\n64-64 MLP', 'Q-values =\npredicted stringing', 'Greedy policy\nover 10 moves', 'Multi-step\nsuggestion']),
             ('3  Q-learning', ['CNN-built world\n(settings -> stringing)', 'Q-table\n10 x 108 x 7', 'Q-values =\npredicted stringing', 'Greedy policy\nover 10 moves', 'Multi-step\nsuggestion']),
             ('N  VISOR (novel)', ['Each test print\nlayer by layer', 'SPRT early abort\n(saves filament)', 'Bayesian update\nphysics prior', 'Re-plan optimally\n(DP each print)', 'Closed-loop\nsuggestion'])]
    fig, ax = plt.subplots(figsize=(13, 5.6))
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


# Command-line entry point: build the comparison tables, summary and figures.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', type=Path, default=K.RESULTS)
    a = ap.parse_args()
    R = a.results_dir
    out = R / 'comparison'
    out.mkdir(parents=True, exist_ok=True)
    ps.apply()
    rec = K.load_recipes()
    world = K.load_world(R / 'cnn')
    nb, _ = K.transition_table(rec)
    streams = K.LayerStreams(rec, cnn_dir=R / 'cnn')
    cnn = read_json(R / 'cnn' / 'summary.json')
    df = pd.DataFrame(method_rows(R, cnn, rec, world, nb))
    base = baselines(rec, world, nb, streams)
    df.to_csv(out / 'comparison_methods.csv', index=False)
    pd.DataFrame(base).T.rename_axis('reference').to_csv(out / 'comparison_baselines.csv')
    main_df = df[df.key != 'qlearning_v1'].reset_index(drop=True)
    fig_outcome(df, base, out); fig_cost(df, base, out); fig_prediction(main_df, cnn, out); fig_tradeoff(df, base, out); fig_pipeline(out)

    # step-by-step markdown table
    def fmt(v, kind):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '-'
        return {'pct': f'{100 * v:.0f}%', 'f2': f'{v:.2f}', 'f3': f'{v:.3f}', 'int': f'{int(v):,}'}[kind]
    lines = ['| Step | ' + ' | '.join(main_df.short) + ' |', '|---|' + '---|' * len(main_df)]
    steps = [('1. Input', 'input', None), ('2. What it predicts', 'predicts', None), ('3. Prediction error (MAE vs measured)', 'prediction_mae', 'f3'),
             ('4. How it suggests', 'suggests', None), ('5. Campaign success (ends low)', 'campaign_success', 'pct'),
             ('6. Measured label of recommendation', 'campaign_measured_final', 'f2'), ('7. Test prints per campaign', 'campaign_prints', 'f2'),
             ('8. Filament per campaign', 'campaign_material', 'f2'), ('9. False accepts', 'campaign_false_accept', 'pct'),
             ('10. Training', 'training', None)]
    for title, col, kind in steps:
        vals = [str(r[col]) if kind is None else fmt(r[col], kind) for _, r in main_df.iterrows()]
        lines.append(f'| {title} | ' + ' | '.join(vals) + ' |')
    lines += ['', '| Reference | success | measured label | prints | filament |', '|---|---|---|---|---|']
    for k, b in base.items():
        lines.append(f"| {k} | {100 * b['success']:.0f}% | {b['measured_final']:.2f} | {b['prints']:.2f} | {b['material']:.2f} |")
    (out / 'comparison_table.md').write_text('\n'.join(lines), encoding='utf-8')
    K.save_json(dict(methods=df.to_dict(orient='records'), baselines=base), out / 'summary.json')
    log('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
