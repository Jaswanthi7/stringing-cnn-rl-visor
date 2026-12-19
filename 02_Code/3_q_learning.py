# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 3_q_learning.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Method 3: tabular Q-learning (earlier schedule, corrected schedule, Double Q-learning) on the same retuning task.
# Inputs  : 03_Results/cnn/recipe_world.csv and the out-of-fold CNN predictions
# Outputs : 03_Results/qlearning/ (summary.json, Q-tables, campaigns, figures)
# Usage   : python 3_q_learning.py [--out DIR] [--seeds N] [--quick]
# ==================================================================================================
"""METHOD 3 - TABULAR Q-LEARNING: learn by trial and error which tuning move to make at every slicer recipe, and
read the learned table back as a stringing predictor.

In plain words
  A tuner stands at one of the 108 printed slicer recipes with r moves left (r = 10 ... 1; every move is one more
  test print). It can keep the recipe
  ('stay') or raise / lower one setting (retraction speed, retraction distance, nozzle temperature); the next print
  then uses the nearest printed recipe of the same nozzle in that direction (common.transition_table). A simulator
  says how much stringing that print has: world_severity in recipe_world.csv, a settings model trained out of fold
  on the CNN's verdicts only. The tuner is paid minus that amount. Q-learning keeps one number per
  (moves left, recipe, move) - the Q-table, 10 x 108 x 7 = 7,560 numbers - meaning "how good is this move here if
  I act well afterwards", and nudges one entry towards a better estimate after every simulated print.
  No measured (human) label is used for training or tuning; measured labels only score the results.
  The three settings changed together in the experiment, so nothing here is a causal effect of one setting.

The maths
  state (r, s)  r moves left, s = recipe 0..107;  move a in {stay, +/- speed, +/- distance, +/- temperature}
  next recipe   s' = nb[s, a];   reward R(s') = -sev(s') / 3,   sev = world_severity on the 0-3 rubric scale
  return        G = sum_{t=0}^{H-1} gamma^t R(s_{t+1}),   H = 10 moves, gamma = 0.9
  Bellman       Q*(1, s, a) = R(s'),   Q*(r, s, a) = R(s') + gamma max_a' Q*(r-1, s', a')   for r > 1
                (common.dp_plan solves this exactly: the yardstick, never the learner)
  Watkins Q-learning: after each simulated print (r, s, a, R, s') with step size alpha
                Q(r, s, a) <- Q(r, s, a) + alpha [ R + gamma max_a' Q(r-1, s', a') - Q(r, s, a) ]    r > 1
                Q(1, s, a) <- Q(1, s, a) + alpha [ R - Q(1, s, a) ]          (last move: no bootstrap)
  behaviour     epsilon-greedy: a random move with probability eps_k, else argmax_a Q(r, s, a), with
                eps_k = max(0.05, 1 - k / K_eps) in episode k; every episode starts at a uniformly random recipe.
  Double Q-learning (van Hasselt 2010): two tables A and B, behaviour greedy on A + B. Each update a fair coin
                picks the table to change; for A:  a* = argmax_a' A(r-1, s', a'),
                A(r, s, a) <- A(r, s, a) + alpha [ R + gamma B(r-1, s', a*) - A(r, s, a) ]    r > 1
                A(1, s, a) <- A(1, s, a) + alpha [ R - A(1, s, a) ]                           (A, B swapped otherwise)
                Choosing the next move with one table and valuing it with the other removes the upward bias that
                max over noisy estimates gives plain Q-learning (it can err slightly low instead). Its value table,
                used for the policy and the prediction below, is Q = (A + B) / 2.
  policy        P[r, s] = argmax_a Q(r, s, a)  (ties -> the first move, 'stay')
  prediction    with one move left there is no future term, so Q(1, s, a) -> R(nb[s, a]), hence
                predicted stringing of the next print = -3 Q(1, s, a).
  Note: every reward is negative, so the all-zero starting table is optimistic: an untried move looks best. Too
  little training leaves entries untried, and the greedy policy then picks moves it never tested. That is why the
  coverage (share of the 7,560 entries never updated) is reported.

Configurations (10 seeds each)
  v1         the original class project: 1,500 episodes, alpha 0.15, eps 1 -> 0.05 over the first 1,200 episodes
  corrected  20,000 episodes, alpha 0.5, eps over the first 14,000 episodes -> the headline 'Q-learning' result
  double     Double Q-learning with the corrected budget

Evaluation (common.py, identical for every method; the measured labels are used only here)
  plan       open-loop 10-move plan from every start recipe, scored on the measured label of the final recipe,
             plus the return gap to the exact optimum in the simulator (common.evaluate_plan):
             gap = mean over starts s0 of [ V*(H, s0) - G(greedy plan from s0) ] >= 0   (0 = optimal in the simulator)
  campaign   closed-loop tuning on the real prints: the CNN watches every print and a 'low' verdict stops the
             campaign (common.run_campaign with common.policy_chooser)
  predict    -3 Q(1, s, a) against the measured label of recipe nb[s, a], all pairs whose move changes the recipe

Outputs (--out): summary.json, campaigns.csv, suggestions.csv, seed_results.csv, sample_efficiency.csv,
  learning_curves.csv, q_table_corrected_seed0.npy, policy.npy, fig_q_*.png, log.txt

Usage (from 02_Code; CPU only, numpy - no GPU)
  python 3_q_learning.py                     # full run: 3 configurations x 10 seeds (well under a minute)
  python 3_q_learning.py --quick             # smoke test (2 seeds, short runs) -> 03_Results/_quick_qlearning
  python 3_q_learning.py --cnn-dir ../03_Results/_standin_cnn --out ../03_Results/_standin_qlearning
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common as K
import plotstyle as ps
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METHOD = 'Q-learning'
EPS_MIN = 0.05
CONFIGS = {
    'v1': dict(label='Q-learning, v1 settings', algo='q', episodes=1500, alpha=0.15, eps_episodes=1200),
    'corrected': dict(label='Q-learning (corrected)', algo='q', episodes=20000, alpha=0.5, eps_episodes=14000),
    'double': dict(label='Double Q-learning', algo='double', episodes=20000, alpha=0.5, eps_episodes=14000),
}
HEADLINE = 'corrected'
SNAPSHOTS = (100, 250, 500, 1000, 2500, 5000, 10000, 20000)
MA_WINDOW = 200
PLAN_KEYS = ('measured_final', 'success', 'path_cost', 'return_gap')
CAMPAIGN_KEYS = ('success', 'measured_final', 'prints', 'material', 'false_accept', 'campaigns')
log = K.log


class Tee:
    """Console output to the screen and to log.txt."""

    # Copy everything printed to the console into a log file as well.
    def __init__(self, path):
        self.stdout, self.file = sys.stdout, open(path, 'w', encoding='utf-8')

    # Write text to the console and to the log file.
    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    # Flush both the console and the log file.
    def flush(self):
        self.stdout.flush()
        self.file.flush()

    # Pass any other attribute through to the real console.
    def __getattr__(self, name):
        return getattr(self.stdout, name)


# ------------------------------------------------------------------ simulator and yardstick
def load_context(cnn_dir: Path) -> dict:
    """Everything the learner and the scorer need. The learner itself only ever sees sev and nb."""
    rec = K.load_recipes()
    world = K.load_world(cnn_dir)
    assert (world.recipe.to_numpy() == rec.recipe.to_numpy()).all(), 'recipe_world.csv is not in load_recipes() order'
    verdict = K.cnn_recipe_verdicts(rec, cnn_dir=cnn_dir)
    if not np.allclose(verdict, world.cnn_verdict.to_numpy(float), atol=1e-6):
        log('WARNING: cnn_verdict in recipe_world.csv differs from oof_run_predictions.csv')
    nb, _ = K.transition_table(rec)
    sev, measured = world.world_severity.to_numpy(float), world.measured.to_numpy(float)
    P_opt, V_opt = K.dp_plan(sev, nb)
    return dict(rec=rec, world=world, nb=nb, sev=sev, measured=measured, P_opt=P_opt, V_opt=V_opt,
                Q_opt=optimal_q(sev, nb, V_opt), streams=K.LayerStreams(rec, cnn_dir=cnn_dir))


def optimal_q(sev, nb, V_opt):
    """Exact Q*(r, s, a) from the dynamic-programming values (diagnostic only)."""
    R = -np.asarray(sev, float)[nb] / 3
    Q = np.zeros((K.H + 1,) + nb.shape)
    for r in range(1, K.H + 1):
        Q[r] = R + (K.GAMMA * V_opt[r - 1][nb] if r > 1 else 0)
    return Q


def simulator_name(world):
    """Which settings model's out-of-fold prediction is the simulator (world_severity)."""
    same = [c[5:] for c in world.columns if c.startswith('pred_') and np.allclose(world[c], world.world_severity)]
    return same[0] if same else 'unknown'


# ------------------------------------------------------------------ the learner
def epsilon(episode, eps_episodes):
    return max(EPS_MIN, 1 - episode / eps_episodes)


def watkins_update(Q, r, s, a, R, s2, alpha):
    """Q(r,s,a) += alpha [R + gamma max_a' Q(r-1,s',a') - Q(r,s,a)]; the last move (r = 1) has no future term."""
    target = R + K.GAMMA * Q[r - 1, s2].max() if r > 1 else R
    Q[r, s, a] += alpha * (target - Q[r, s, a])


def double_update(QA, QB, r, s, a, R, s2, alpha, update_a):
    """Double Q-learning: the table being updated picks the best next move, the other table values it."""
    U, O = (QA, QB) if update_a else (QB, QA)
    target = R + K.GAMMA * O[r - 1, s2, U[r - 1, s2].argmax()] if r > 1 else R
    U[r, s, a] += alpha * (target - U[r, s, a])


def greedy_policy(Q):
    """P[r, s] = argmax_a Q(r, s, a); row 0 (no moves left) is unused."""
    P = Q.argmax(axis=2)
    P[0] = 0
    return P


def train(sev, nb, cfg, seed, snapshots=()):
    """One training run in the simulator (Q-learning or Double Q-learning, epsilon-greedy behaviour).
    Returns the value table Q (Double: (A + B) / 2), how often every entry was updated, the discounted return of
    every training episode and greedy-policy snapshots {episodes trained: P}."""
    rng = np.random.default_rng(seed)
    n, n_a = nb.shape
    E, alpha, double = cfg['episodes'], cfg['alpha'], cfg['algo'] == 'double'
    reward = -np.asarray(sev, float) / 3
    QA = np.zeros((K.H + 1, n, n_a))
    QB = np.zeros_like(QA)                               # second table, used by Double Q-learning only
    visits = np.zeros(QA.shape, np.int64)
    returns = np.zeros(E)
    starts, u = rng.integers(n, size=E), rng.random((E, K.H))          # all random numbers of the run, drawn up front
    random_move, coin = rng.integers(n_a, size=(E, K.H)), rng.random((E, K.H)) < .5
    discount = [K.GAMMA ** t for t in range(K.H)]
    marks, snaps = set(snapshots), {}
    for ep in range(E):
        eps, s, G = epsilon(ep, cfg['eps_episodes']), int(starts[ep]), 0.0
        for t in range(K.H):
            r = K.H - t
            if u[ep, t] < eps:
                a = int(random_move[ep, t])
            else:
                a = int((QA[r, s] + QB[r, s]).argmax() if double else QA[r, s].argmax())
            s2 = int(nb[s, a])
            R = reward[s2]
            if double:
                double_update(QA, QB, r, s, a, R, s2, alpha, coin[ep, t])
            else:
                watkins_update(QA, r, s, a, R, s2, alpha)
            visits[r, s, a] += 1
            G += discount[t] * R
            s = s2
        returns[ep] = G
        if ep + 1 in marks:
            snaps[ep + 1] = greedy_policy(QA + QB)
    return dict(Q=(QA + QB) / 2 if double else QA, visits=visits, returns=returns, snaps=snaps)


# ------------------------------------------------------------------ scoring (measured labels enter only here)
def move_pairs(nb):
    """(recipe, move) pairs whose move changes the recipe: the pairs a next-print prediction is about."""
    return np.nonzero(nb != np.arange(len(nb))[:, None])


# Spearman rank correlation, or 0 when either input is constant.
def spearman(x, y):
    return float(stats.spearmanr(x, y)[0]) if np.std(x) > 0 and np.std(y) > 0 else 0.0


def prediction_metrics(Q, visits, ctx):
    """Predicted next-print stringing -3 Q(1, s, a) against the measured label of nb[s, a]: all pairs (the headline)
    and only the pairs training ever updated (an untried entry still holds its starting value 0)."""
    s, a = move_pairs(ctx['nb'])
    nxt = ctx['nb'][s, a]
    pred, y, tried = -3 * Q[1, s, a], ctx['measured'][nxt], visits[1, s, a] > 0
    return dict(mae_vs_measured=float(np.abs(pred - y).mean()), spearman_vs_measured=spearman(pred, y),
                mae_vs_simulator=float(np.abs(pred - ctx['sev'][nxt]).mean()),
                never_updated_pairs=float(1 - tried.mean()), n_pairs=int(len(s)),
                mae_vs_measured_tried=float(np.abs(pred - y)[tried].mean()) if tried.any() else np.nan,
                spearman_vs_measured_tried=spearman(pred[tried], y[tried]) if tried.sum() > 2 else np.nan,
                n_pairs_tried=int(tried.sum()))


def simulator_reference(ctx):
    """The simulator's own error on the same pairs: the best a table that learned it perfectly could do."""
    s, a = move_pairs(ctx['nb'])
    nxt = ctx['nb'][s, a]
    sim, y = ctx['sev'][nxt], ctx['measured'][nxt]
    return dict(mae_vs_measured=float(np.abs(sim - y).mean()), spearman_vs_measured=spearman(sim, y))


def coverage(visits):
    """Share of the H x 108 x 7 table entries (r = 1..H) that training never updated."""
    v = visits[1:]
    return dict(never_updated=float((v == 0).mean()), never_updated_last_move=float((v[0] == 0).mean()),
                median_updates=float(np.median(v)), entries=int(v.size))


def plan_metrics(P, Q, ctx):
    """common.evaluate_plan plus two diagnostics against the exact optimum Q*."""
    out = K.evaluate_plan(P, ctx['nb'], ctx['sev'], ctx['measured'], ctx['V_opt'])
    r, s = np.arange(1, K.H + 1)[:, None], np.arange(len(ctx['sev']))[None, :]
    out['optimal_move_share'] = float((ctx['Q_opt'][r, s, P[1:]] >= ctx['V_opt'][1:] - 1e-9).mean())
    out['q_mae_vs_optimal'] = float(np.abs(Q[1:] - ctx['Q_opt'][1:]).mean())
    return out


# Run one closed-loop tuning campaign from every start recipe with the greedy policy P.
def campaigns(P, ctx):
    chooser = K.policy_chooser(P, ctx['nb'])
    return [K.run_campaign(s, chooser, ctx['streams'], ctx['measured']) for s in range(len(ctx['sev']))]


# Episode counts at which the Q-table is evaluated (sample-efficiency curve), ending at the last episode.
def snapshot_list(episodes):
    return [e for e in SNAPSHOTS if e < episodes] + [episodes]


def run_config(name, cfg, ctx, seeds):
    """Train and score one configuration for every seed."""
    per_seed, camp_rows, eff_rows, returns, seed0 = [], [], [], [], None
    for seed in range(seeds):
        t0 = time.time()
        res = train(ctx['sev'], ctx['nb'], cfg, seed, snapshot_list(cfg['episodes']))
        secs = time.time() - t0
        P = greedy_policy(res['Q'])
        rows = campaigns(P, ctx)
        scores = dict(seed=seed, seconds=secs, plan=plan_metrics(P, res['Q'], ctx), campaign=K.campaign_summary(rows),
                      prediction=prediction_metrics(res['Q'], res['visits'], ctx), coverage=coverage(res['visits']))
        per_seed.append(scores)
        camp_rows += [dict(seed=seed, **row) for row in rows]
        eff_rows += [dict(config=name, seed=seed, episodes=e,
                          **K.evaluate_plan(Pe, ctx['nb'], ctx['sev'], ctx['measured'], ctx['V_opt']))
                     for e, Pe in res['snaps'].items()]
        returns.append(res['returns'])
        if seed == 0:
            seed0 = dict(Q=res['Q'], P=P, visits=res['visits'])
        log(f'{name:>9} seed {seed}: {secs:4.1f} s | plan success {scores["plan"]["success"]:.3f}, '
            f'return gap {scores["plan"]["return_gap"]:.4f} | campaign success {scores["campaign"]["success"]:.3f} | '
            f'table never updated {scores["coverage"]["never_updated"]:.3f}')
    return dict(per_seed=per_seed, campaigns=camp_rows, eff=pd.DataFrame(eff_rows), returns=np.array(returns), seed0=seed0)


# ------------------------------------------------------------------ summaries
def clean(d):
    """numpy -> float, NaN (e.g. the SD of a single seed) -> None, so summary.json stays valid JSON."""
    return {k: (None if pd.isna(v) else float(v)) for k, v in d.items()}


# Mean and sample SD over seeds of a list of result dictionaries.
def mean_sd(dicts):
    d = pd.DataFrame(dicts)
    return clean(d.mean().to_dict()), clean(d.std(ddof=1).to_dict())       # SD over seeds (sample SD)


# Summarise one Q-learning configuration: settings, timing, plans, campaigns, forecasts and table coverage.
def config_summary(cfg, res):
    secs = [p['seconds'] for p in res['per_seed']]
    out = dict(label=cfg['label'], algorithm='Double Q-learning' if cfg['algo'] == 'double' else 'Watkins Q-learning',
               episodes=cfg['episodes'], alpha=cfg['alpha'], eps_episodes=cfg['eps_episodes'], eps_min=EPS_MIN,
               seeds=len(secs), seconds_total=float(np.sum(secs)), seconds_per_seed=float(np.mean(secs)),
               parameters=int(K.H * res['seed0']['Q'].shape[1] * res['seed0']['Q'].shape[2] * (2 if cfg['algo'] == 'double' else 1)))
    for part in ('plan', 'campaign', 'prediction', 'coverage'):
        out[part], out[part + '_sd'] = mean_sd([p[part] for p in res['per_seed']])
    out['campaign']['campaigns'] = int(out['campaign']['campaigns'])
    out['prediction']['n_pairs'] = int(out['prediction']['n_pairs'])
    out['coverage']['entries'] = int(out['coverage']['entries'])
    return out


# Mean and SD of return gap, success and final label per configuration and episode count.
def efficiency_summary(eff):
    g = eff.groupby(['config', 'episodes'])[['return_gap', 'success', 'measured_final']]
    m, sd = g.mean(), g.std(ddof=1)
    return {c: dict(episodes=[int(e) for e in m.loc[c].index], return_gap=m.loc[c].return_gap.tolist(),
                    return_gap_sd=[None if pd.isna(v) else float(v) for v in sd.loc[c].return_gap],   # None: 1 seed
                    success=m.loc[c].success.tolist(),
                    measured_final=m.loc[c].measured_final.tolist()) for c in m.index.get_level_values(0).unique()}


# Assemble the summary.json of the headline (corrected) configuration with all references.
def build_summary(cfgs, results, summaries, ctx, dp, sim_ref, seconds_all, fallbacks, a):
    head, hc = summaries[HEADLINE], cfgs[HEADLINE]
    pred = head['prediction']
    return dict(
        method=METHOD,
        prediction=dict(mae_vs_measured=pred['mae_vs_measured'], spearman_vs_measured=pred['spearman_vs_measured'],
                        n_pairs=pred['n_pairs'],
                        what=('Predicted stringing of the next print = -3 Q(1, s, a) from the corrected Q-table, scored '
                              'against the measured rubric label of recipe nb[s, a] over every (recipe, move) pair whose '
                              f'move changes the recipe; mean over {head["seeds"]} seeds. Entries training never updated '
                              'still hold 0 and count as predicting no stringing; *_tried = updated pairs only'),
                        mae_vs_measured_tried=pred['mae_vs_measured_tried'],
                        spearman_vs_measured_tried=pred['spearman_vs_measured_tried'],
                        n_pairs_tried=pred['n_pairs_tried'], never_updated_pairs=pred['never_updated_pairs'],
                        mae_vs_simulator=pred['mae_vs_simulator'], simulator_itself=sim_ref),
        plan={k: head['plan'][k] for k in PLAN_KEYS},
        campaign={k: head['campaign'][k] for k in CAMPAIGN_KEYS},
        training=dict(seconds=head['seconds_total'], episodes=hc['episodes'], seeds=head['seeds'],
                      parameters=head['parameters'], seconds_per_seed=head['seconds_per_seed'],
                      seconds_all_configs=seconds_all, alpha=hc['alpha'], eps_episodes=hc['eps_episodes'],
                      eps_min=EPS_MIN, device='cpu (numpy)'),
        plan_sd={k: head['plan_sd'][k] for k in PLAN_KEYS},
        campaign_sd={k: head['campaign_sd'][k] for k in CAMPAIGN_KEYS if k != 'campaigns'},
        prediction_sd={k: head['prediction_sd'][k] for k in ('mae_vs_measured', 'spearman_vs_measured')},
        coverage={c: dict(never_updated=s['coverage']['never_updated'], never_updated_sd=s['coverage_sd']['never_updated'],
                          never_updated_last_move=s['coverage']['never_updated_last_move']) for c, s in summaries.items()},
        configs=summaries,
        sample_efficiency=efficiency_summary(pd.concat([results[c]['eff'] for c in cfgs])),
        optimal_dp=dp,
        reference=dict(start_measured_mean=float(ctx['measured'].mean()),
                       start_low_share=float((K.label_class(ctx['measured']) == 0).mean()),
                       optimal_expected_return=float(ctx['V_opt'][K.H].mean())),
        simulator=simulator_name(ctx['world']), horizon=K.H, gamma=K.GAMMA, actions=K.ACTIONS,
        policy_file='policy.npy (corrected, seed 0; P[r, s] = move index with r moves left)',
        suggestion_rule=('suggested_move = first move of the 10-move plan, P[10, s], corrected seed 0; a move that '
                         'leaves the recipe unchanged (no printed recipe in that direction) is reported as stay. '
                         'predicted_stringing_next = -3 Q(1, s, move); if that entry was never updated, the most-updated '
                         'last-move entry landing on the same recipe'),
        suggestion_prediction_fallbacks=int(fallbacks),
        sd='sample SD over seeds (ddof = 1)', cnn_dir=str(a.cnn_dir), quick=bool(a.quick))


def table_estimate(Q, visits, nb, s, a):
    """The table's stringing estimate for the print after move a at recipe s: -3 Q(1, s, a). If that entry was never
    updated it still holds 0, so use the most-updated last-move entry that lands on the same recipe instead (every
    entry landing on recipe j estimates the same reward -sev(j)/3). Returns (estimate, used_fallback)."""
    if visits[1, s, a] > 0:
        return float(-3 * Q[1, s, a]), False
    land = np.argwhere(nb == nb[s, a])
    v = visits[1][land[:, 0], land[:, 1]]
    if v.max() == 0:
        return np.nan, True
    k = land[v.argmax()]
    return float(-3 * Q[1, k[0], k[1]]), True


def suggestions(ctx, Q, P, visits):
    """One row per recipe: the move the plan makes first and the table's prediction for the next print."""
    rec, nb, measured = ctx['rec'], ctx['nb'], ctx['measured']
    rows, fallbacks = [], 0
    for s in range(len(rec)):
        a = int(P[K.H, s])
        if int(nb[s, a]) == s:
            a = 0                                      # no printed recipe in that direction: the move is a stay
        j = int(nb[s, a])
        pred, fell_back = table_estimate(Q, visits, nb, s, a)
        fallbacks += fell_back
        rows.append({'recipe': rec.recipe.iat[s], 'nozzle_mm': float(rec[K.NOZZLE].iat[s]),
                     **{f'{K.SHORT[c]}_now': float(rec[c].iat[s]) for c in K.SETTINGS},
                     'cnn_verdict_now': float(ctx['world'].cnn_verdict.iat[s]), 'suggested_move': K.ACTIONS[a],
                     **{f'{K.SHORT[c]}_next': float(rec[c].iat[j]) for c in K.SETTINGS},
                     'predicted_stringing_next': pred, 'measured_next': float(measured[j])})
    return pd.DataFrame(rows), fallbacks


# One row per configuration and seed with its plan, campaign and coverage results.
def seed_table(results):
    rows = []
    for c, res in results.items():
        for p in res['per_seed']:
            rows.append(dict(config=c, seed=p['seed'], seconds=p['seconds'],
                             **{f'{part}_{k}': v for part in ('plan', 'campaign', 'prediction', 'coverage')
                                for k, v in p[part].items()}))
    return pd.DataFrame(rows)


# Moving-average training return per configuration and episode, for the learning-curve CSV.
def learning_table(results):
    parts = []
    for c, res in results.items():
        R = res['returns']
        parts.append(pd.DataFrame(dict(config=c, episode=np.arange(1, R.shape[1] + 1), return_mean=R.mean(0),
                                       return_sd=R.std(0, ddof=1) if len(R) > 1 else np.nan)))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ figures
def legend_label(cfg):
    return f"{cfg['label']}: {cfg['episodes']:,} episodes, α {cfg['alpha']}, ε decays over {cfg['eps_episodes']:,}"


# Moving average of width w along the last axis.
def moving_average(x, w):
    c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,)), x], axis=-1), axis=-1)
    return (c[..., w:] - c[..., :-w]) / w


# Indices of the recipes printed with the given nozzle diameter (default 0.4 mm).
def nozzle_rows(rec, nozzle=0.4):
    return np.flatnonzero(np.isclose(rec[K.NOZZLE].to_numpy(float), nozzle))


# Plot training return against episodes for each configuration, with the DP optimum as reference.
def fig_learning_curve(cfgs, results, ctx, out):
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for k, (name, cfg) in enumerate(cfgs.items()):
        R = results[name]['returns']
        w = min(MA_WINDOW, R.shape[1])
        ma, x = moving_average(R, w), np.arange(w, R.shape[1] + 1)
        m = ma.mean(0)
        ax.plot(x, m, color=ps.SERIES[k], lw=1.6, label=legend_label(cfg))
        if len(R) > 1:
            sd = ma.std(0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=ps.SERIES[k], alpha=.15, lw=0)
    best = float(ctx['V_opt'][K.H].mean())
    ax.axhline(best, color=ps.INK2, lw=1, ls='--')
    ax.text(MA_WINDOW * 1.05, best + .03, 'optimal plan (dynamic programming)', va='bottom', fontsize=8, color=ps.INK2)
    ax.set(xscale='log', xlabel=f'Training episode (log scale; {MA_WINDOW}-episode moving average)',
           ylabel='Discounted return per episode\n(reward −stringing/3 per print)',
           title='Training return in the simulator (mean ± SD over seeds)')
    ax.legend(loc='upper left', bbox_to_anchor=(0, .8), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'fig_q_learning_curve.png')
    plt.close(fig)


# Plot return gap and plan success against training episodes for each configuration.
def fig_sample_efficiency(cfgs, results, dp, out):
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for k, name in enumerate(cfgs):
        g = results[name]['eff'].groupby('episodes')
        for ax, col, scale in zip(axs, ['return_gap', 'success'], [1, 100]):
            m, sd = g[col].mean() * scale, g[col].std(ddof=1).fillna(0) * scale
            ax.plot(m.index, m, color=ps.SERIES[k], marker='o', ms=3.5, lw=1.6, label=cfgs[name]['label'])
            ax.fill_between(m.index, m - sd, m + sd, color=ps.SERIES[k], alpha=.15, lw=0)
    axs[0].set(xscale='log', xlabel='Training episodes (log scale)',
               ylabel='Return gap to the optimal plan\n(reward −stringing/3 per print)',
               ylim=(0, None), title='Simulator: gap to the optimum')
    axs[1].axhline(dp['plan']['success'] * 100, color=ps.INK2, lw=1, ls='--')
    axs[1].text(100, dp['plan']['success'] * 100 + 1, 'optimal plan (dynamic programming)', fontsize=8, color=ps.INK2,
                va='bottom')
    axs[1].set(xscale='log', xlabel='Training episodes (log scale)', ylim=(0, 100),
               ylabel='Plans ending on a measured-low recipe (%)', title='Real prints: plan success')
    axs[0].legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'fig_q_sample_efficiency.png')
    plt.close(fig)


# Heat map of the learned Q-table (0.4 mm recipes x moves) read as predicted next-print stringing.
def fig_table_heatmap(ctx, seed0, alpha, out):
    rec, nb = ctx['rec'], ctx['nb']
    sub = nozzle_rows(rec)
    order = sub[np.argsort(ctx['sev'][sub], kind='stable')]
    M = -3 * seed0['Q'][1, order]
    no_move = nb[order] == order[:, None]
    no_move[:, 0] = False                                   # 'stay' is a real choice, not a missing move
    untried = (seed0['visits'][1, order] == 0) & ~no_move
    fig, ax = plt.subplots(figsize=(7.6, 0.165 * len(order) + 1.9))
    im = ax.imshow(np.where(no_move | untried, np.nan, M), cmap=ps.BLUES.with_extremes(bad='#f1f1f1'), vmin=0, vmax=3,
                   aspect='auto', interpolation='nearest')
    for i in range(len(order)):
        for j in range(M.shape[1]):
            if no_move[i, j]:
                txt, col = 'same', ps.INK2
            elif untried[i, j]:
                txt, col = 'untried', ps.ORANGE
            else:
                txt, col = f'{M[i, j]:.2f}', 'white' if M[i, j] > 1.65 else ps.INK
            ax.text(j, i, txt, ha='center', va='center', fontsize=5.8, color=col)
    ax.set_xticks(range(len(K.ACTIONS)), [m.replace(' ', '\n', 1) for m in K.ACTIONS], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [rec.recipe.iat[s] for s in order], fontsize=6)
    ax.set_ylabel('0.4 mm nozzle recipes, sorted by simulator stringing (cleanest at top)')
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.045, pad=.02, shrink=.6)
    cb.set_label('Predicted stringing of the next print (0 none … 3 severe)')
    cb.outline.set_visible(False)
    ax.set_title('Q-table read as a stringing predictor, −3 Q(1, s, a) (corrected, seed 0)', pad=12)
    fig.text(.01, .004, '"same": no printed recipe in that direction, so the move repeats the recipe.   '
                        '"untried": never updated in training (the entry still holds 0).\n'
                        f'Each update closes {alpha:.0%} of the remaining gap to its target (α = {alpha:g}), so rarely '
                        'visited cells still read low.', fontsize=7.5, color=ps.INK2, va='bottom')
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(out / 'fig_q_table_heatmap.png')
    plt.close(fig)


# Scatter of next-print stringing predicted from the Q-table against the measured label.
def fig_prediction(results, summaries, ctx, out):
    nb, measured = ctx['nb'], ctx['measured']
    s, a = move_pairs(nb)
    y = measured[nb[s, a]]
    jitter = np.random.default_rng(0).uniform(-.18, .18, len(y))
    names = [c for c in ('v1', HEADLINE) if c in results]
    fig, axs = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.5), sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axs[0], names):
        r0, sm = results[name]['seed0'], summaries[name]
        pred, never = -3 * r0['Q'][1, s, a], r0['visits'][1, s, a] == 0
        ax.plot([0, 3], [0, 3], color=ps.INK2, lw=1, ls='--', label='prediction = measured')
        ax.scatter(y[~never] + jitter[~never], pred[~never], s=11, color=ps.BLUE, alpha=.35, lw=0,
                   label='pair tried in training')
        ax.scatter(y[never] + jitter[never], pred[never], s=13, color=ps.ORANGE, alpha=.8, lw=0,
                   label='never tried (entry still 0)')
        levels = np.unique(y)
        ax.scatter(levels, [pred[y == v].mean() for v in levels], marker='D', s=34, color=ps.INK, zorder=4,
                   label='mean prediction')
        ax.text(.02, .98, f'mean ± SD over {sm["seeds"]} seeds\n'
                          f'all {sm["prediction"]["n_pairs"]} pairs:  {prediction_text(sm, "")}\n'
                          f'tried pairs only:  {prediction_text(sm, "_tried")}',
                transform=ax.transAxes, va='top', fontsize=8, color=ps.INK2, linespacing=1.5)
        ax.set(xlabel='Measured stringing of the next recipe (rubric 0–3)', xticks=range(4), xlim=(-.4, 3.4),
               ylim=(-.1, 3.45), title=f'{sm["label"]}, {sm["episodes"]:,} episodes (points: seed 0)')
    axs[0, 0].set_ylabel('Predicted next-print stringing, −3 Q(1, s, a)')
    axs[0, 0].legend(loc='upper left', bbox_to_anchor=(0, .8), fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / 'fig_q_prediction.png')
    plt.close(fig)


def prediction_text(sm, suffix):
    """'MAE 0.491 ± 0.004, Spearman 0.765 ± 0.010' from a configuration summary."""
    parts = []
    for name, key in (('MAE', 'mae_vs_measured'), ('Spearman', 'spearman_vs_measured')):
        m, sd = sm['prediction'][key + suffix], sm['prediction_sd'][key + suffix]
        parts.append(f'{name} {m:.3f}' + (f' ± {sd:.3f}' if sd is not None else '') if m is not None else f'{name} n/a')
    return ', '.join(parts)


# Draw the 10-move plans of the earlier and corrected schedules on the settings map.
def fig_policy_map(results, summaries, ctx, out):
    rec, nb, measured = ctx['rec'], ctx['nb'], ctx['measured']
    sub = nozzle_rows(rec)
    xcol, ycol = K.SETTINGS[1], K.SETTINGS[2]
    x, y, cls = rec[xcol].to_numpy(float), rec[ycol].to_numpy(float), K.label_class(measured)
    names = [c for c in ('v1', HEADLINE) if c in results]
    fig, axs = plt.subplots(1, len(names), figsize=(6.0 * len(names), 4.9), sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axs[0], names):
        P = results[name]['seed0']['P']
        ends = np.array([K.rollout(P, nb, s0)[-1] for s0 in sub])
        for s0, f in zip(sub, ends):
            if f != s0:
                ax.annotate('', xy=(x[f], y[f]), xytext=(x[s0], y[s0]),
                            arrowprops=dict(arrowstyle='->', color=ps.INK2, lw=.7, alpha=.5, shrinkA=4, shrinkB=5))
        for c, col in enumerate(ps.CLASS_COLORS):
            m = sub[cls[sub] == c]
            ax.scatter(x[m], y[m], s=40, color=col, edgecolor='white', linewidth=1, zorder=3)
        u, cnt = np.unique(ends, return_counts=True)
        ax.scatter(x[u], y[u], s=45 + 22 * cnt, facecolor='none', edgecolor=ps.ORANGE, linewidth=1.3, zorder=4)
        ok = int((K.label_class(measured[ends]) == 0).sum())
        ax.text(.02, .03, f'{ok} of {len(sub)} plans end on a measured-low recipe', transform=ax.transAxes,
                fontsize=8, color=ps.INK2)
        ax.set(xlabel=xcol, title=f'{summaries[name]["label"]}, {summaries[name]["episodes"]:,} episodes (seed 0)')
    handles = [Line2D([], [], ls='', marker='o', ms=7, mfc=col, mec='white', label=f'measured {cname}')
               for col, cname in zip(ps.CLASS_COLORS, K.CLASSES)]
    handles.append(Line2D([], [], ls='', marker='o', ms=10, mfc='none', mec=ps.ORANGE, mew=1.3,
                          label='end of a 10-move plan\n(ring grows with the starts)'))
    handles.append(Line2D([], [], color=ps.INK2, lw=.8, label='start → end (0.4 mm nozzle)'))
    axs[0, 0].set_ylabel(ycol)
    axs[0, 0].legend(handles=handles, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / 'fig_q_policy_map.png')
    plt.close(fig)


# ------------------------------------------------------------------ main
def configs(quick):
    cfgs = {k: dict(v) for k, v in CONFIGS.items()}
    if quick:
        for k in ('corrected', 'double'):
            cfgs[k].update(episodes=2000, eps_episodes=1400)
    return cfgs


# Table of plan and campaign results per configuration and for the DP optimum.
def results_table(summaries, dp):
    rows = {s['label']: dict(plan_success=s['plan']['success'], plan_final=s['plan']['measured_final'],
                             return_gap=s['plan']['return_gap'], optimal_moves=s['plan']['optimal_move_share'],
                             camp_success=s['campaign']['success'], camp_final=s['campaign']['measured_final'],
                             camp_prints=s['campaign']['prints'], pred_mae=s['prediction']['mae_vs_measured'],
                             pred_rho=s['prediction']['spearman_vs_measured'], never_updated=s['coverage']['never_updated'])
            for s in summaries.values()}
    rows['Optimal plan (DP)'] = dict(plan_success=dp['plan']['success'], plan_final=dp['plan']['measured_final'],
                                     return_gap=dp['plan']['return_gap'], optimal_moves=1.0,
                                     camp_success=dp['campaign']['success'], camp_final=dp['campaign']['measured_final'],
                                     camp_prints=dp['campaign']['prints'])
    return pd.DataFrame(rows).T


# Train every configuration over all seeds, evaluate it and write results, tables and figures.
def run(a, out):
    ps.apply()
    cfgs = configs(a.quick)
    log(f'Method 3 - tabular Q-learning | CNN folder {a.cnn_dir} | output {out} | {a.seeds} seeds'
        f'{" | QUICK smoke test" if a.quick else ""}')
    ctx = load_context(Path(a.cnn_dir))
    log(f'Simulator: world_severity ({simulator_name(ctx["world"])}), range {ctx["sev"].min():.2f}-{ctx["sev"].max():.2f}; '
        f'{len(ctx["sev"])} recipes, {len(K.ACTIONS)} moves, {len(move_pairs(ctx["nb"])[0])} (recipe, move) pairs change the recipe')
    dp_rows = campaigns(ctx['P_opt'], ctx)
    dp = dict(plan=K.evaluate_plan(ctx['P_opt'], ctx['nb'], ctx['sev'], ctx['measured'], ctx['V_opt']),
              campaign=K.campaign_summary(dp_rows))
    log(f'Optimal plan (DP on the simulator): plan success {dp["plan"]["success"]:.3f}, '
        f'campaign success {dp["campaign"]["success"]:.3f}')
    t0 = time.time()
    results = {name: run_config(name, cfg, ctx, a.seeds) for name, cfg in cfgs.items()}
    seconds_all = time.time() - t0
    summaries = {name: config_summary(cfgs[name], results[name]) for name in cfgs}
    sim_ref = simulator_reference(ctx)
    head = results[HEADLINE]['seed0']
    sugg, fallbacks = suggestions(ctx, head['Q'], head['P'], head['visits'])
    summary = build_summary(cfgs, results, summaries, ctx, dp, sim_ref, seconds_all, fallbacks, a)

    K.save_json(summary, out / 'summary.json')
    pd.DataFrame(results[HEADLINE]['campaigns']).to_csv(out / 'campaigns.csv', index=False)
    sugg.to_csv(out / 'suggestions.csv', index=False)
    seed_table(results).to_csv(out / 'seed_results.csv', index=False)
    pd.concat([results[c]['eff'] for c in cfgs], ignore_index=True).to_csv(out / 'sample_efficiency.csv', index=False)
    learning_table(results).to_csv(out / 'learning_curves.csv', index=False)
    np.save(out / 'q_table_corrected_seed0.npy', head['Q'])
    np.save(out / 'policy.npy', head['P'])

    fig_learning_curve(cfgs, results, ctx, out)
    fig_sample_efficiency(cfgs, results, dp, out)
    fig_table_heatmap(ctx, head, cfgs[HEADLINE]['alpha'], out)
    fig_prediction(results, summaries, ctx, out)
    fig_policy_map(results, summaries, ctx, out)

    pd.set_option('display.width', 200)
    log(f'Results, mean over {a.seeds} seeds (plan = open-loop 10 moves; camp = closed-loop campaign; '
        f'pred = -3 Q(1,s,a) vs measured):\n' + results_table(summaries, dp).round(3).to_string())
    p = summaries[HEADLINE]['prediction']
    log(f'Prediction ({cfgs[HEADLINE]["label"]}): all {p["n_pairs"]} pairs MAE {p["mae_vs_measured"]:.3f}, Spearman '
        f'{p["spearman_vs_measured"]:.3f}; {p["n_pairs_tried"]:.0f} tried pairs only MAE {p["mae_vs_measured_tried"]:.3f}, '
        f'Spearman {p["spearman_vs_measured_tried"]:.3f}; simulator itself on all pairs MAE {sim_ref["mae_vs_measured"]:.3f}, '
        f'Spearman {sim_ref["spearman_vs_measured"]:.3f}')
    log(f'Suggestions: {fallbacks} of {len(sugg)} predictions taken from another entry landing on the same recipe '
        f'(own last-move entry never updated)')
    log(f'Training time: {seconds_all:.1f} s for all configurations; outputs in {out}')


# Command-line entry point.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cnn-dir', type=Path, default=K.CNN_DIR, help='folder with recipe_world.csv and the CNN outputs')
    ap.add_argument('--out', type=Path, default=None, help='results folder (default 03_Results/qlearning)')
    ap.add_argument('--seeds', type=int, default=None, help='seeds per configuration (default 10, quick 2)')
    ap.add_argument('--quick', action='store_true', help='smoke test: 2 seeds, 2,000-episode corrected/double runs')
    a = ap.parse_args()
    a.seeds = a.seeds or (2 if a.quick else 10)
    out = a.out or K.RESULTS / ('_quick_qlearning' if a.quick else 'qlearning')
    out.mkdir(parents=True, exist_ok=True)
    tee = Tee(out / 'log.txt')
    sys.stdout = tee
    try:
        run(a, out)
    finally:
        sys.stdout = tee.stdout
        tee.file.close()


if __name__ == '__main__':
    main()
