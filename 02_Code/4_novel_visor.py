# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 4_novel_visor.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Novel method VISOR: SPRT early stopping of each test print, physics-monotone prior, Gaussian-process update and DP re-planning.
# Inputs  : 03_Results/cnn/ (layer-by-layer CNN probabilities, settings models)
# Outputs : 03_Results/novel/ (summary.json, campaigns, ablations, SPRT decisions, figures)
# Usage   : python 4_novel_visor.py [--out DIR] [--quick]
# ==================================================================================================
"""NOVEL METHOD - VISOR (Vision-Informed Sequential Optimal Retuning).

In one line: a closed-loop tuner that watches every test print through the CNN and stops a doomed print early,
starts from a physics-informed belief about stringing, updates that belief after every print and re-plans the
remaining tuning moves optimally.

Why: Q-learning and the DQN learn one fixed policy inside the simulator (the settings model) and then follow it.
A real tuning session gets new evidence after every print (the camera), so the plan should change when that evidence
disagrees with the simulator, and a print that is clearly stringing does not have to be finished.

Tuning problem (common.py): state = recipe s (108 printed recipes) with r moves left (r = 1..H, H = 10); 7 moves
(stay, +/- retraction speed, +/- retraction distance, +/- nozzle temperature) lead to nb[s, a], the nearest printed
recipe of the same nozzle in that direction; reward = -stringing(next)/3; discount gamma = 0.9.

1) Early abort: Wald's sequential probability ratio test (SPRT) on the CNN layer stream.
   While layer t is printed the CNN reports (p_low, p_med, p_high). Evidence of the layer for 'not low' vs 'low':
        e_t = kappa * ( log((p_med + p_high + 1e-3) / (p_low + 1e-3)) - c ),   counted only if progress_t >= pi0
        Lambda_t = e_1 + ... + e_t                                              (running sum over counted layers)
   ABORT the print ('not low') as soon as Lambda_t >= A, ACCEPT it early ('low') as soon as Lambda_t <= B, with
   Wald's thresholds for error rates alpha = beta = 0.05:
        A = log((1 - beta) / alpha) = +2.94,      B = log(beta / (1 - alpha)) = -2.94.
   If neither happens the print runs to the end and the usual full-print verdict is used (mean of later-half layers).
   kappa < 1 discounts the evidence because neighbouring layers are strongly correlated (Wald assumes independent
   observations), c shifts the low / not-low boundary and pi0 skips the first layers, where stringing has not formed.
   (kappa, c, pi0) are tuned by NESTED cross-validation over the recipe folds: for test fold f a grid search on the
   prints of the other four folds solves
        minimise  mean fraction of layers printed   subject to   agreement(SPRT decision, full-print CNN decision) >= 0.95
   (decisions are low vs not-low; no human label is used), and the winner is applied to the prints of fold f only.
   Verdict after an abort: class high if mean p_high > mean p_med over the counted layers, else medium; after an early
   accept: class low. Its severity is the expected label 0.5 p_low + 2 p_med + 3 p_high of those mean probabilities.
   Caveat: an early severity only sees the layers printed so far, so it is pulled toward the middle of the scale when
   the early layers are ambiguous (aborted prints look milder, accepted prints look worse than after a full print).
   summary['sprt']['early_severity'] compares the two, and summary.json counts how often the campaign's answer is then
   not the accepted print. A campaign ends at its first accepted print, so the GP update (3) and the 'better than the
   last verdict' tests (4 and the greedy ablation) only ever use the severities of not-low (mostly aborted) prints.

2) Physics-informed prior belief m(x) = pred_physics: monotone gradient boosting trained on the CNN verdicts of the
   other folds, constrained so that stringing can only fall with retraction speed and distance and only rise with
   nozzle temperature (oozing physics).

3) Bayesian update after every print: Gaussian-process regression on the prior's residual over the standardised
   settings z = (speed, distance, temperature) of the recipes of the same nozzle:
        mu(x) = m(x) + k(x, X) [K(X, X) + sigma^2 I]^-1 (y - m(X)),     clipped to [0, 3]
        k(x, x') = tau^2 exp(-|z - z'|^2 / (2 l^2))                       (RBF kernel)
   X = recipes printed so far in this campaign, y = their CNN verdicts (severity 0-3).
   sigma^2 = variance of (cnn_verdict - pred_physics) on the training folds (how wrong the prior is).
   Length-scale l and signal variance tau^2 = rho * sigma^2 minimise the out-of-fold error of predicting the residual
   of held-out recipes from the other recipes of the same nozzle (inner 4-fold CV inside the training folds).
   A campaign uses the hyper-parameters of its start recipe's fold.

4) Receding-horizon re-planning: after every print, exact dynamic programming on the current belief,
        V_0(s) = 0,   V_r(s) = max_a [ -mu(nb[s, a]) / 3 + gamma * V_{r-1}(nb[s, a]) ]      (no bootstrap at r = 1),
   is solved for r = moves left, and VISOR prints the recipe its first move leads to, nb[s, P_r(s)] with P_r(s) the
   maximising move (common.dp_plan; with r moves left only r more prints fit). No recipe is printed twice: if the plan
   says 'stay' or points to a printed recipe, VISOR tries the unprinted neighbour with the lowest mu if mu is below the
   last verdict, otherwise it stops. The campaign's answer is the printed recipe with the best verdict (common.py).

Evaluation (identical for every method, common.py): closed-loop campaigns from all 108 start recipes on the real,
out-of-fold camera streams, each scored on the MEASURED rubric label of its answer. Ablations: (a) no early abort,
(b) no Bayesian update (static DP on the prior), (c) no physics prior (world_severity as prior), (d) SPRT abort +
greedy one-step chooser. The SPRT alone is scored on all 124 prints. Measured labels are used ONLY for scoring.
The three settings changed together across the slicer conditions, so nothing here is a causal effect of one setting.

Outputs (--out): summary.json (VISOR in 'campaign', the four ablations in 'ablations', the SPRT alone in 'sprt'),
campaigns.csv (VISOR), campaigns_ablations.csv, suggestions.csv, sprt_prints.csv, fig_visor_*.png and log.txt.

Usage (from 02_Code, with PYTHONUTF8=1)
  python 4_novel_visor.py                                                    # full run -> 03_Results/novel
  python 4_novel_visor.py --quick --out <folder>                             # smoke test (< 60 s)
  python 4_novel_visor.py --cnn-dir ..\\03_Results\\_standin_cnn --out ..\\03_Results\\_standin_novel
"""
import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '4')           # CPU only and few threads: the GPU jobs keep the machine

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

METHOD = 'VISOR (Vision-Informed Sequential Optimal Retuning)'
ALPHA = BETA = 0.05
A_THR = float(np.log((1 - BETA) / ALPHA))       # Lambda >= A: abort, 'not low'
B_THR = float(np.log(BETA / (1 - ALPHA)))       # Lambda <= B: accept early, 'low'
EPS = 1e-3
AGREE_MIN = 0.95
PCOLS = ['p_low', 'p_medium', 'p_high']
SPRT_GRID = dict(kappa=[.02, .03, .05, .07, .1, .15, .2, .3, .5, .7, 1.],
                 c=[-3., -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 2.5, 3.],
                 pi0=[0., .1, .2, .3, .4, .5, .6])
SPRT_GRID_QUICK = dict(kappa=[.05, .1, .2, .5], c=[-1., 0., 1., 2.], pi0=[0., .3, .5])
GP_GRID = dict(ell=[.15, .25, .35, .5, .7, 1., 1.4, 2., 3.], rho=[.1, .25, .5, 1., 2., 4., 8.])
GP_GRID_QUICK = dict(ell=[.35, 1.], rho=[1., 4.])
CONFIGS = {'visor': 'VISOR (full)', 'no_abort': 'No early abort', 'no_update': 'No Bayesian update',
           'no_physics_prior': 'No physics prior', 'sprt_greedy': 'SPRT + greedy one-step'}
DECISIONS = {-1: ('accepted early (low)', ps.SERIES[0]), 1: ('aborted (not low)', ps.SERIES[1]),
             0: ('printed to the end', ps.SERIES[2])}
log = K.log


class Tee:
    """Copy everything printed to the console into log.txt."""

    # Copy everything printed to the console into a log file as well.
    def __init__(self, path):
        self.file, self.stdout = open(path, 'w', encoding='utf-8'), sys.stdout

    # Write text to the console and to the log file.
    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    # Flush both the console and the log file.
    def flush(self):
        self.stdout.flush()
        self.file.flush()


# ------------------------------------------------------------------ data: every print's CNN layer stream
def load_prints(rec, cnn_dir, model=K.PRIMARY_CNN):
    """All 124 prints: a table (recipe index, fold, layers, measured label, full-print CNN verdict) and their streams."""
    d = pd.read_csv(cnn_dir / 'all_layer_predictions.csv')
    d = d[d.model == model]
    fold = pd.read_csv(cnn_dir / 'run_folds.csv').set_index('run_id').fold
    runs = K.load_runs().set_index('run_id')
    index_of = {r: i for i, r in enumerate(rec.recipe)}
    rows, streams = [], []
    for run_id, g in d.groupby('run_id', sort=True):
        g = g.sort_values('layer')
        probs, prog = g[PCOLS].to_numpy(float), g.progress.to_numpy(float)
        full = K.full_print_verdict(probs, prog)
        rows.append(dict(run_id=run_id, s=index_of[runs.recipe[run_id]], fold=int(fold[run_id]), layers=len(g),
                         label=float(runs.label[run_id]), full_cls=full['cls'], full_sev=full['sev']))
        streams.append((probs, prog))
    prints = pd.DataFrame(rows)
    prints['mclass'] = K.label_class(prints.label)           # used only for scoring
    assert len(prints) == len(runs), 'missing layer streams'
    return prints, streams


# ------------------------------------------------------------------ 1) SPRT early abort
def log_ratio(probs):
    """Per-layer log odds of 'not low' vs 'low' from the CNN probabilities."""
    return np.log((probs[:, 1] + probs[:, 2] + EPS) / (probs[:, 0] + EPS))


def sprt_trace(probs, progress, theta):
    """Lambda over the counted layers -> (counted layer indices, Lambda, index of the decision or None, decision)."""
    idx = np.flatnonzero(progress >= theta['pi0'])
    lam = theta['kappa'] * np.cumsum(log_ratio(probs)[idx] - theta['c'])
    hit = np.flatnonzero((lam >= A_THR) | (lam <= B_THR))
    j = int(hit[0]) if len(hit) else None
    return idx, lam, j, 0 if j is None else (1 if lam[j] >= A_THR else -1)


def sprt_decide(probs, progress, theta):
    """-> (layers printed, verdict dict(cls, sev, p), decision: +1 abort, -1 early accept, 0 printed to the end)."""
    idx, lam, j, dec = sprt_trace(probs, progress, theta)
    if dec == 0:
        return len(probs), K.full_print_verdict(probs, progress), 0
    p = probs[idx[:j + 1]].mean(0)
    cls = 0 if dec < 0 else (2 if p[2] > p[1] else 1)
    return int(idx[j]) + 1, dict(cls=cls, sev=float(p @ K.CLASS_LABEL), p=p), dec


def sprt_grid(streams, grid):
    """Decision and fraction of layers printed for every (kappa, c, pi0) of the grid and every print (vectorised;
    the same arithmetic as sprt_trace)."""
    kap = np.asarray(grid['kappa'], float)[:, None, None]
    cc = np.asarray(grid['c'], float)[None, :, None]
    combos = [dict(kappa=float(k), c=float(c), pi0=float(p)) for p in grid['pi0'] for k in grid['kappa'] for c in grid['c']]
    dec, frac = np.zeros((len(combos), len(streams)), int), np.ones((len(combos), len(streams)))
    for i, (probs, prog) in enumerate(streams):
        l, d_all, f_all = log_ratio(probs), [], []
        for p0 in grid['pi0']:
            idx = np.flatnonzero(prog >= p0)
            lam = kap * np.cumsum(l[idx][None, None, :] - cc, axis=2)          # (kappa, c, counted layers)
            hit = (lam >= A_THR) | (lam <= B_THR)
            stopped, j = hit.any(2), hit.argmax(2)
            up = np.take_along_axis(lam, j[..., None], 2)[..., 0] >= A_THR
            d_all.append(np.where(stopped, np.where(up, 1, -1), 0).ravel())
            f_all.append(np.where(stopped, (idx[j] + 1) / len(probs), 1.).ravel())
        dec[:, i], frac[:, i] = np.concatenate(d_all), np.concatenate(f_all)
    return combos, dec, frac


def tune_sprt(combos, dec, frac, full_low, fold, agree_min=AGREE_MIN):
    """Nested CV: for each test fold, the cheapest (kappa, c, pi0) on the OTHER folds' prints whose low / not-low
    decision agrees with the full-print CNN decision on >= agree_min of them (fallback: the most agreeing one)."""
    agree = np.where(dec == 0, True, np.where(dec > 0, ~full_low, full_low))
    theta = {}
    for f in np.unique(fold):
        tr = fold != f
        fr, ag = frac[:, tr].mean(1), agree[:, tr].mean(1)
        ok = np.flatnonzero(ag >= agree_min)
        best = ok[np.lexsort((-ag[ok], fr[ok]))[0]] if len(ok) else int(np.lexsort((fr, -ag))[0])
        theta[int(f)] = dict(**combos[best], train_fraction=float(fr[best]), train_agreement=float(ag[best]),
                             train_prints=int(tr.sum()), constraint_met=bool(len(ok)))
    return theta


def make_stopper(theta, rfold):
    """common.run_campaign calls stopper(probs, progress, s); the thresholds come from recipe s's test fold."""
    # Stop a test print with the SPRT tuned on the other folds; return the stop time and the verdict.
    def stopper(probs, progress, s):
        t, v, _ = sprt_decide(probs, progress, theta[int(rfold[s])])
        return t, v
    return stopper


def sprt_standalone(prints, streams, theta):
    """The SPRT on its own on all 124 prints, each with its own fold's thresholds (scored on measured labels)."""
    res = [sprt_decide(p, g, theta[int(f)]) for (p, g), f in zip(streams, prints.fold)]
    d = prints.assign(layers_printed=[r[0] for r in res], decision=[r[2] for r in res],
                      cls=[r[1]['cls'] for r in res], sev=[r[1]['sev'] for r in res])
    d['fraction'] = d.layers_printed / d.layers
    low_m, low_s, low_f = d.mclass.eq(0), d.cls.eq(0), d.full_cls.eq(0)
    rate = lambda hit, base: float((hit & base).sum() / max(base.sum(), 1))
    agree = float((low_s == low_f).mean())
    early = {name: dict(prints=int(m.sum()), early_sev=float(d.sev[m].mean()) if m.any() else None,
                        full_print_sev=float(d.full_sev[m].mean()) if m.any() else None)
             for name, m in [('accepted_early', d.decision.eq(-1)), ('aborted', d.decision.eq(1))]}
    out = dict(alpha=ALPHA, beta=BETA, A=A_THR, B=B_THR, agreement_target=AGREE_MIN, n_prints=len(d),
               mean_fraction_printed=float(d.fraction.mean()),
               mean_fraction_by_measured_class={c: float(d.fraction[d.mclass == i].mean()) for i, c in enumerate(K.CLASSES)},
               prints_by_measured_class={c: int((d.mclass == i).sum()) for i, c in enumerate(K.CLASSES)},
               agreement_with_full_print=agree, agreement_with_full=agree,      # second name: read by 6_make_report.py
               early_severity=dict(**early, what='mean verdict severity of the prints stopped early (mean probabilities of '
                                   'the counted layers, as the campaigns use it) vs the full-print severity of the same prints'),
               accuracy_vs_measured=float((low_s == low_m).mean()),
               full_print_accuracy_vs_measured=float((low_f == low_m).mean()),
               false_abort_rate=rate(d.decision.eq(1), low_m), false_reject_rate=rate(~low_s, low_m),
               full_print_false_reject_rate=rate(~low_f, low_m),
               false_accept_rate=rate(low_s, ~low_m), full_print_false_accept_rate=rate(low_f, ~low_m),
               share_aborted=float(d.decision.eq(1).mean()), share_accepted_early=float(d.decision.eq(-1).mean()),
               share_printed_to_end=float(d.decision.eq(0).mean()),
               what='low vs not-low decisions; false abort = aborted early although measured low; false accept = '
                    'decided low although measured medium or high',
               thresholds_by_fold=theta)
    return d, out


# ------------------------------------------------------------------ 3) Gaussian-process belief update
def rbf(a, b, ell):
    return np.exp(-((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / (2 * ell ** 2))


def gp_residual(z_query, z_obs, r_obs, hp):
    """GP posterior mean of the prior's residual at z_query given residuals r_obs seen at z_obs."""
    if len(z_obs) == 0:
        return np.zeros(len(z_query))
    gram = hp['tau2'] * rbf(z_obs, z_obs, hp['ell']) + hp['sigma2'] * np.eye(len(z_obs))
    return hp['tau2'] * rbf(z_query, z_obs, hp['ell']) @ np.linalg.solve(gram, r_obs)


def belief(prior, z, noz, path, sev_obs, hp):
    """mu = prior + GP correction from the verdicts of the prints in `path` (recipes of that nozzle), clipped to 0-3."""
    prior, obs = np.asarray(prior, float), np.asarray(path, int)
    same = np.flatnonzero(noz == noz[obs[0]])
    mu = prior.copy()
    mu[same] = np.clip(prior[same] + gp_residual(z[same], z[obs], np.asarray(sev_obs, float) - prior[obs], hp), 0, 3)
    return mu


def cv_residual_mse(resid, z, noz, rfold, train, hp):
    """Inner CV inside the training folds: predict each fold's residuals from the other training folds (same nozzle)."""
    err = []
    for g in np.unique(rfold[train]):
        for n in np.unique(noz[train]):
            held = np.flatnonzero(train & (rfold == g) & (noz == n))
            seen = np.flatnonzero(train & (rfold != g) & (noz == n))
            if len(held):
                err.append((gp_residual(z[held], z[seen], resid[seen], hp) - resid[held]) ** 2)
    return float(np.concatenate(err).mean())


def tune_gp(resid, z, noz, rfold, grid):
    """Per test fold: sigma^2 = residual variance of the training folds; (l, rho) by the inner-CV residual error."""
    hp = {}
    for f in np.unique(rfold):
        train = rfold != f
        sigma2 = max(float(np.var(resid[train], ddof=1)), 1e-6)
        scores = [(cv_residual_mse(resid, z, noz, rfold, train, dict(ell=ell, tau2=rho * sigma2, sigma2=sigma2)), ell, rho)
                  for ell in grid['ell'] for rho in grid['rho']]
        mse, ell, rho = min(scores)
        hp[int(f)] = dict(ell=float(ell), rho=float(rho), tau2=float(rho * sigma2), sigma2=sigma2, cv_mse=mse,
                          prior_mse=float(np.mean(resid[train] ** 2)))
    return hp


# ------------------------------------------------------------------ 4) receding-horizon re-planning
def visor_chooser(prior, nb, z, noz, hp, rfold, update=True):
    """After each print: update the belief (GP), solve the DP for the moves left, take its first move; never print a
    recipe twice (fallback: best unprinted neighbour by belief if it beats the last verdict, else stop)."""
    # Pick the next recipe: update the belief with the verdicts so far (GP), then re-plan by dynamic programming.
    def choose(s, path, verdicts, moves_left):
        mu = belief(prior, z, noz, path, [v['sev'] for v in verdicts], hp[int(rfold[path[0]])]) if update else prior
        P, _ = K.dp_plan(mu, nb, horizon=int(moves_left))
        nxt = int(nb[s, P[int(moves_left), s]])
        if nxt != s and nxt not in path:
            return nxt
        cands = [int(j) for j in nb[s, 1:] if int(j) != s and int(j) not in path]
        if not cands:
            return s
        best = min(cands, key=lambda j: mu[j])
        return best if mu[best] < verdicts[-1]['sev'] else s
    return choose


# Run one VISOR campaign from each start recipe.
def run_campaigns(chooser, stopper, streams, measured, starts):
    return [K.run_campaign(s, chooser, streams, measured, stopper=stopper) for s in starts]


def summarise(rows, label):
    """common.campaign_summary + share of campaigns ended by an accepted print, and how often the answer (best
    verdict) is NOT that accepted print (possible when early verdicts have compressed severities)."""
    d = pd.DataFrame(rows)
    last = d.path.astype(str).str.split(';').str[-1].astype(int)
    return dict(label=label, **K.campaign_summary(rows), accepted=float(d.accepted.mean()),
                answer_not_accepted_print=int((d.accepted & (d.final != last)).sum()))


def suggestions_table(rec, world, nb, P, prior):
    """First move of the prior-based optimal plan for every recipe (before any print is seen)."""
    rows = []
    for i, r in rec.iterrows():
        a = int(P[K.H, i])
        j = int(nb[i, a])
        a = 0 if j == i else a
        nxt = rec.iloc[j]
        rows.append({'recipe': r.recipe, 'nozzle_mm': r[K.NOZZLE], **{f'{K.SHORT[c]}_now': r[c] for c in K.SETTINGS},
                     'cnn_verdict_now': float(world.cnn_verdict.iat[i]), 'suggested_move': K.ACTIONS[a],
                     **{f'{K.SHORT[c]}_next': nxt[c] for c in K.SETTINGS},
                     'predicted_stringing_next': float(prior[j]), 'measured_next': float(world.measured.iat[j])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def fig_sprt_traces(prints, streams, theta, out, per_class=4):
    """Lambda_t against print progress for a few prints of each measured class."""
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    cls, pick = prints.mclass.to_numpy(), []
    for c in range(3):                                    # evenly spaced prints of each measured class (display only)
        ids = np.flatnonzero(cls == c)
        pick += list(ids[np.unique(np.linspace(0, len(ids) - 1, min(per_class, len(ids))).round().astype(int))])
    for k in pick:
        probs, prog = streams[k]
        idx, lam, j, dec = sprt_trace(probs, prog, theta[int(prints.fold.iat[k])])
        end = len(lam) if j is None else j + 1
        x = np.r_[max(prog[idx[0]] - 1 / len(prog), 0), prog[idx[:end]]] * 100
        y = np.r_[0., lam[:end]]
        col = ps.CLASS_COLORS[cls[k]]
        ax.plot(x, y, color=col, lw=1.5, alpha=.95, zorder=3)
        if dec != 0:
            ax.plot(x[-1], y[-1], 'o', ms=5.5, color=col, mec='white', mew=.9, zorder=4)
    for thr, txt in [(A_THR, f'A = {A_THR:.2f}: abort (not low)'), (B_THR, f'B = {B_THR:.2f}: accept (low)')]:
        ax.axhline(thr, color=ps.INK2, ls='--', lw=1, zorder=2)
        ax.text(101, thr, txt, va='center', ha='left', fontsize=8, color=ps.INK2)
    pis = {}                                              # pi0 of each fold; explained in the legend (labels in the
    for f, th in sorted(theta.items()):                   # plot collide with each other and with the traces)
        pis.setdefault(th['pi0'], []).append(f)
    for p0 in pis:
        ax.axvline(p0 * 100, color=ps.INK2, ls=':', lw=1, zorder=1)
    pi_lab = (f'π₀ = {next(iter(pis)):.0%} (counting starts)' if len(pis) == 1 else
              'π₀ = ' + ', '.join(f'{p0:.0%} (fold {", ".join(map(str, fs))})' for p0, fs in sorted(pis.items())))
    handles = [Line2D([], [], color=c, lw=2, label=f'measured {n}') for c, n in zip(ps.CLASS_COLORS, K.CLASSES)]
    handles.append(Line2D([], [], ls='none', marker='o', color=ps.INK2, mec='white', label='decision (print stopped)'))
    handles.append(Line2D([], [], color=ps.INK2, ls=':', lw=1, label=pi_lab))
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8.5, bbox_to_anchor=(.5, 0), columnspacing=1.4)
    ax.set_xlim(0, 100)
    ax.set(xlabel='Print progress (% of layers printed)', ylabel='Evidence for "not low", Λ (log-likelihood ratio)',
           title=f'SPRT evidence while printing ({len(pick)} prints, out-of-fold CNN)')
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'fig_visor_sprt_traces.png')
    plt.close(fig)


def fig_stop_progress(d, out):
    """Where each of the 124 prints is stopped, and the decision shares, by measured class."""
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.1), sharey=True, gridspec_kw=dict(width_ratios=[1.55, 1]))
    rng = np.random.default_rng(0)
    for c in range(3):
        for dec, (_, col) in DECISIONS.items():
            m = (d.mclass == c) & (d.decision == dec)
            axs[0].scatter(d.fraction[m] * 100, c + rng.uniform(-.27, .27, m.sum()), s=24, color=col, alpha=.85,
                           edgecolor='white', linewidth=.5, zorder=3)
        mean = d.fraction[d.mclass == c].mean() * 100
        axs[0].plot([mean, mean], [c - .38, c + .38], color=ps.INK, lw=1.6, zorder=4)
        axs[0].text(mean, c + .42, f'mean {mean:.0f}%', ha='center', va='top', fontsize=8, color=ps.INK)
    labels = [f'measured {c}\n(n = {(d.mclass == i).sum()})' for i, c in enumerate(K.CLASSES)]
    axs[0].set_yticks(range(3), labels)
    axs[0].set_ylim(2.6, -.6)
    axs[0].set_xlim(-2, 104)
    axs[0].grid(axis='y', visible=False)
    axs[0].set(xlabel='Layers printed when the CNN decides (% of the print)', title='Where the SPRT stops each print')
    left = np.zeros(3)
    for dec, (lab, col) in DECISIONS.items():
        share = np.array([(d.decision[d.mclass == c] == dec).mean() * 100 for c in range(3)])
        axs[1].barh(range(3), share, left=left, color=col, height=.6, label=lab)
        for c in range(3):
            if share[c] >= 8:
                axs[1].text(left[c] + share[c] / 2, c, f'{share[c]:.0f}%', ha='center', va='center', fontsize=8, color='white')
        left += share
    axs[1].tick_params(labelleft=False)
    axs[1].set_xlim(0, 100)
    axs[1].grid(axis='y', visible=False)
    axs[1].set(xlabel='Share of prints (%)', title='Decision taken')
    fig.legend(*axs[1].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8.5, bbox_to_anchor=(.5, 0))
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(out / 'fig_visor_stop_progress.png')
    plt.close(fig)


def fig_ablation(abl, out):
    """Success rate and material per campaign, VISOR vs each ablation."""
    names = list(abl)
    y = np.arange(len(names))
    cols = [ps.BLUE if k == 'visor' else ps.MUTED for k in names]
    fig, axs = plt.subplots(1, 2, figsize=(10.6, .5 * len(names) + 1.5), sharey=True)
    panels = [('success', 100, '{:.0f}%', 'Campaigns ending on a measured-low recipe (%)', 'Success'),
              ('material', 1, '{:.2f}', 'Material per campaign (full-print equivalents)', 'Material used')]
    for ax, (key, scale, fmt, xlabel, title) in zip(axs, panels):
        v = np.array([abl[k][key] for k in names]) * scale
        ax.barh(y, v, color=cols, height=.62)
        for yy, vv in zip(y, v):
            ax.text(vv + v.max() * .015, yy, fmt.format(vv), va='center', fontsize=8, color=ps.INK2)
        ax.set_xlim(0, v.max() * 1.15 if key != 'success' else 105)
        ax.grid(axis='y', visible=False)
        ax.set(xlabel=xlabel, title=title)
    axs[0].set_yticks(y, [abl[k]['label'] for k in names])
    axs[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / 'fig_visor_ablation.png')
    plt.close(fig)


def used_prints(row, path):
    """Prints whose verdicts fed VISOR's last decision. A campaign ends at its first accepted print, so the verdict of
    a final accepted print never reaches the planner."""
    return path[:-1] if bool(row['accepted']) and len(path) > 1 else path


def pick_example(rows, streams, theta, hp, rfold, prior, z, noz):
    """An illustrative campaign chosen from CNN-side facts only (no measured label): 3-6 prints, at least one abort,
    ended by an accepted print, largest nozzle group; then the largest change of the belief the planner used (to show
    the update), more prints, lower start index."""
    big = pd.Series(noz).value_counts().idxmax()
    best = None
    for r in rows:
        path = [int(x) for x in r['path'].split(';')]
        res = [sprt_decide(*streams(s), theta[int(rfold[s])]) for s in path]
        used = used_prints(r, path)
        mu = belief(prior, z, noz, used, [v['sev'] for _, v, _ in res[:len(used)]], hp[int(rfold[path[0]])])
        change = float(np.abs(mu - prior)[noz == noz[path[0]]].mean())
        key = (3 <= len(path) <= 6, any(d == 1 for *_, d in res), bool(r['accepted']), bool(noz[path[0]] == big),
               round(change, 2), len(path), -r['start'])
        if best is None or key > best[0]:
            best = (key, r, path)
    return best[1], best[2]


def fig_campaign_example(rec, prior, z, noz, row, path, streams, theta, hp, rfold, out):
    """One VISOR campaign in the retraction distance - temperature plane: the prior belief, the updated belief the
    planner used for its last decision, verdicts and abort points."""
    xs, ys = rec[K.SETTINGS[1]].to_numpy(float), rec[K.SETTINGS[2]].to_numpy(float)
    same = np.flatnonzero(noz == noz[path[0]])
    res = [sprt_decide(*streams(s), theta[int(rfold[s])]) for s in path]
    used = used_prints(row, path)
    mu_used = belief(prior, z, noz, used, [v['sev'] for _, v, _ in res[:len(used)]], hp[int(rfold[path[0]])])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, sharey=True)
    titles = ['Belief before the first print (physics prior)', f'Belief at the last decision (GP update after print {len(used)})']
    for ax, mu, title in zip(axs, [prior, mu_used], titles):
        sc = ax.scatter(xs[same], ys[same], c=mu[same], cmap=ps.BLUES, vmin=0, vmax=3, s=42, edgecolor=ps.AXIS,
                        linewidth=.7, zorder=2)
        ax.plot(xs[path], ys[path], color=ps.ORANGE, lw=1.5, zorder=3)
        for k, s in enumerate(path):
            ax.scatter(xs[s], ys[s], s=210, facecolor='white', edgecolor=ps.ORANGE, linewidth=1.7, zorder=4)
            ax.text(xs[s], ys[s], str(k + 1), ha='center', va='center', fontsize=8, fontweight='semibold', color=ps.INK, zorder=5)
        ax.set(xlabel=K.SETTINGS[1], title=title)
    for k, (s, (t, v, dec)) in enumerate(zip(path, res)):
        what = {1: f'aborted at {t / len(streams(s)[0]):.0%}', -1: f'accepted at {t / len(streams(s)[0]):.0%}',
                0: 'full print'}[dec]
        axs[1].annotate(f'{what}: {K.CLASSES[v["cls"]]} ({v["sev"]:.1f})', (xs[s], ys[s]), xytext=(10, -3 if k % 2 else 6),
                        textcoords='offset points', fontsize=7.5, color=ps.INK, zorder=6,
                        bbox=dict(boxstyle='round,pad=.2', fc='white', ec='none', alpha=.85))
    axs[0].set_ylabel(K.SETTINGS[2])
    fig.colorbar(sc, ax=list(axs), shrink=.92, pad=.015, label='Believed stringing (0 none … 3 severe)')
    final, change = int(row['final']), np.abs(mu_used - prior)[same]
    which = 'print 1' if len(used) == 1 else f'prints 1-{len(used)}'
    note = (f'Campaign from recipe {rec.recipe.iat[path[0]]} ({noz[path[0]]:g} mm nozzle, speed not shown): '
            f'{len(path)} prints, {row["material"]:.2f} full-print equivalents. Answer = print {path.index(final) + 1}, '
            f'measured label {row["measured_final"]:.1f} ({"success" if row["success"] else "not low"}).\n'
            f'Right: belief updated with the verdicts of {which}, the last the planner used'
            + (' (an accepted print ends the campaign, so its verdict never reaches the planner)' if len(used) < len(path) else '')
            + f'; the update moved the belief by {change.mean():.2f} on average (at most {change.max():.2f}).')
    fig.text(.01, -.01, note, ha='left', va='top', fontsize=8, color=ps.INK2)
    fig.savefig(out / 'fig_visor_campaign_example.png')
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cnn-dir', type=Path, default=K.CNN_DIR, help='folder with the CNN outputs (1_cnn_predict.py)')
    ap.add_argument('--out', type=Path, default=K.RESULTS / 'novel', help='results folder')
    ap.add_argument('--quick', action='store_true', help='smoke test: small grids, every 4th start recipe')
    a = ap.parse_args()
    cnn_dir, out = a.cnn_dir.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / 'log.txt')
    ps.apply()
    t_all = time.time()
    log(f'VISOR | CNN outputs: {cnn_dir} | results: {out}{" | QUICK" if a.quick else ""}')

    rec, world = K.load_recipes(), K.load_world(cnn_dir)
    assert (world.recipe.to_numpy() == rec.recipe.to_numpy()).all(), 'recipe_world.csv is not in load_recipes() order'
    nb, z = K.transition_table(rec)
    noz, rfold = rec[K.NOZZLE].to_numpy(float), world.rfold.to_numpy(int)
    measured = world.measured.to_numpy(float)                       # scoring only
    sev, prior = world.world_severity.to_numpy(float), world.pred_physics.to_numpy(float)
    verdict = K.cnn_recipe_verdicts(rec, cnn_dir=cnn_dir)
    if not np.allclose(verdict, world.cnn_verdict.to_numpy(float), atol=1e-6):
        log('WARNING: cnn_recipe_verdicts differs from recipe_world.cnn_verdict; using cnn_recipe_verdicts')
    P_opt, V_opt = K.dp_plan(sev, nb)
    prints, pstreams = load_prints(rec, cnn_dir)
    assert (prints.fold.to_numpy() == rfold[prints.s]).all(), 'run_folds.csv disagrees with recipe_world.rfold'
    log(f'{len(prints)} prints of {len(rec)} recipes, {sum(len(p) for p, _ in pstreams)} layer frames ({K.PRIMARY_CNN})')

    # --- tuning (CNN verdicts and physics prior only; no measured label)
    t0 = time.time()
    grid = SPRT_GRID_QUICK if a.quick else SPRT_GRID
    combos, dec, frac = sprt_grid(pstreams, grid)
    theta = tune_sprt(combos, dec, frac, prints.full_cls.to_numpy() == 0, prints.fold.to_numpy())
    log(f'SPRT grid: {len(combos)} (kappa, c, pi0) settings x {len(pstreams)} prints; A = {A_THR:.3f}, B = {B_THR:.3f}')
    log('SPRT thresholds per test fold (tuned on the other folds):\n'
        + pd.DataFrame.from_dict(theta, orient='index').round(3).to_string())
    ggrid = GP_GRID_QUICK if a.quick else GP_GRID
    hp_phys = tune_gp(verdict - prior, z, noz, rfold, ggrid)
    hp_world = tune_gp(verdict - sev, z, noz, rfold, ggrid)
    log('GP hyper-parameters per test fold (physics prior):\n'
        + pd.DataFrame.from_dict(hp_phys, orient='index').round(4).to_string())
    train_seconds = time.time() - t0

    # --- the SPRT alone on every print
    sp, sprt = sprt_standalone(prints, pstreams, theta)
    sp.assign(recipe=rec.recipe.to_numpy()[sp.s]).to_csv(out / 'sprt_prints.csv', index=False)
    log(f'SPRT on {sprt["n_prints"]} prints: {sprt["mean_fraction_printed"]:.1%} of layers printed '
        f'(low {sprt["mean_fraction_by_measured_class"]["low"]:.1%}, medium {sprt["mean_fraction_by_measured_class"]["medium"]:.1%}, '
        f'high {sprt["mean_fraction_by_measured_class"]["high"]:.1%}); agreement with full print {sprt["agreement_with_full_print"]:.3f}; '
        f'accuracy vs measured {sprt["accuracy_vs_measured"]:.3f} (full print {sprt["full_print_accuracy_vs_measured"]:.3f}); '
        f'false abort {sprt["false_abort_rate"]:.3f}, false accept {sprt["false_accept_rate"]:.3f}')
    es = sprt['early_severity']
    log('Early verdict severity vs full-print severity of the same prints: '
        + '; '.join(f'{k.replace("_", " ")} ({v["prints"]}) {v["early_sev"]:.2f} vs {v["full_print_sev"]:.2f}'
                    for k, v in es.items() if isinstance(v, dict) and v['prints']))

    # --- closed-loop campaigns: VISOR, its ablations and two references
    streams, stopper = K.LayerStreams(rec, cnn_dir=cnn_dir), make_stopper(theta, rfold)
    starts = range(0, len(rec), 4) if a.quick else range(len(rec))
    full = visor_chooser(prior, nb, z, noz, hp_phys, rfold)
    setups = {'visor': (full, stopper), 'no_abort': (full, None),
              'no_update': (visor_chooser(prior, nb, z, noz, hp_phys, rfold, update=False), stopper),
              'no_physics_prior': (visor_chooser(sev, nb, z, noz, hp_world, rfold), stopper),
              'sprt_greedy': (K.greedy_chooser(sev, nb), stopper)}
    refs = {'dp_world_full_print': ('Exact DP on the simulator (world_severity), full prints', K.policy_chooser(P_opt, nb)),
            'greedy_world_full_print': ('Greedy one-step on the simulator, full prints (Method 1)', K.greedy_chooser(sev, nb))}
    t0 = time.time()
    rows = {k: run_campaigns(ch, st, streams, measured, starts) for k, (ch, st) in setups.items()}
    ref_rows = {k: run_campaigns(ch, None, streams, measured, starts) for k, (_, ch) in refs.items()}
    camp_seconds = time.time() - t0
    abl = {k: summarise(r, CONFIGS[k]) for k, r in rows.items()}
    reference = {k: summarise(r, refs[k][0]) for k, r in ref_rows.items()}
    pd.DataFrame(rows['visor']).to_csv(out / 'campaigns.csv', index=False)
    pd.concat([pd.DataFrame(r).assign(config=k) for k, r in {**rows, **ref_rows}.items()]).to_csv(
        out / 'campaigns_ablations.csv', index=False)
    table = pd.DataFrame({**abl, **reference}).T[['success', 'measured_final', 'prints', 'material', 'false_accept',
                                                  'accepted', 'answer_not_accepted_print']]
    log(f'Campaigns from {len(starts)} start recipes ({camp_seconds:.1f} s):\n' + table.astype(float).round(3).to_string())

    # --- open-loop plan on the prior, prediction quality, suggestions
    P_prior, _ = K.dp_plan(prior, nb)
    plan = dict(**K.evaluate_plan(P_prior, nb, sev, measured, V_opt),
                what='open-loop 10-move DP plan on the physics prior, i.e. VISOR before it sees any print')
    suggestions_table(rec, world, nb, P_prior, prior).to_csv(out / 'suggestions.csv', index=False)
    quality = lambda p: dict(mae_vs_measured=float(np.abs(p - measured).mean()),
                             spearman_vs_measured=float(stats.spearmanr(p, measured)[0]))
    prediction = dict(**quality(prior), n_pairs=len(measured),
                      what='physics-informed prior (pred_physics: monotone boosting, out of fold, trained on CNN verdicts) '
                           'vs measured label of the 108 recipes',
                      world_severity=quality(sev))
    log(f'Prior vs measured: MAE {prediction["mae_vs_measured"]:.3f}, Spearman {prediction["spearman_vs_measured"]:.3f} '
        f'(world_severity: MAE {prediction["world_severity"]["mae_vs_measured"]:.3f}, '
        f'Spearman {prediction["world_severity"]["spearman_vs_measured"]:.3f}); open-loop prior plan: '
        + ', '.join(f'{k} {v:.3f}' for k, v in plan.items() if k != 'what'))

    # --- figures
    fig_sprt_traces(prints, pstreams, theta, out)
    fig_stop_progress(sp, out)
    fig_ablation(abl, out)
    row, path = pick_example(rows['visor'], streams, theta, hp_phys, rfold, prior, z, noz)
    fig_campaign_example(rec, prior, z, noz, row, path, streams, theta, hp_phys, rfold, out)

    summary = dict(
        method=METHOD, prediction=prediction, plan=plan, campaign=abl['visor'],
        training=dict(seconds=train_seconds, episodes=0, seeds=1, parameters=5,
                      what='no simulated episodes: VISOR plans exactly (DP) on its belief; per test fold it tunes 5 '
                           'hyper-parameters by nested CV on CNN outputs only (SPRT kappa, c, pi0; GP length-scale, '
                           'signal variance)'),
        ablations={k: v for k, v in abl.items() if k != 'visor'},    # (a)-(d) only: VISOR itself is 'campaign'
        reference=reference, sprt=sprt,
        gp=dict(physics_prior=hp_phys, world_prior=hp_world, kernel='tau^2 exp(-|z - z\'|^2 / (2 l^2)), z = standardised settings',
                noise='sigma^2 = variance of (cnn_verdict - prior) on the training folds'),
        example_campaign=dict(start=int(row['start']), path=row['path'], recipe=rec.recipe.iat[path[0]],
                              belief_shown_after_prints=len(used_prints(row, path))),
        settings=dict(horizon=K.H, gamma=K.GAMMA, alpha=ALPHA, beta=BETA, agreement_target=AGREE_MIN, eps=EPS,
                      sprt_grid=grid, gp_grid=ggrid, primary_cnn=K.PRIMARY_CNN, cnn_dir=str(cnn_dir), quick=a.quick,
                      start_recipes=len(starts)),
        seconds_total=time.time() - t_all)
    K.save_json(summary, out / 'summary.json')
    log(f'VISOR: success {abl["visor"]["success"]:.3f}, measured final {abl["visor"]["measured_final"]:.3f}, '
        f'{abl["visor"]["prints"]:.2f} prints, {abl["visor"]["material"]:.2f} full-print equivalents | '
        f'{time.time() - t_all:.0f} s | {out}')
    tee = sys.stdout
    tee.flush()
    sys.stdout = tee.stdout
    tee.file.close()


if __name__ == '__main__':
    main()
