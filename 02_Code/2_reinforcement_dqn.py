# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 2_reinforcement_dqn.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Method 2: Double DQN that learns a 10-print retuning plan in the simulator built from the CNN verdicts.
# Inputs  : 03_Results/cnn/recipe_world.csv and the out-of-fold CNN predictions
# Outputs : 03_Results/dqn/ (summary.json, campaigns, learning curves, policy, figures)
# Usage   : python 2_reinforcement_dqn.py [--out DIR] [--episodes N] [--seeds N] [--quick]
# ==================================================================================================
r"""METHOD 2 - DEEP REINFORCEMENT LEARNING: a Double DQN learns a 10-print tuning plan for retraction speed,
retraction distance and nozzle temperature, practising only inside the CNN-built simulator.

In plain words
    An operator who sees stringing changes one setting, prints again and looks again. The agent practises that loop
    thousands of times in a simulator: the 108 printed slicer recipes, where the stringing of a recipe is
    world_severity, an out-of-fold settings model fitted to the CNN's verdicts on the print photos. The agent never
    sees a human label; the only labels behind the simulator are the ones the CNN learned from in the other
    cross-validation folds. The agent is a small neural network, the Q-network. It reads the current settings, the
    nozzle and how many test prints are left, and scores each of the 7 tuning moves by the stringing it expects over
    the rest of the campaign; the best-scoring move is its suggestion. The human-measured labels are used only
    afterwards, to grade the plans.

Tuning task (finite-horizon Markov decision process, common.py)
    state    (s, r): recipe s = 0..107 and r = H..1 moves left, H = 10
    action   a in {stay, + speed, - speed, + distance, - distance, + temperature, - temperature}
    move     s' = nb[s, a]: nearest printed recipe of the same nozzle whose chosen setting moved >= 0.5 SD that way
             (s' = s, i.e. 'stay', when no printed recipe lies in that direction)
    reward   R(s, a) = -sev[s'] / 3,   sev = world_severity in [0, 3]
    return   G = sum_{t=0}^{H-1} gamma^t R_t,   gamma = 0.9; the episode ends after H moves (no bootstrap at r = 1)
    optimum  Q*(s, r, a) = R(s, a) + gamma max_a' Q*(s', r - 1, a')  for r > 1,   Q*(s, 1, a) = R(s, a)
             (Bellman optimality equation). common.dp_plan solves it exactly by backward induction (P*, V*); the DQN
             has to learn it from sampled moves, with one network for every (s, r).

Q-network (one network for every r: the moves left are an input)
    x(s, r)   = [z_speed, z_distance, z_temperature, nozzle one-hot (5), r / H]      9 inputs, z = standardised
    Q(x; th)  = W3 relu(W2 relu(W1 x + b1) + b2) + b3                               9 -> 64 -> 64 -> 7, 5,255 parameters

Double DQN training (van Hasselt, Guez and Silver, 2016): 5 seeds x 3,000 episodes, each from a random recipe
    explore  epsilon-greedy: a random move with probability eps_k, otherwise argmax_a Q(x, a; th);
             eps_k = 1 - 0.95 min(1, k / (0.7 K)) in episode k of K  (1 -> 0.05 over the first 70 %, then 0.05)
    replay   every transition (x, a, R, x', done) enters a buffer D (capacity 40,000); after 500 warm-up transitions,
             every move is followed by one gradient step on a random minibatch B of 128 transitions from D
    target   a* = argmax_a' Q(x', a'; th)                     the online net th picks the next move ...
             y  = R + gamma (1 - done) Q(x', a*; th-)         ... the target net th- scores it; done = 1 when r = 1
    loss     L(th) = mean over B of huber(Q(x, a; th) - y),   huber(d) = d^2 / 2 if |d| <= 1 else |d| - 1/2
    update   th <- th - Adam step on grad L (learning rate 1e-3), gradient norm clipped at 10
    sync     th- <- th every 250 gradient steps
    Plain DQN uses y = R + gamma max_a' Q(x', a'; th-): the same noisy estimate both picks and scores the next move,
    so its targets are biased upwards. Letting th pick and th- score reduces that over-estimation.

What comes out
    policy     P[r, s] = argmax_a Q(x(s, r), a; th). Reported: the seed with the best mean training return over its
               last 10 % of episodes (chosen on simulator reward only); mean and SD over all seeds are reported too.
    predictor  with one move left there is no future term, so Q(x(s, 1), a) estimates R = -sev[nb[s, a]] / 3 and
               -3 Q(x(s, 1), a) is the network's forecast of the next print's stringing on the 0-3 scale (reported
               as is, not clipped, so a forecast can fall outside [0, 3]).
    scoring    open-loop 10-move plans from every start recipe (common.evaluate_plan): return gap = mean over starts
               s0 of V*(s0, H) - G(plan from s0) in the simulator (0 = as good as the exact optimum) and the MEASURED
               label of the recipe where the plan ends; closed-loop campaigns on the real prints watched by the CNN
               (common.run_campaign), also graded on the MEASURED label.
    The three settings were changed together across 4 slicer conditions per nozzle, so a move is a jump between
    printed recipes, never the causal effect of one setting on its own.

Usage (from 02_Code, with PYTHONUTF8=1). Runs on the CPU by default: a 5k-parameter network updated one move at a
time is limited by per-step overhead rather than arithmetic, so a GPU is not expected to help much (not measured;
--device cuda is available), and the GPU stays free for the CNN.
    python 2_reinforcement_dqn.py                 # full run, about 3 min on 4 CPU threads -> 03_Results/dqn
    python 2_reinforcement_dqn.py --quick         # smoke test, 2 seeds x 300 episodes (~15 s) -> 03_Results/_quick_dqn
    python 2_reinforcement_dqn.py --cnn-dir ../03_Results/_standin_cnn --out ../03_Results/_standin_dqn
"""
import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.preprocessing import StandardScaler

import common as K
import plotstyle as ps
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

log = K.log
METHOD, DISPLAY = 'dqn', 'Double DQN'
SNAPSHOTS = (100, 250, 500, 1000, 2000, 3000)          # episodes at which the greedy policy is scored
CFG = dict(episodes=3000, seeds=5, hidden=64, lr=1e-3, buffer=40_000, batch=128, warmup=500, target_every=250,
           huber_delta=1.0, grad_clip=10.0, gamma=K.GAMMA, eps_start=1.0, eps_end=0.05, eps_fraction=0.7,
           select_fraction=0.1, smooth=50)
QUICK = dict(episodes=300, seeds=2)
WHAT = 'next-print stringing from Q-values with 1 move left'
PLAN_KEYS = ['measured_final', 'success', 'path_cost', 'sensor_final', 'return_gap']
CAMPAIGN_KEYS = ['success', 'measured_final', 'prints', 'material', 'false_accept']


class Tee:
    """Everything printed goes to the console and to log.txt."""

    # Copy everything printed to the console into a log file as well.
    def __init__(self, path):
        self.console, self.file = sys.stdout, open(path, 'w', encoding='utf-8')
        sys.stdout = self

    # Write text to the console (falling back to ASCII if it cannot show UTF-8) and to the log file.
    def write(self, text):
        try:
            self.console.write(text)
        except UnicodeEncodeError:                       # console without UTF-8 (PYTHONUTF8 not set)
            enc = getattr(self.console, 'encoding', None) or 'ascii'
            self.console.write(text.encode(enc, 'replace').decode(enc))
        self.file.write(text)

    # Flush both the console and the log file.
    def flush(self):
        self.console.flush()
        self.file.flush()

    # Restore the console and close the log file.
    def close(self):
        sys.stdout = self.console
        self.file.close()


# Command-line options: CNN folder, output folder, episodes, seeds, CPU threads, device, quick smoke test.
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cnn-dir', type=Path, default=K.CNN_DIR, help='folder with recipe_world.csv and the CNN predictions')
    ap.add_argument('--out', type=Path, default=None,
                    help=f'results folder (default 03_Results/{METHOD}; 03_Results/_quick_{METHOD} with --quick)')
    ap.add_argument('--episodes', type=int, help=f'episodes per seed (default {CFG["episodes"]})')
    ap.add_argument('--seeds', type=int, help=f'independent training runs (default {CFG["seeds"]})')
    ap.add_argument('--threads', type=int, default=4, help='CPU threads for PyTorch (default 4)')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                    help='cpu (default); a GPU is not expected to speed up this small network much')
    ap.add_argument('--quick', action='store_true', help='smoke test: 2 seeds x 300 episodes')
    a = ap.parse_args()
    if a.out is None:              # a smoke test never writes into the real results folder
        a.out = K.RESULTS / (f'_quick_{METHOD}' if a.quick else METHOD)
    return a


# Training configuration: the defaults, the quick-test overrides, then any values given on the command line.
def config(a) -> dict:
    cfg = dict(CFG, **(QUICK if a.quick else {}))
    for k in ('episodes', 'seeds'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    cfg['snapshots'] = sorted({e for e in SNAPSHOTS if e <= cfg['episodes']} | {cfg['episodes']})
    return cfg


# ------------------------------------------------------------------ agent
def make_qnet(d_in: int, n_actions: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_actions))


# Number of trainable parameters of a network.
def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def input_table(feats: np.ndarray, horizon: int = K.H) -> torch.Tensor:
    """Network input of every state: row r * n + s = [features of recipe s, r / H] for r = 0..H.
    Block r = 0 is only ever a terminal next state (its value is masked out by done)."""
    f = torch.as_tensor(feats, dtype=torch.float32)
    return torch.cat([torch.cat([f, torch.full((len(f), 1), r / horizon)], 1) for r in range(horizon + 1)])


def epsilon(ep: int, cfg: dict) -> float:
    """Linear decay from eps_start to eps_end over the first eps_fraction of the episodes, then constant."""
    frac = min(1.0, ep / (cfg['eps_fraction'] * cfg['episodes']))
    return cfg['eps_start'] + frac * (cfg['eps_end'] - cfg['eps_start'])


def q_table(net: nn.Module, X: torch.Tensor, n: int) -> np.ndarray:
    """Q-values of every (moves left r, recipe s, move a): array (H + 1, n, 7)."""
    with torch.no_grad():
        return net(X).view(-1, n, net[-1].out_features).cpu().numpy()


def greedy_policy(q: np.ndarray) -> np.ndarray:
    """P[r, s] = argmax_a Q(s, r, a); row 0 (no moves left) is unused."""
    P = q.argmax(2)
    P[0] = 0
    return P


class Replay:
    """Experience replay buffer. A state is stored as its row in the input table (r * n + s), so a transition is
    (row, move, reward, next row, done) and the features are looked up when a minibatch is drawn."""

    # Fixed-size replay buffer of (recipe, move, reward, next recipe, done) transitions.
    def __init__(self, capacity: int):
        self.row, self.act, self.row2 = (np.zeros(capacity, np.int64) for _ in range(3))
        self.rew, self.done = np.zeros(capacity, np.float32), np.zeros(capacity, np.float32)
        self.capacity, self.ptr, self.size = capacity, 0, 0

    # Store one transition, overwriting the oldest once the buffer is full.
    def add(self, row, act, rew, row2, done):
        i = self.ptr
        self.row[i], self.act[i], self.rew[i], self.row2[i], self.done[i] = row, act, rew, row2, done
        self.ptr, self.size = (i + 1) % self.capacity, min(self.size + 1, self.capacity)

    # Draw a random mini-batch of transitions (uniform, with replacement) as tensors on the training device.
    def sample(self, rng, batch: int, device):
        i = rng.integers(self.size, size=batch)          # uniform, with replacement
        return [torch.from_numpy(v[i]).to(device) for v in (self.row, self.act, self.rew, self.row2, self.done)]


def learn_step(net, tgt, opt, X, batch, cfg) -> float:
    """One Double DQN gradient step: y = R + gamma (1 - done) Q_tgt(x', argmax_a' Q_online(x', a'))."""
    row, act, rew, row2, done = batch
    x, x2 = X[row], X[row2]
    with torch.no_grad():
        a_star = net(x2).argmax(1, keepdim=True)                                   # online net picks
        y = rew + cfg['gamma'] * (1 - done) * tgt(x2).gather(1, a_star).squeeze(1)  # target net scores
    q = net(x).gather(1, act[:, None]).squeeze(1)
    loss = F.huber_loss(q, y, delta=cfg['huber_delta'])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), cfg['grad_clip'])
    opt.step()
    return loss.item()


def train_seed(seed: int, sev: np.ndarray, nb: np.ndarray, X: torch.Tensor, cfg: dict, device) -> dict:
    """One Double DQN run in the CNN-built simulator. It is given world_severity only, never a measured label."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, n_act, H, E, gamma = len(sev), nb.shape[1], K.H, cfg['episodes'], cfg['gamma']
    reward = -np.asarray(sev, float) / 3
    net, tgt = (make_qnet(X.shape[1], n_act, cfg['hidden']).to(device) for _ in range(2))
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
    buf = Replay(cfg['buffer'])
    returns, eps_log, loss_log = np.zeros(E), np.zeros(E), np.full(E, np.nan)
    snaps, updates, t0, every = {}, 0, time.time(), max(1, E // 6)
    for ep in range(E):
        eps, s, G, losses = epsilon(ep, cfg), int(rng.integers(n)), 0.0, []
        for t in range(H):
            r = H - t                                     # moves left, this one included
            row = r * n + s
            if rng.random() < eps:
                a = int(rng.integers(n_act))
            else:
                with torch.no_grad():
                    a = int(net(X[row:row + 1]).argmax(1).item())
            s2 = int(nb[s, a])
            G += gamma ** t * reward[s2]
            buf.add(row, a, reward[s2], (r - 1) * n + s2, float(r == 1))
            s = s2
            if buf.size >= cfg['warmup']:
                losses.append(learn_step(net, tgt, opt, X, buf.sample(rng, cfg['batch'], device), cfg))
                updates += 1
                if updates % cfg['target_every'] == 0:
                    tgt.load_state_dict(net.state_dict())
        returns[ep], eps_log[ep] = G, eps
        if losses:
            loss_log[ep] = np.mean(losses)
        if ep + 1 in cfg['snapshots']:
            snaps[ep + 1] = greedy_policy(q_table(net, X, n))
        if (ep + 1) % every == 0:
            window = loss_log[ep + 1 - every:ep + 1]
            loss_txt = f'{np.nanmean(window):.4f}' if np.isfinite(window).any() else 'n/a (warm-up)'
            log(f'  seed {seed} | episode {ep + 1:>5}/{E} | eps {eps:.2f} | return (last {every}) '
                f'{returns[ep + 1 - every:ep + 1].mean():.3f} | loss {loss_txt}')
    return dict(seed=seed, net=net, returns=returns, eps=eps_log, loss=loss_log, snaps=snaps, updates=updates,
                seconds=time.time() - t0)


# ------------------------------------------------------------------ experiment steps
def setup(cnn_dir: Path, device) -> dict:
    """Recipes, the CNN-built world, the move table, the exact optimum and the network input table."""
    rec, world = K.load_recipes(), K.load_world(cnn_dir)
    assert (world.recipe.to_numpy() == rec.recipe.to_numpy()).all(), 'recipe_world.csv is not in load_recipes() order'
    nb, _ = K.transition_table(rec)
    sev, measured = world.world_severity.to_numpy(float), world.measured.to_numpy(float)
    assert np.isfinite(sev).all() and sev.min() > -1e-6 and sev.max() < 3 + 1e-6, 'world_severity must be finite, in [0, 3]'
    assert np.isfinite(measured).all(), 'measured label missing for some recipe'
    P_opt, V_opt = K.dp_plan(sev, nb)
    return dict(rec=rec, world=world, nb=nb, sev=sev, measured=measured, P_opt=P_opt, V_opt=V_opt,
                X=input_table(K.state_features(rec)).to(device))


def train_all(env: dict, cfg: dict, device) -> list:
    """Train every seed, then grade its final greedy plan (measured labels are used for grading only)."""
    runs = []
    for seed in range(cfg['seeds']):
        res = train_seed(seed, env['sev'], env['nb'], env['X'], cfg, device)
        res['P'] = greedy_policy(q_table(res['net'], env['X'], len(env['sev'])))
        res['plan'] = K.evaluate_plan(res['P'], env['nb'], env['sev'], env['measured'], env['V_opt'])
        runs.append(res)
        log(f'seed {seed} done in {res["seconds"]:.0f} s ({res["updates"]:,} updates): plan return gap '
            f'{res["plan"]["return_gap"]:.3f}, measured final {res["plan"]["measured_final"]:.3f}, '
            f'success {res["plan"]["success"]:.3f}')
    return runs


def select_seed(runs: list, cfg: dict):
    """Reported seed = best mean training return over the last 10 % of episodes (simulator reward only)."""
    last = max(1, int(round(cfg['select_fraction'] * cfg['episodes'])))
    score = [float(res['returns'][-last:].mean()) for res in runs]
    return int(np.argmax(score)), score, last


def snapshot_scores(runs: list, env: dict) -> pd.DataFrame:
    """Sample efficiency: every seed's greedy policy at every snapshot, graded like the final policy."""
    return pd.DataFrame([dict(seed=res['seed'], episodes=e,
                              **K.evaluate_plan(Pe, env['nb'], env['sev'], env['measured'], env['V_opt']))
                         for res in runs for e, Pe in sorted(res['snaps'].items())])


# Run one closed-loop tuning campaign from every start recipe with the greedy policy P.
def campaigns(P: np.ndarray, nb: np.ndarray, streams, measured: np.ndarray) -> list:
    chooser = K.policy_chooser(P, nb)
    return [K.run_campaign(s, chooser, streams, measured) for s in range(len(measured))]


def references(env: dict, streams) -> dict:
    """Context lines for the figures: the exact optimum of the same simulator, random moves and no tuning."""
    sev, nb, measured = env['sev'], env['nb'], env['measured']
    opt_plan = K.evaluate_plan(env['P_opt'], nb, sev, measured, env['V_opt'])
    return dict(note='optimal = exact dynamic programming on the same simulator (a reference, not a learner)',
                optimal_return=float(env['V_opt'][K.H].mean()), random_return=float(random_policy_value(sev, nb).mean()),
                start_measured_mean=float(measured.mean()), start_success=float((K.label_class(measured) == 0).mean()),
                optimal_measured_final=opt_plan['measured_final'], optimal_plan=opt_plan,
                optimal_campaign=K.campaign_summary(campaigns(env['P_opt'], nb, streams, measured)))


def random_policy_value(sev: np.ndarray, nb: np.ndarray, horizon: int = K.H, gamma: float = K.GAMMA) -> np.ndarray:
    """Exact expected return of uniformly random moves from every recipe (reference line on the learning curve)."""
    reward, V = -np.asarray(sev, float)[nb] / 3, np.zeros(len(sev))
    for _ in range(horizon):
        V = (reward + gamma * V[nb]).mean(1)
    return V


def effective_move(nb: np.ndarray, s: int, a: int) -> int:
    """A move with no printed recipe in its direction leaves the recipe unchanged (nb[s, a] = s): it is a 'stay'."""
    return a if int(nb[s, a]) != s else 0


def q_predictions(q1: np.ndarray, nb: np.ndarray, world: pd.DataFrame) -> pd.DataFrame:
    """Every real move (nb[s, a] != s) with the network's forecast -3 Q(s, r = 1, a) of the next print's stringing."""
    sev, measured = world.world_severity.to_numpy(float), world.measured.to_numpy(float)
    rows = [dict(recipe=world.recipe.iat[s], move=K.ACTIONS[a], next_recipe=world.recipe.iat[j],
                 predicted=-3 * float(q1[s, a]), world_severity_next=sev[j], measured_next=measured[j])
            for s in range(len(world)) for a in range(nb.shape[1]) if (j := int(nb[s, a])) != s]
    return pd.DataFrame(rows)


# Spearman rank correlation, or None when either input is constant.
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return None if np.std(a) == 0 or np.std(b) == 0 else float(stats.spearmanr(a, b)[0])


# Score the Q-network's next-print stringing forecast against the measured labels and the simulator.
def prediction_metrics(pred: pd.DataFrame) -> dict:
    p, m, w = pred.predicted.to_numpy(), pred.measured_next.to_numpy(), pred.world_severity_next.to_numpy()
    return dict(mae_vs_measured=float(np.abs(p - m).mean()), spearman_vs_measured=spearman(p, m), n_pairs=len(pred),
                what=WHAT, mae_vs_world_severity=float(np.abs(p - w).mean()), spearman_vs_world_severity=spearman(p, w),
                world_severity_vs_measured_mae=float(np.abs(w - m).mean()),
                world_severity_vs_measured_spearman=spearman(w, m),
                predicted_min=float(p.min()), predicted_max=float(p.max()),
                note='pairs = every (recipe, move) whose move changes the recipe; several pairs share a next recipe')


def suggestions(world: pd.DataFrame, nb: np.ndarray, P: np.ndarray, q1: np.ndarray) -> pd.DataFrame:
    """First move of the 10-move plan (P[H, s]) for every recipe, with the network's forecast for the next print.
    A move that is blocked (no printed recipe that way) is reported as what it does: 'stay'."""
    rows = []
    for s in range(len(world)):
        a = int(P[K.H, s])
        now, nxt = world.iloc[s], world.iloc[int(nb[s, a])]
        rows.append({'recipe': now.recipe, 'nozzle_mm': now[K.NOZZLE], **{f'{K.SHORT[c]}_now': now[c] for c in K.SETTINGS},
                     'cnn_verdict_now': round(float(now.cnn_verdict), 3),
                     'suggested_move': K.ACTIONS[effective_move(nb, s, a)],
                     **{f'{K.SHORT[c]}_next': nxt[c] for c in K.SETTINGS},
                     'predicted_stringing_next': round(-3 * float(q1[s, a]), 3), 'measured_next': nxt.measured})
    return pd.DataFrame(rows)


# Mean and sample SD over seeds for the given keys.
def mean_sd(rows: list, keys: list) -> dict:
    d = pd.DataFrame(rows)[keys]
    sd = d.std(ddof=1) if len(d) > 1 else pd.Series(np.nan, index=keys)
    return dict(mean={k: float(d[k].mean()) for k in keys},
                sd={k: (None if np.isnan(sd[k]) else float(sd[k])) for k in keys}, sd_ddof=1, seeds=len(d))


def efficiency_table(eff: pd.DataFrame) -> list:
    """Snapshot scores (one row per seed and snapshot) -> mean and SD over seeds per snapshot."""
    g = eff.groupby('episodes')[['return_gap', 'measured_final', 'success']]
    m, sd = g.mean(), g.std(ddof=1)
    return [dict(episodes=int(e), **{f'{k}_mean': float(m.at[e, k]) for k in m},
                 **{f'{k}_sd': None if np.isnan(sd.at[e, k]) else float(sd.at[e, k]) for k in sd}) for e in m.index]


# ------------------------------------------------------------------ files
def save_network(net, path: Path, rec: pd.DataFrame, cfg: dict, seed: int, cnn_dir: Path):
    sc = StandardScaler().fit(rec[K.SETTINGS])
    torch.save({'state_dict': {k: v.cpu() for k, v in net.state_dict().items()},
                'layers': [net[0].in_features, cfg['hidden'], cfg['hidden'], net[-1].out_features],
                'inputs': [f'z {K.SHORT[c]}' for c in K.SETTINGS]
                          + [f'nozzle {v} mm' for v in sorted(rec[K.NOZZLE].astype(str).unique())] + ['moves left / H'],
                'settings_mean': sc.mean_.tolist(), 'settings_scale': sc.scale_.tolist(), 'actions': K.ACTIONS,
                'horizon': K.H, 'gamma': K.GAMMA, 'seed': seed, 'episodes': cfg['episodes'],
                'reward': f'-world_severity / 3 from {cnn_dir.name}/recipe_world.csv'}, path)


# Write the per-seed learning curves, sample-efficiency table and campaign results as CSV files.
def write_tables(out: Path, runs: list, score: list, seed_camps: list, eff: pd.DataFrame):
    E = len(runs[0]['returns'])
    eff.to_csv(out / 'sample_efficiency.csv', index=False)
    pd.concat([pd.DataFrame(dict(seed=res['seed'], episode=np.arange(1, E + 1), epsilon=res['eps'],
                                 discounted_return=res['returns'], mean_loss=res['loss'])) for res in runs]
              ).to_csv(out / 'training_returns.csv', index=False)
    pd.DataFrame([dict(seed=res['seed'], last_returns=sc, seconds=res['seconds'], updates=res['updates'],
                       **{f'plan_{k}': res['plan'][k] for k in PLAN_KEYS}, **{f'campaign_{k}': c[k] for k in CAMPAIGN_KEYS})
                  for res, sc, c in zip(runs, score, seed_camps)]).to_csv(out / 'seeds.csv', index=False)


# ------------------------------------------------------------------ figures
def fig_learning(runs, cfg, ref, out):
    R = np.vstack([res['returns'] for res in runs])                                 # (seeds, episodes)
    ma = pd.DataFrame(R.T).rolling(cfg['smooth'], min_periods=1).mean().to_numpy().T
    ep, m = np.arange(1, R.shape[1] + 1), ma.mean(0)
    sd = ma.std(0, ddof=1) if len(R) > 1 else np.zeros_like(m)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.fill_between(ep, m - sd, m + sd, color=ps.BLUE, alpha=.18, lw=0, label='± 1 SD over seeds')
    ax.plot(ep, m, color=ps.BLUE, lw=1.6, label=f'Double DQN, {cfg["smooth"]}-episode moving average ({len(R)} seeds)')
    ax.axhline(ref['optimal_return'], color=ps.INK, ls='--', lw=1, label='optimal plan (dynamic programming)')
    ax.axhline(ref['random_return'], color=ps.INK2, ls=':', lw=1.2, label='random moves')
    e_end = cfg['eps_fraction'] * cfg['episodes']
    ax.axvline(e_end, color=ps.AXIS, lw=1, zorder=1)
    ax.text(e_end, .03, ' exploration ε = 0.05 from here', transform=ax.get_xaxis_transform(), fontsize=8,
            color=ps.INK2, ha='left', va='bottom')
    ax.set(xlim=(0, R.shape[1]), xlabel='Training episode', ylabel='Discounted return (reward −stringing/3)',
           title='Double DQN learning curve in the CNN-built simulator')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f'fig_{METHOD}_learning.png')
    plt.close(fig)


# Plot return gap to the optimum and measured label of the plans' final recipes against training episodes.
def fig_sample_efficiency(eff, ref, out):
    g = eff.groupby('episodes')[['return_gap', 'measured_final']]
    m, sd = g.mean(), g.std(ddof=1).fillna(0)
    seeds = eff.seed.nunique()
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9))
    for ax, col in zip(axs, ['return_gap', 'measured_final']):
        ax.fill_between(m.index, m[col] - sd[col], m[col] + sd[col], color=ps.BLUE, alpha=.15, lw=0)
        ax.plot(m.index, m[col], color=ps.BLUE, marker='o', ms=4, label=f'Double DQN, mean ± SD ({seeds} seeds)')
        ax.set_xscale('log')
        ax.set_xticks(list(m.index), [f'{e:,}' for e in m.index])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('Training episodes (log scale)')
    axs[0].set(ylim=(0, None), ylabel='Return gap to the optimal plan', title='Simulator: gap to the optimum')
    axs[1].axhline(ref['optimal_measured_final'], color=ps.INK, ls='--', lw=1, label='optimal plan (dynamic programming)')
    axs[1].axhline(ref['start_measured_mean'], color=ps.INK2, ls=':', lw=1.2, label='start recipes (no tuning)')
    axs[1].set(ylim=(0, 3), ylabel='Measured label of the final recipe (0–3)', title='Real prints: where the plans end')
    axs[0].legend(fontsize=8, loc='upper right')
    axs[1].legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(out / f'fig_{METHOD}_sample_efficiency.png')
    plt.close(fig)


# Scatter of the Q-network's next-print forecast against the measured label and against the simulator.
def fig_prediction(pred, met, out):
    rng = np.random.default_rng(0)
    p = pred.predicted.to_numpy()
    lim = (min(-.3, p.min() - .1), max(3.3, p.max() + .1))
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.6))
    ax = axs[0]
    ax.scatter(pred.measured_next + rng.uniform(-.15, .15, len(pred)), p, s=12, color=ps.BLUE, alpha=.3, lw=0,
               label=f'one move from a recipe ({len(pred)})')
    means = pred.groupby('measured_next').predicted.mean()
    ax.scatter(means.index, means.values, marker='D', s=40, color=ps.ORANGE, edgecolor='white', lw=.8, zorder=4,
               label='mean forecast per measured label')
    ax.set(xlabel='Measured label of the next print (0–3, jittered)',
           title=f'Forecast vs measured · MAE {met["mae_vs_measured"]:.2f}')
    ax = axs[1]
    ax.scatter(pred.world_severity_next, p, s=12, color=ps.BLUE, alpha=.3, lw=0)
    ax.set(xlabel='Simulator stringing of the next recipe (0–3)',
           title=f'Forecast vs the simulator it learned · MAE {met["mae_vs_world_severity"]:.2f}')
    for ax in axs:
        ax.plot(lim, lim, color=ps.INK2, lw=1, ls='--', label='y = x', zorder=1)
        ax.set(xlim=lim, ylim=lim, aspect='equal')
    axs[0].set_ylabel('DQN forecast of next-print stringing, −3·Q(s, r = 1, a)')
    axs[1].set_ylabel('DQN forecast (0–3 scale)')
    axs[0].legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(out / f'fig_{METHOD}_prediction.png')
    plt.close(fig)


# Draw the learned 10-move plans on the settings map of the 0.4 mm nozzle.
def fig_policy_map(world, nb, P, out):
    sub = np.flatnonzero(np.isclose(world[K.NOZZLE].to_numpy(float), .4))
    xcol, ycol = K.SETTINGS[1], K.SETTINGS[2]
    x, y = world[xcol].to_numpy(float), world[ycol].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    moved = 0
    for s0 in sub:
        f = K.rollout(P, nb, s0)[-1]
        if f != s0:
            moved += 1
            ax.annotate('', xy=(x[f], y[f]), xytext=(x[s0], y[s0]), zorder=2,
                        arrowprops=dict(arrowstyle='->', color=ps.INK2, lw=.7, alpha=.5, shrinkA=4, shrinkB=4))
    cls = world.measured_class.to_numpy()[sub]
    for c, (col, name) in enumerate(zip(ps.CLASS_COLORS, K.CLASSES)):
        m = sub[cls == c]
        ax.scatter(x[m], y[m], s=46, color=col, edgecolor='white', linewidth=1.2, label=f'measured {name}', zorder=3)
    ax.plot([], [], color=ps.INK2, lw=.8,
            label=f'start → end of its 10-move plan ({moved} of {len(sub)} recipes are moved)')
    ax.set(xlabel=xcol, ylabel=ycol, title='Double DQN 10-move plans, 0.4 mm nozzle')
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out / f'fig_{METHOD}_policy_map.png')
    plt.close(fig)


# ------------------------------------------------------------------ main
def fmt(v, nd=3):
    return 'n/a' if v is None else f'{v:.{nd}f}'


# Print a short text summary of plans, campaigns and forecasts to the log.
def report(summary: dict, eff: pd.DataFrame):
    plan, camp, ref, met, allp = (summary[k] for k in ('plan', 'campaign', 'reference', 'prediction', 'plan_all_seeds'))
    seed = summary['reported_seed']
    log(f'Plan (seed {seed}): ' + ', '.join(f'{k} {plan[k]:.3f}' for k in PLAN_KEYS))
    log('Plan over seeds (mean ± SD): ' + ', '.join(f'{k} {allp["mean"][k]:.3f} ± {fmt(allp["sd"][k])}' for k in PLAN_KEYS))
    log(f'Campaign (seed {seed}): ' + ', '.join(f'{k} {camp[k]:.3f}' for k in CAMPAIGN_KEYS))
    log('Optimal plan on the same simulator (DP): ' + ', '.join(f'{k} {ref["optimal_plan"][k]:.3f}' for k in PLAN_KEYS[:4]))
    log(f'Forecast of next-print stringing ({met["n_pairs"]} moves): MAE vs measured {met["mae_vs_measured"]:.3f}, '
        f'Spearman {fmt(met["spearman_vs_measured"])}; MAE vs simulator {met["mae_vs_world_severity"]:.3f}')
    log('Sample efficiency (mean over seeds):\n' + eff.groupby('episodes')[['return_gap', 'measured_final', 'success']]
        .mean().round(3).to_string())


# Train the Double DQN for every seed, evaluate plans and campaigns, and write all results and figures.
def run(a, cfg: dict, out: Path, cnn_dir: Path):
    t_all = time.time()
    ps.apply()
    torch.set_num_threads(a.threads)
    warnings.filterwarnings('ignore', category=stats.ConstantInputWarning)
    device = torch.device(a.device)
    env = setup(cnn_dir, device)
    nb, world, measured, n, H, E = env['nb'], env['world'], env['measured'], len(env['sev']), K.H, cfg['episodes']
    log(f'{DISPLAY} | world: {cnn_dir} | out: {out} | device {device}, {a.threads} threads'
        + (' | QUICK smoke test' if a.quick else ''))
    log(f'{n} recipes, {nb.shape[1]} moves, horizon {H}, gamma {cfg["gamma"]}; input {env["X"].shape[1]} features; '
        f'{cfg["seeds"]} seeds x {E} episodes = {cfg["seeds"] * E * H:,} moves; replay {cfg["buffer"]:,} '
        f'(holds {min(E * H, cfg["buffer"]):,} of the {E * H:,} transitions of a seed)')

    runs = train_all(env, cfg, device)
    best, score, last = select_seed(runs, cfg)
    chosen = runs[best]
    P, q = chosen['P'], q_table(chosen['net'], env['X'], n)
    log(f'Selection on training return (last {last} episodes): {np.round(score, 3).tolist()} -> seed {best}')

    eff = snapshot_scores(runs, env)
    streams = K.LayerStreams(env['rec'], cnn_dir=cnn_dir)
    camp_rows = campaigns(P, nb, streams, measured)
    seed_camps = [K.campaign_summary(campaigns(res['P'], nb, streams, measured)) for res in runs]
    pred = q_predictions(q[1], nb, world)
    met = prediction_metrics(pred)
    ref = references(env, streams)
    first = pd.Series([K.ACTIONS[effective_move(nb, s, P[H, s])] for s in range(n)]).value_counts()

    save_network(chosen['net'], out / 'dqn_policy_net.pt', env['rec'], cfg, best, cnn_dir)
    np.save(out / 'policy.npy', P)
    pd.DataFrame(camp_rows).to_csv(out / 'campaigns.csv', index=False)
    suggestions(world, nb, P, q[1]).to_csv(out / 'suggestions.csv', index=False)
    pred.to_csv(out / 'q_predictions.csv', index=False)
    write_tables(out, runs, score, seed_camps, eff)
    fig_learning(runs, cfg, ref, out)
    fig_sample_efficiency(eff, ref, out)
    fig_prediction(pred, met, out)
    fig_policy_map(world, nb, P, out)

    summary = dict(
        method=DISPLAY, prediction=met, plan=chosen['plan'], campaign=K.campaign_summary(camp_rows),
        training=dict(seconds=float(sum(res['seconds'] for res in runs)), episodes=E, seeds=cfg['seeds'],
                      parameters=n_params(chosen['net']), seconds_per_seed=[float(res['seconds']) for res in runs],
                      env_moves_per_seed=E * H, gradient_updates_per_seed=[int(res['updates']) for res in runs],
                      device=str(device), threads=a.threads),
        reported_seed=best,
        selection=dict(rule='best mean training return (simulator reward) over the last 10 % of episodes',
                       episodes_used=last, last_returns=score),
        plan_all_seeds=mean_sd([res['plan'] for res in runs], PLAN_KEYS),
        campaign_all_seeds=mean_sd(seed_camps, CAMPAIGN_KEYS),
        sample_efficiency=efficiency_table(eff),
        first_move_counts=first.to_dict(),
        first_move_same_next_recipe_as_optimum=float(np.mean(nb[np.arange(n), P[H]] == nb[np.arange(n), env['P_opt'][H]])),
        reference=ref, config=cfg, cnn_dir=str(cnn_dir), quick=bool(a.quick),
        honesty='Trained only on world_severity (settings model fitted to out-of-fold CNN verdicts); measured labels '
                'are used only to grade plans, campaigns and forecasts. Settings moved together across slicer '
                'conditions, so no move is a causal effect of a single setting.')
    K.save_json(summary, out / 'summary.json')
    report(summary, eff)
    log(f'Done in {time.time() - t_all:.0f} s -> {out}')


# Command-line entry point.
def main():
    a = parse_args()
    cfg = config(a)
    out, cnn_dir = a.out.resolve(), a.cnn_dir.resolve()
    missing = [f for f in ('recipe_world.csv', 'all_layer_predictions.csv') if not (cnn_dir / f).exists()]
    if missing:                    # fail before the results folder (and its log.txt) is created
        sys.exit(f'{cnn_dir} has no {" or ".join(missing)}: run 1_cnn_predict.py first (or pass --cnn-dir)')
    out.mkdir(parents=True, exist_ok=True)
    tee = Tee(out / 'log.txt')
    try:
        run(a, cfg, out, cnn_dir)
    except Exception:
        tee.file.write(traceback.format_exc())          # the console gets the traceback from Python itself
        raise
    finally:
        tee.close()


if __name__ == '__main__':
    main()
