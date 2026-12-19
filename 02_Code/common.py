# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : common.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Shared paths, data loading, recipe-grouped folds, tuning environment, settings models and the campaign protocol.
# Inputs  : 01_Data/01_Excel and 03_Results/cnn
# Outputs : returned objects for the method scripts
# Usage   : imported by every method script (not run directly)
# ==================================================================================================
"""Shared pieces used by every script in this project.

* paths and column names
* data loading: 124 prints (runs), 108 slicer recipes, 12,308 layer frames
* the recipe-grouped cross-validation folds (all prints of a recipe stay together)
* the recipe-tuning environment: states, the 7 tuning moves, dynamic programming
* the settings models that predict stringing from retraction speed / distance / temperature
* the closed-loop "tuning campaign" protocol that scores every method on REAL measured prints

All method scripts import this file, so every method sees the same data, folds and rules:
    1_cnn_predict.py  2_reinforcement_dqn.py  3_q_learning.py  4_novel_visor.py  5_compare_all.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------ paths
CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
DATA = PROJECT / '01_Data'            # 01_Excel/, 02_Images/ (copied from Stringing_Dataset)
RESULTS = PROJECT / '03_Results'      # cnn/, dqn/, qlearning/, novel/, comparison/
CNN_DIR = RESULTS / 'cnn'

# ------------------------------------------------------------------ names and constants
CLASSES = ['low', 'medium', 'high']
SETTINGS = ['Retraction speed (mm/s)', 'Retraction distance (mm)', 'Nozzle temperature (°C)']
SHORT = dict(zip(SETTINGS, ['speed', 'distance', 'temperature']))
UNITS = dict(zip(SETTINGS, ['mm/s', 'mm', '°C']))
NOZZLE = 'Nozzle diameter (mm)'
LABEL = 'Quality label (0 to 3)'
CLASS_LABEL = np.array([0.5, 2.0, 3.0])   # rubric label each class stands for (low = labels 0 and 1)
PRIMARY_CNN = 'stringnet'                 # the CNN whose verdicts feed the RL methods and the campaigns
N_FOLDS, FOLD_SEED = 5, 42                # identical to the v2 study (repeat 0)
H, GAMMA, STEP_SD = 10, 0.9, 0.5          # tuning horizon (prints), discount, minimum size of a tuning move (SD)
ACTIONS = ['stay', '+ speed', '− speed', '+ distance', '− distance', '+ temperature', '− temperature']


# Print a time-stamped log line.
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# Write an object as indented JSON, converting NumPy values.
def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda v: v.item() if hasattr(v, 'item') else str(v)),
                          encoding='utf-8')


def label_class(v):
    """Rubric label (0-3, possibly averaged) -> class index: 0 low (0-1), 1 medium (2), 2 high (3)."""
    v = np.asarray(v, dtype=float)
    return np.where(v <= 1.5, 0, np.where(v <= 2.5, 1, 2))


def expected_label(p):
    """Class probabilities (n, 3) -> expected rubric label on the 0-3 scale."""
    return np.asarray(p, dtype=float) @ CLASS_LABEL


# ------------------------------------------------------------------ data
def load_runs() -> pd.DataFrame:
    """One row per print (124). Settings are the slicer set points; label is the 0-3 rubric score."""
    book = DATA / '01_Excel' / 'Actual_runs_124.xlsx'
    actual = pd.read_excel(book, sheet_name='Actual runs', engine='openpyxl')
    key = pd.read_excel(book, sheet_name='Run key', engine='openpyxl')
    actual.columns = [c.replace('Â', '') for c in actual.columns]
    assert len(actual) == len(key) == 124
    runs = pd.concat([key.reset_index(drop=True), actual.reset_index(drop=True)], axis=1).rename(columns={
        'Run ID': 'run_id', 'Recipe (first print)': 'recipe', 'Slicer condition': 'condition',
        'Print of the recipe (1, 2 or 3)': 'print_no', 'Print date': 'date', 'Layers': 'layers'})
    runs['label'] = runs[LABEL].astype(float)
    runs['y'] = runs['Stringing class'].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    return runs


def load_recipes(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per slicer recipe (108), index 0..107 = the state index used by every method.
    measured = mean rubric label of its prints (repeats always agree); first_run = the print used in campaigns."""
    runs = load_runs() if runs is None else runs
    r = runs.sort_values(['recipe', 'print_no'])
    g = r.groupby('recipe', sort=True)
    rec = g.agg(**{c: (c, 'first') for c in SETTINGS + [NOZZLE]}, measured=('label', 'mean'), prints=('run_id', 'count'),
                condition=('condition', 'first'), first_run=('run_id', 'first')).reset_index()
    rec['runs'] = rec.recipe.map(g.run_id.agg(list))
    rec['measured_class'] = label_class(rec.measured)
    assert len(rec) == 108
    return rec


def load_frames(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per layer frame (12,308) with its print's class, recipe and the camera's gap-coverage reading."""
    runs = load_runs() if runs is None else runs
    idx = pd.read_csv(DATA / '02_Images' / 'image_index.csv')
    idx = idx.merge(runs[['run_id', 'recipe', NOZZLE]], on='run_id', validate='many_to_one')
    idx['y'] = idx.stringing_class.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    idx['upper_half'] = idx.upper_half.astype(str).str.lower().eq('true')
    idx['progress'] = idx.layer / idx.layers_in_print
    return idx.reset_index(drop=True)


def recipe_folds(frames: pd.DataFrame | None = None, k: int = N_FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """run_id -> test fold. StratifiedGroupKFold over prints grouped by recipe (identical to the v2 study)."""
    frames = load_frames() if frames is None else frames
    runs = frames[['run_id', 'recipe', 'y']].drop_duplicates().reset_index(drop=True)
    fold = pd.Series(-1, index=runs.run_id)
    for f, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(runs, runs.y, runs.recipe)):
        fold[runs.run_id.iloc[te].values] = f
    assert (fold >= 0).all()
    return fold


def recipe_fold_array(rec: pd.DataFrame, folds: pd.Series) -> np.ndarray:
    """Test fold of every recipe (its prints all share one fold)."""
    return np.array([int(folds[r]) for r in rec.first_run])


# ------------------------------------------------------------------ tuning environment
def transition_table(rec: pd.DataFrame, step_sd: float = STEP_SD):
    """nb[s, a] = recipe printed next when move a is applied at recipe s (same nozzle only).
    a = 0 stay; 1/2 raise/lower speed; 3/4 raise/lower distance; 5/6 raise/lower temperature.
    A move goes to the nearest printed recipe whose chosen setting changed by >= step_sd standard deviations
    in that direction (stay if there is none)."""
    z = StandardScaler().fit_transform(rec[SETTINGS])
    noz = rec[NOZZLE].to_numpy()
    n = len(rec)
    nb = np.zeros((n, len(ACTIONS)), int)
    for i in range(n):
        same = np.flatnonzero(noz == noz[i])
        nb[i, 0] = i
        for j in range(len(SETTINGS)):
            for k, sign in enumerate([1, -1]):
                ok = same[sign * (z[same, j] - z[i, j]) >= step_sd]
                nb[i, 1 + 2 * j + k] = i if len(ok) == 0 else int(ok[np.argmin(((z[ok] - z[i]) ** 2).sum(1))])
    return nb, z


def state_features(rec: pd.DataFrame) -> np.ndarray:
    """Standardised settings + nozzle one-hot (input of the DQN; remaining-moves fraction is appended by the agent)."""
    z = StandardScaler().fit_transform(rec[SETTINGS])
    noz = pd.get_dummies(rec[NOZZLE].astype(str)).to_numpy(float)
    return np.hstack([z, noz]).astype(np.float32)


def dp_plan(sev: np.ndarray, nb: np.ndarray, horizon: int = H, gamma: float = GAMMA):
    """Exact finite-horizon dynamic programming (Bellman backward induction) for reward -sev[next]/3.
    P[r, s] = best move with r moves left; V[r, s] = its value."""
    n = len(sev)
    V, P = np.zeros((horizon + 1, n)), np.zeros((horizon + 1, n), int)
    reward = -np.asarray(sev, float)[nb] / 3
    for r in range(1, horizon + 1):
        q = reward + (gamma * V[r - 1][nb] if r > 1 else 0)
        P[r], V[r] = q.argmax(1), q.max(1)
    return P, V


# Follow plan P from a start recipe for a number of moves and return the recipes visited.
def rollout(P: np.ndarray, nb: np.ndarray, start: int, horizon: int = H) -> list:
    s, path = start, []
    for step in range(horizon):
        s = int(nb[s, P[horizon - step, s]])
        path.append(s)
    return path


def evaluate_plan(P, nb, sensor, measured, V_opt=None, horizon: int = H) -> dict:
    """Open-loop 10-move plan from every start recipe; scored on the MEASURED label of the final recipe."""
    finals, costs, rets = [], [], []
    for s0 in range(len(measured)):
        path = rollout(P, nb, s0, horizon)
        finals.append(path[-1]); costs.append(np.mean(measured[path]))
        rets.append(sum(-sensor[s] / 3 * GAMMA ** t for t, s in enumerate(path)))
    finals = np.array(finals)
    out = dict(measured_final=float(measured[finals].mean()), success=float((label_class(measured[finals]) == 0).mean()),
               path_cost=float(np.mean(costs)), sensor_final=float(sensor[finals].mean()))
    if V_opt is not None:
        out['return_gap'] = float(np.mean(V_opt[horizon] - np.array(rets)))
    return out


# ------------------------------------------------------------------ settings models ("what stringing will these settings give?")
def settings_models() -> dict:
    """Regressors from [speed, distance, temperature, nozzle] to a 0-3 stringing score.
    'physics' is the novel monotone model: stringing may only fall with retraction speed and distance and only
    rise with nozzle temperature (domain knowledge about oozing), nozzle unconstrained."""
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.linear_model import RidgeCV
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    return {
        'constant': ('Constant (mean)', lambda: DummyRegressor()),
        'ridge_quad': ('Ridge, quadratic', lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                                                 RidgeCV(alphas=np.logspace(-3, 3, 13)))),
        'knn': ('k-nearest neighbours', lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(5, weights='distance'))),
        'gp': ('Gaussian process', lambda: make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel(1.) * RBF(np.ones(4), (1e-2, 1e2)) + WhiteKernel(.1, (1e-4, 1e1)), normalize_y=True, random_state=0))),
        'rf': ('Random forest', lambda: RandomForestRegressor(200, max_depth=4, min_samples_leaf=3, random_state=42, n_jobs=2)),
        'gbr': ('Gradient boosting (XGBoost-style)', lambda: GradientBoostingRegressor(
            n_estimators=300, learning_rate=.05, max_depth=2, subsample=.8, random_state=0)),
        'physics': ('Physics-monotone boosting (novel)', lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=4, l2_regularization=1.,
            monotonic_cst=[-1, -1, 1, 0], random_state=0)),
    }


# The three settings and the nozzle diameter of each recipe, as a matrix.
def settings_matrix(rec: pd.DataFrame) -> np.ndarray:
    return rec[SETTINGS + [NOZZLE]].to_numpy(float)


def oof_settings_prediction(rec: pd.DataFrame, target: np.ndarray, rfold: np.ndarray, name: str) -> np.ndarray:
    """Out-of-fold prediction of `target` from settings: every recipe is predicted by a model that never saw it."""
    make = settings_models()[name][1]
    X, y = settings_matrix(rec), np.asarray(target, float)
    out = np.full(len(y), np.nan)
    for f in np.unique(rfold):
        tr, te = rfold != f, rfold == f
        out[te] = np.clip(make().fit(X[tr], y[tr]).predict(X[te]), 0, 3)
    return out


# ------------------------------------------------------------------ CNN outputs (written by 1_cnn_predict.py)
def cnn_recipe_verdicts(rec: pd.DataFrame, model: str = PRIMARY_CNN, cnn_dir: Path = CNN_DIR) -> np.ndarray:
    """Out-of-fold CNN expected label (0-3) of every recipe, averaged over its prints."""
    o = pd.read_csv(cnn_dir / 'oof_run_predictions.csv')
    o = o[o.model == model]
    o['sev'] = expected_label(o[['p_low', 'p_medium', 'p_high']].to_numpy())
    per_run = o.set_index('run_id').sev
    v = np.array([np.mean([per_run[r] for r in runs]) for runs in rec.runs])
    assert not np.isnan(v).any()
    return v


def load_world(cnn_dir: Path = CNN_DIR) -> pd.DataFrame:
    """recipe_world.csv from 1_cnn_predict.py: one row per recipe (same order as load_recipes) with
    measured, cnn_verdict and world_severity (out-of-fold settings model trained on CNN verdicts)."""
    w = pd.read_csv(cnn_dir / 'recipe_world.csv')
    assert len(w) == 108
    return w


class LayerStreams:
    """Per-layer CNN probabilities (out-of-fold) for the first print of every recipe, in layer order:
    what the camera model reports while a test print of that recipe is being printed."""

    # Index the CNN's layer-by-layer probabilities of every print, by recipe, for replaying test prints.
    def __init__(self, rec: pd.DataFrame, model: str = PRIMARY_CNN, cnn_dir: Path = CNN_DIR):
        d = pd.read_csv(cnn_dir / 'all_layer_predictions.csv')
        d = d[d.model == model]
        self.data = {}
        for i, run in enumerate(rec.first_run):
            g = d[d.run_id == run].sort_values('layer')
            assert len(g), f'no layer predictions for {run}'
            self.data[i] = (g[['p_low', 'p_medium', 'p_high']].to_numpy(float), g.progress.to_numpy(float))

    # Layer stream of the print(s) of recipe i.
    def __call__(self, i: int):
        return self.data[i]


def full_print_verdict(probs: np.ndarray, progress: np.ndarray) -> dict:
    """Verdict after the whole print: mean class probabilities of the later-half frames (as the CNN was trained)."""
    p = probs[progress > .5].mean(0)
    return dict(cls=int(p.argmax()), sev=float(p @ CLASS_LABEL), p=p)


def run_campaign(start: int, choose_next, streams: LayerStreams, measured: np.ndarray, max_prints: int = H, stopper=None) -> dict:
    """Closed-loop tuning campaign on real data, identical for every method.

    Print the current recipe; the CNN watches it layer by layer and gives a verdict (whole print, or earlier if
    `stopper` aborts/accepts). A 'low' verdict means the tuner accepts the settings and stops. Otherwise the method
    picks the next recipe with choose_next(s, path, verdicts, moves_left); returning s means 'nothing better to try'.
    The campaign's answer is the printed recipe with the best CNN verdict. It is scored on that recipe's MEASURED
    rubric label (never seen by any method). material = printed layers / layers of one full print, summed."""
    s, path, verdicts, material = int(start), [], [], 0.0
    for k in range(max_prints):
        probs, prog = streams(s)
        if stopper is None:
            t, v = len(probs), full_print_verdict(probs, prog)
        else:
            t, v = stopper(probs, prog, s)       # -> (layers printed, verdict dict with 'cls' and 'sev')
        material += t / len(probs)
        path.append(s); verdicts.append(v)
        if v['cls'] == 0 or k == max_prints - 1:
            break
        nxt = choose_next(s, path, verdicts, max_prints - k - 1)
        if nxt is None or int(nxt) == s:
            break
        s = int(nxt)
    sevs = [v['sev'] for v in verdicts]
    best = len(sevs) - 1 - int(np.argmin(sevs[::-1]))          # best verdict, latest on ties
    final = path[best]
    return dict(start=int(start), final=int(final), prints=len(path), material=float(material),
                measured_final=float(measured[final]), success=bool(label_class(measured[final]) == 0),
                accepted=bool(verdicts[-1]['cls'] == 0),
                false_accept=bool(verdicts[-1]['cls'] == 0 and label_class(measured[path[-1]]) != 0),
                path=';'.join(map(str, path)))


# Average success, measured label, prints, filament and false accepts over campaigns.
def campaign_summary(rows: list) -> dict:
    d = pd.DataFrame(rows)
    return dict(success=float(d.success.mean()), measured_final=float(d.measured_final.mean()), prints=float(d.prints.mean()),
                material=float(d.material.mean()), false_accept=float(d.false_accept.mean()), campaigns=len(d))


def policy_chooser(P: np.ndarray, nb: np.ndarray):
    """Use a time-indexed policy table (dynamic programming, Q-learning or DQN): P[moves_left, s] -> move index."""
    # Move along the greedy plan P for the number of prints left.
    def choose(s, path, verdicts, moves_left):
        return int(nb[s, P[min(int(moves_left), P.shape[0] - 1), s]])
    return choose


def greedy_chooser(pred: np.ndarray, nb: np.ndarray):
    """One-step suggestion (Method 1): the unvisited neighbouring recipe with the lowest predicted stringing,
    taken only if it promises a better print than the verdict just observed."""
    # Move to the untried neighbouring recipe with the lowest predicted stringing.
    def choose(s, path, verdicts, moves_left):
        cands = [int(x) for x in nb[s, 1:] if int(x) != s and int(x) not in path]
        if not cands:
            return s
        best = min(cands, key=lambda j: pred[j])
        return best if pred[best] < verdicts[-1]['sev'] else s
    return choose
