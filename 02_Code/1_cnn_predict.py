# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 1_cnn_predict.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Method 1: grade stringing in layer photos with StringNet and other CNNs under recipe-held-out cross-validation, then fit settings models on the CNN verdicts.
# Inputs  : 01_Data/ (Excel tables, layer photos, image_index.csv)
# Outputs : 03_Results/cnn/ (fold metrics, out-of-fold predictions, trained models, settings models, figures)
# Usage   : python 1_cnn_predict.py --train | --leakage | --final | --merge | --predict IMAGE --speed S --distance D --temperature T --nozzle N
# ==================================================================================================
"""METHOD 1 - CNN: predict stringing from layer photos, then suggest retraction speed, retraction distance and
nozzle temperature.

Step 1  StringNet (ordinal CNN with a camera-coverage head) and baselines are trained with recipe-held-out
        5-fold cross-validation (every print of a slicer recipe is in one fold).
Step 2  Every print gets an out-of-fold CNN verdict: the expected rubric label 0-3 (0.5 p_low + 2 p_med + 3 p_high).
Step 3  Settings models learn verdict = f(retraction speed, retraction distance, nozzle temperature, nozzle) from the
        CNN-labelled prints only (no human labels), out of fold -> 'recipe_world.csv' and the settings suggestions.

Usage (from 02_Code). WARNING: every training mode overwrites 03_Results/cnn; GPU training is not bit-for-bit
reproducible, so retrained numbers will differ slightly from the shipped ones.
  python 1_cnn_predict.py --all                             # whole CNN stage in one process (2 CV repeats, leakage, final, merge)
  python 1_cnn_predict.py --train --models stringnet --part a  # one GPU worker (run_all.ps1 starts several at once)
  python 1_cnn_predict.py --train --repeat 1 --models stringnet --part a_r1   # second CV repeat (metrics only)
  python 1_cnn_predict.py --leakage                         # the IJPEM 2026 paper's random image split, for comparison
  python 1_cnn_predict.py --final --models stringnet        # model for --predict: trained on 99 of 124 prints, the other 25 pick the checkpoint
  python 1_cnn_predict.py --merge                           # combine workers, metrics, figures, suggestions
  python 1_cnn_predict.py --predict crop.jpg --speed 30 --distance 1.5 --temperature 228 --nozzle 0.4
--predict expects the same kind of photo as the dataset: a grayscale-able crop of the gap between the two towers
(it is resized to 250 x 200, not cropped), taken in the upper half of the print - early layers show no strings yet.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import cnn_core as C
import common as K
import plotstyle as ps
import matplotlib.pyplot as plt
from model import CLASSES, FULL_SIZE, SIZE, build, class_probs, n_params

OUT = K.CNN_DIR
PARTS = OUT / 'parts'
MODELS_DIR = OUT / 'models'
DEFAULT_MODELS = ['logreg', 'tinycnn', 'resnet18_imagenet', 'stringnet_compact', 'stringnet']
PCOLS = ['p_low', 'p_medium', 'p_high']
log = K.log


# ------------------------------------------------------------------ shared data for one worker
def prepare(device, with_classical=True):
    idx = C.load_index(K.DATA)
    log('Loading', len(idx), 'frames')
    imgs = C.load_images(K.DATA, idx.file.tolist())
    sel = C.select_frames(idx, 32)
    X_full = torch.from_numpy(imgs[:, None]).to(device)
    X_tiny = torch.cat([F.interpolate(X_full[i:i + 512].float(), size=(SIZE[1], SIZE[0]), mode='bicubic', antialias=True,
                                      align_corners=False).clamp(0, 255).round().to(torch.uint8) for i in range(0, len(X_full), 512)])
    d = dict(idx=idx, imgs=imgs, sel=sel, Xs={SIZE: X_tiny, FULL_SIZE: X_full}, X_full=X_full,
             Y=torch.as_tensor(idx.y.values, device=device),
             COV=torch.as_tensor(idx.camera_reading.values, dtype=torch.float32, device=device),
             runs=idx[['run_id', 'recipe', 'y']].drop_duplicates().reset_index(drop=True))
    if with_classical:
        d['feats'] = C.classical_features(imgs[sel.row.values])
        d['pos'] = {r: i for i, r in enumerate(sel.row.values)}
    return d


# Fit a classical baseline (e.g. logistic regression) on precomputed image features and return test-set class probabilities.
def classical_prob(d, m, tr_rows, te_rows):
    F_ = d['feats'].get(m, d['feats']['logreg'])
    return C.fit_classical(m, F_[[d['pos'][r] for r in tr_rows]], d['idx'].y.values[tr_rows], F_[[d['pos'][r] for r in te_rows]])


KEEP = ['row', 'file', 'run_id', 'recipe', 'y', 'layer', 'camera_reading']


# ------------------------------------------------------------------ step 1: recipe-held-out cross-validation (one worker)
def train_part(models, part, device, repeat=0):
    """repeat 0 = the folds every other script uses; repeat 1 = a second, differently shuffled 5-fold split that only
    adds cross-validation evidence (10 test folds in total) for the CNN metrics."""
    d = prepare(device, with_classical=any(m in C.CLASSICAL for m in models))
    out = PARTS / part
    out.mkdir(parents=True, exist_ok=True); MODELS_DIR.mkdir(parents=True, exist_ok=True)
    idx, sel = d['idx'], d['sel']
    rows, oof, hists, layers, params, folds = [], [], [], [], {}, {}
    if 'stringnet' in models and repeat == 0:
        C.fig_samples(idx, d['imgs'], OUT)
    for fold, parts in C.grouped_splits(d['runs'], repeat, K.N_FOLDS):
        folds.update({r: fold for r in parts['test']})
        pick = lambda s: sel[sel.run_id.isin(parts[s])]
        tr, va, te = pick('train').row.values, pick('val').row.values, pick('test')
        for m in models:
            t0 = time.time()
            if m in C.CLASSICAL:
                prob, cov, hist, best_epoch = classical_prob(d, m, tr, te.row.values), np.full(len(te), np.nan), None, np.nan
            else:
                spec = C.DEEP[m]
                X = d['Xs'][spec['size']]
                model, hist, best_epoch, _ = C.train_deep(spec, X, d['Y'], d['COV'], tr, va, device, seed=1000 * repeat + fold)
                params[m] = n_params(model)
                prob, cov = C.predict(model, X, te.row.values, device)
                all_te = idx[idx.run_id.isin(parts['test'])]
                pa, _ = C.predict(model, X, all_te.index.values, device)
                layers.append(all_te[['run_id', 'recipe', 'y', 'layer', 'layers_in_print', 'progress']].assign(
                    model=m, repeat=repeat, fold=fold, p_low=pa[:, 0], p_medium=pa[:, 1], p_high=pa[:, 2]))
                hists.append(pd.DataFrame(hist).assign(protocol='grouped', repeat=repeat, fold=fold, model=m))
                if fold == 0 and repeat == 0:
                    torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                                'spec': {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
                                'name': m, 'classes': CLASSES, 'size': list(spec['size'])}, MODELS_DIR / f'{m}_fold0.pt')
                    if m == 'stringnet':
                        C.fig_gradcam(model, d['X_full'], te.reset_index(drop=True), prob, device, OUT)
                del model
                if device == 'cuda':
                    torch.cuda.empty_cache()
            secs = time.time() - t0
            fm, rm = C.metrics(te.y.values, prob), C.metrics(*C.run_level(te, prob)[:2])
            for lvl, mm in [('frame', fm), ('run', rm)]:
                rows.append(dict(protocol='grouped', repeat=repeat, fold=fold, model=m, level=lvl, train_seconds=secs, best_epoch=best_epoch, **mm))
            oof.append(te[KEEP].assign(model=m, repeat=repeat, fold=fold, p_low=prob[:, 0], p_medium=prob[:, 1], p_high=prob[:, 2], coverage_pred=cov))
            log(f'[{part}] r{repeat} fold {fold} {m:>18}: frame acc {fm["accuracy"]:.3f} F1 {fm["macro_f1"]:.3f} | print F1 {rm["macro_f1"]:.3f} | {secs:.0f}s')
    pd.DataFrame(rows).to_csv(out / 'fold_metrics.csv', index=False)
    pd.concat(oof).to_csv(out / 'oof_frames.csv', index=False)
    if layers:
        pd.concat(layers).to_csv(out / 'all_layers.csv', index=False)
        pd.concat(hists).to_csv(out / 'histories.csv', index=False)
    if repeat == 0:
        pd.Series(folds, name='fold').rename_axis('run_id').to_csv(out / 'run_folds.csv')
    K.save_json(params, out / 'params.json')
    log(f'[{part}] done')


# ------------------------------------------------------------------ the IJPEM 2026 paper's protocol (random frame split)
def leakage_part(part, device, models=('logreg', 'tinycnn', 'stringnet')):
    d = prepare(device)
    out = PARTS / part
    out.mkdir(parents=True, exist_ok=True)
    sel, rows = d['sel'], []
    for fold, (dev, test) in enumerate(StratifiedKFold(K.N_FOLDS, shuffle=True, random_state=42).split(sel, sel.y)):
        tr, va = train_test_split(dev, test_size=.2, stratify=sel.y.values[dev], random_state=43)
        tr_rows, va_rows, te = sel.row.values[tr], sel.row.values[va], sel.iloc[test]
        for m in models:
            if m in C.CLASSICAL:
                prob = classical_prob(d, m, tr_rows, te.row.values)
            else:
                spec = C.DEEP[m]
                model, _, _, _ = C.train_deep(spec, d['Xs'][spec['size']], d['Y'], d['COV'], tr_rows, va_rows, device, seed=fold)
                prob, _ = C.predict(model, d['Xs'][spec['size']], te.row.values, device)
                del model
            fm, rm = C.metrics(te.y.values, prob), C.metrics(*C.run_level(te, prob)[:2])
            for lvl, mm in [('frame', fm), ('run', rm)]:
                rows.append(dict(protocol='random', fold=fold, model=m, level=lvl, **mm))
            log(f'[{part}] random fold {fold} {m:>10}: frame acc {fm["accuracy"]:.3f}')
    pd.DataFrame(rows).to_csv(out / 'fold_metrics.csv', index=False)


# ------------------------------------------------------------------ final models for --predict: 99 of 124 prints train, 25 pick the checkpoint
def final_models(models, device):
    d = prepare(device, with_classical=False)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    runs, sel = d['runs'], d['sel']
    tr_i, va_i = next(StratifiedGroupKFold(5, shuffle=True, random_state=7).split(runs, runs.y, runs.recipe))
    tr = sel[sel.run_id.isin(set(runs.run_id.iloc[tr_i]))].row.values
    va = sel[sel.run_id.isin(set(runs.run_id.iloc[va_i]))].row.values
    for m in models:
        spec = C.DEEP[m]
        model, _, best_epoch, secs = C.train_deep(spec, d['Xs'][spec['size']], d['Y'], d['COV'], tr, va, device, seed=123)
        torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                    'spec': {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
                    'name': m, 'classes': CLASSES, 'size': list(spec['size']), 'best_epoch': best_epoch},
                   MODELS_DIR / f'{m}_final.pt')
        log(f'final {m}: best epoch {best_epoch}, {secs:.0f}s')


# ------------------------------------------------------------------ merge + step 2 + step 3
def ensemble_rows(oof, layers, run_fold):
    """'stringnet_ensemble' = mean probabilities of the two StringNet backbones (no extra training)."""
    a, b = oof[oof.model == 'stringnet'], oof[oof.model == 'stringnet_compact']
    if a.empty or b.empty:
        return oof, layers, []
    m = a.merge(b[['row', 'repeat'] + PCOLS], on=['row', 'repeat'], suffixes=('', '_b'))
    for c in PCOLS:
        m[c] = (m[c] + m[c + '_b']) / 2
    ens = m.drop(columns=[c + '_b' for c in PCOLS]).assign(model='stringnet_ensemble', coverage_pred=np.nan)
    rows = []
    for (rp, f), g in ens.groupby(['repeat', 'fold']):
        p = g[PCOLS].to_numpy()
        for lvl, mm in [('frame', C.metrics(g.y.values, p)), ('run', C.metrics(*C.run_level(g, p)[:2]))]:
            rows.append(dict(protocol='grouped', repeat=rp, fold=f, model='stringnet_ensemble', level=lvl, train_seconds=np.nan, best_epoch=np.nan, **mm))
    la, lb = layers[layers.model == 'stringnet'], layers[layers.model == 'stringnet_compact']
    lm = la.merge(lb[['run_id', 'layer', 'repeat'] + PCOLS], on=['run_id', 'layer', 'repeat'], suffixes=('', '_b'))
    for c in PCOLS:
        lm[c] = (lm[c] + lm[c + '_b']) / 2
    layers = pd.concat([layers, lm.drop(columns=[c + '_b' for c in PCOLS]).assign(model='stringnet_ensemble')])
    return pd.concat([oof, ens]), layers, rows


def settings_study(rec, verdict, rfold):
    """Step 3: settings -> CNN verdict, out of fold. Scored against the CNN target AND the measured labels."""
    groups = (rec[K.NOZZLE].astype(str) + '_' + rec.condition.astype(str)).to_numpy()
    X, rows, preds = K.settings_matrix(rec), [], {}
    for name, (label, make) in K.settings_models().items():
        p = K.oof_settings_prediction(rec, verdict, rfold, name)
        preds[name] = p
        lco = np.full(len(rec), np.nan)                   # whole slicer conditions held out (new region of settings)
        for tr, te in GroupKFold(5).split(X, verdict, groups):
            lco[te] = np.clip(make().fit(X[tr], verdict[tr]).predict(X[te]), 0, 3)
        rows.append(dict(model=name, label=label, mae_vs_cnn=float(np.abs(p - verdict).mean()),
                         mae_vs_measured=float(np.abs(p - rec.measured).mean()),
                         spearman_vs_measured=float(stats.spearmanr(p, rec.measured)[0]) if np.std(p) > 0 else 0.,
                         class_acc_vs_measured=float((K.label_class(p) == rec.measured_class).mean()),
                         mae_condition_out_vs_measured=float(np.abs(lco - rec.measured).mean())))
    return pd.DataFrame(rows), preds


def suggestions(rec, world, nb):
    """Per nozzle: the printed recipes predicted cleanest. Per recipe: the best single tuning move."""
    per_noz = []
    for noz, g in rec.assign(pred=world).groupby(K.NOZZLE):
        for _, r in g.sort_values('pred').head(3).iterrows():
            per_noz.append({'nozzle_mm': noz, 'recipe': r.recipe, **{K.SHORT[s]: r[s] for s in K.SETTINGS},
                            'predicted_stringing_0to3': round(r.pred, 2), 'measured_label': r.measured})
    per_rec = []
    for i, r in rec.iterrows():
        moves = [(a, int(nb[i, a])) for a in range(1, len(K.ACTIONS)) if int(nb[i, a]) != i]
        a, j = min(moves, key=lambda t: world[t[1]]) if moves else (0, i)
        if world[j] >= world[i]:
            a, j = 0, i
        nxt = rec.iloc[j]
        per_rec.append({'recipe': r.recipe, 'nozzle_mm': r[K.NOZZLE], **{f'{K.SHORT[s]}_now': r[s] for s in K.SETTINGS},
                        'predicted_now': round(world[i], 2), 'suggested_move': K.ACTIONS[a],
                        **{f'{K.SHORT[s]}_next': nxt[s] for s in K.SETTINGS}, 'predicted_next': round(world[j], 2),
                        'measured_now': r.measured, 'measured_next': nxt.measured})
    return pd.DataFrame(per_noz), pd.DataFrame(per_rec)


# Plot the CNN verdict against each setting for the 0.4 mm nozzle, with the settings model's out-of-fold prediction.
def fig_settings_response(rec, verdict, world, out):
    sub = rec[K.NOZZLE].to_numpy() == .4
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.9), sharey=True)
    for ax, s in zip(axs, K.SETTINGS):
        x = rec[s].to_numpy()
        for c, col, name in zip(range(3), ps.CLASS_COLORS, CLASSES):
            m = sub & (rec.measured_class.to_numpy() == c)
            ax.scatter(x[m], verdict[m], s=34, color=col, edgecolor='white', linewidth=.8, label=f'measured {name}', zorder=3)
        o = np.argsort(x[sub])
        ax.plot(x[sub][o], pd.Series(world[sub][o]).rolling(5, center=True, min_periods=1).mean(), color=ps.ORANGE, lw=2,
                label='settings model (out of fold)')
        ax.set(xlabel=s, title=f'Stringing vs {K.SHORT[s]} (0.4 mm nozzle)')
    axs[0].set_ylabel('CNN stringing verdict (0 none … 3 severe)')
    axs[0].legend(fontsize=7.5, loc='lower left')
    fig.tight_layout(); fig.savefig(out / 'fig_settings_response.png'); plt.close(fig)


# Bar chart of each settings model's error against the measured labels (held-out recipes and slicer conditions).
def fig_settings_models(study, out):
    s = study[study.model != 'constant'].sort_values('mae_vs_measured')
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    y = np.arange(len(s))
    ax.barh(y - .19, s.mae_vs_measured, .36, color=ps.BLUE, label='held-out recipes')
    ax.barh(y + .19, s.mae_condition_out_vs_measured, .36, color=ps.ORANGE, label='held-out slicer conditions')
    for yy, v1, v2 in zip(y, s.mae_vs_measured, s.mae_condition_out_vs_measured):
        ax.text(v1 + .01, yy - .19, f'{v1:.2f}', va='center', fontsize=7.5, color=ps.INK2)
        ax.text(v2 + .01, yy + .19, f'{v2:.2f}', va='center', fontsize=7.5, color=ps.INK2)
    ax.set_yticks(y, s.label); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set(xlabel='Mean absolute error vs measured label (0-3), trained on CNN verdicts only',
           title='Settings models: predicting stringing from speed, distance, temperature')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'fig_settings_models.png'); plt.close(fig)


# Merge the parallel CNN workers' outputs, write the cross-validated metrics, fit the settings models and suggest settings windows.
def merge():
    ps.apply()
    parts = sorted([p for p in PARTS.iterdir() if p.is_dir()], key=lambda p: (p / 'fold_metrics.csv').stat().st_mtime
                   if (p / 'fold_metrics.csv').exists() else 0)            # oldest first, so 'keep=last' keeps the newest
    cat = lambda name: pd.concat([pd.read_csv(p / name) for p in parts if (p / name).exists()], ignore_index=True)
    fm, oof, layers, hist = cat('fold_metrics.csv'), cat('oof_frames.csv'), cat('all_layers.csv'), cat('histories.csv')
    for df_ in (fm, oof, layers, hist):
        df_['repeat'] = (df_['repeat'] if 'repeat' in df_.columns else 0)
        df_['repeat'] = df_['repeat'].fillna(0).astype(int)
    # Guard against double counting when several part folders hold the same model/fold (keep the newest file's row).
    fm = fm.drop_duplicates(['protocol', 'repeat', 'fold', 'model', 'level'], keep='last')
    oof = oof.drop_duplicates(['row', 'model', 'repeat'], keep='last')
    layers = layers.drop_duplicates(['run_id', 'layer', 'model', 'repeat'], keep='last')
    hist = hist.drop_duplicates(['protocol', 'repeat', 'fold', 'model', 'epoch'], keep='last')
    run_fold = cat('run_folds.csv').drop_duplicates('run_id').set_index('run_id').fold
    common_fold = K.recipe_folds()
    assert (common_fold.reindex(run_fold.index) == run_fold).all(), 'fold mismatch between CNN workers and common.py'
    params = {}
    for p in parts:
        if (p / 'params.json').exists():
            params.update(json.loads((p / 'params.json').read_text()))
    oof, layers, ens_rows = ensemble_rows(oof, layers, run_fold)
    fm = pd.concat([fm, pd.DataFrame(ens_rows)], ignore_index=True)
    fm.to_csv(OUT / 'cv_fold_metrics.csv', index=False)
    mcols = ['accuracy', 'macro_f1', 'qwk', 'mae', 'recall_low', 'recall_medium', 'recall_high', 'ece']
    g = fm.groupby(['protocol', 'level', 'model'])
    summary = g[mcols].mean().add_suffix('_mean').join(g[mcols].std().add_suffix('_std')).join(g.size().rename('folds')).reset_index()
    summary['label'] = summary.model.map({**C.LABELS, 'stringnet_ensemble': 'StringNet ensemble (R18 + compact)'})
    summary.to_csv(OUT / 'cv_summary.csv', index=False)
    oof, layers = oof[oof.repeat == 0], layers[layers.repeat == 0]          # downstream methods use the shared folds
    oof.to_csv(OUT / 'oof_frame_predictions.csv', index=False)
    layers.to_csv(OUT / 'all_layer_predictions.csv', index=False)
    hist.to_csv(OUT / 'histories.csv', index=False)
    runs_o = oof.groupby(['model', 'run_id']).agg(recipe=('recipe', 'first'), y=('y', 'first'), fold=('fold', 'first'),
                                                  **{c: (c, 'mean') for c in PCOLS}).reset_index()
    runs_o['expected_label'] = K.expected_label(runs_o[PCOLS].to_numpy())
    runs_o.to_csv(OUT / 'oof_run_predictions.csv', index=False)
    run_fold.to_csv(OUT / 'run_folds.csv')

    # figures (v2 library)
    C.LABELS['stringnet_ensemble'] = 'StringNet ensemble (both backbones)'
    C.fig_comparison(summary, OUT); C.fig_confusions(oof, OUT); C.fig_learning(hist, OUT); C.fig_leakage(summary, OUT)
    ttab = C.timeline_tables(layers[layers.model.isin(C.TIMELINE)])
    ttab.to_csv(OUT / 'detection_timeline.csv', index=False)
    C.fig_timeline(layers[layers.model.isin(C.TIMELINE)], ttab, OUT)
    cov_r = C.fig_coverage(oof, OUT)

    # step 2 + 3: CNN verdicts -> settings models -> recipe world and suggestions
    rec = K.load_recipes()
    rfold = K.recipe_fold_array(rec, run_fold)
    verdict = K.cnn_recipe_verdicts(rec, K.PRIMARY_CNN)
    study, preds = settings_study(rec, verdict, rfold)
    study.to_csv(OUT / 'settings_models.csv', index=False)
    best = study[study.model != 'constant'].sort_values('mae_vs_cnn').iloc[0].model      # chosen WITHOUT human labels
    world = preds[best]
    nb, _ = K.transition_table(rec)
    w = rec.drop(columns=['runs']).assign(rfold=rfold, cnn_verdict=verdict, world_severity=world,
                                         **{f'pred_{k}': v for k, v in preds.items()})
    w.to_csv(OUT / 'recipe_world.csv', index=False)
    per_noz, per_rec = suggestions(rec, world, nb)
    per_noz.to_csv(OUT / 'suggestions_per_nozzle.csv', index=False)
    per_rec.to_csv(OUT / 'suggestions_per_recipe.csv', index=False)
    # Recommended settings window per nozzle: the range of each setting over recipes whose CNN verdict is low
    # (verdict <= 1.0, i.e. CNN says 'low'), with how many of those recipes were really measured low (scoring only).
    win = []
    for noz, g in rec.assign(v=verdict).groupby(K.NOZZLE):
        lo = g[g.v <= 1.0]
        row = {'nozzle_mm': noz, 'recipes': len(g), 'cnn_low_recipes': len(lo)}
        for s in K.SETTINGS:
            row[f'{K.SHORT[s]}_min'], row[f'{K.SHORT[s]}_max'] = (float(lo[s].min()), float(lo[s].max())) if len(lo) else (np.nan, np.nan)
        row['measured_low_share_inside'] = float((lo.measured_class == 0).mean()) if len(lo) else np.nan
        win.append(row)
    pd.DataFrame(win).to_csv(OUT / 'suggested_windows.csv', index=False)
    fig_settings_response(rec, verdict, world, OUT)
    fig_settings_models(study, OUT)
    direction = {K.SHORT[s]: float(stats.spearmanr(rec[s][rec[K.NOZZLE] == .4], verdict[rec[K.NOZZLE] == .4])[0]) for s in K.SETTINGS}

    # the one-step (greedy) suggestion evaluated as a closed-loop tuning campaign on the measured prints
    streams = K.LayerStreams(rec)
    measured = rec.measured.to_numpy()
    camp = [K.run_campaign(s, K.greedy_chooser(world, nb), streams, measured) for s in range(len(rec))]
    pd.DataFrame(camp).to_csv(OUT / 'campaigns_method1.csv', index=False)
    cs = K.campaign_summary(camp)
    log('Method 1 campaign:', {k: round(v, 3) for k, v in cs.items()})

    sel = lambda m, lvl, c: float(summary[(summary.protocol == 'grouped') & (summary.level == lvl) & (summary.model == m)][c].iloc[0])
    report = dict(primary_cnn=K.PRIMARY_CNN, parameters=params, coverage_r=cov_r, world_model=best,
                  world_model_label=K.settings_models()[best][0],
                  cnn_verdict_vs_measured=dict(mae=float(np.abs(verdict - measured).mean()),
                                               spearman=float(stats.spearmanr(verdict, measured)[0]),
                                               class_acc=float((K.label_class(verdict) == rec.measured_class).mean())),
                  direction_spearman_0p4mm=direction, campaign=cs,
                  primary_metrics={lvl: {c: sel(K.PRIMARY_CNN, lvl, c) for c in ['accuracy_mean', 'macro_f1_mean', 'qwk_mean']}
                                   for lvl in ['frame', 'run']})
    K.save_json(report, OUT / 'summary.json')
    show = summary[summary.protocol == 'grouped'].pivot(index='model', columns='level', values=['accuracy_mean', 'macro_f1_mean'])
    log('CNN cross-validation:\n' + show.round(3).to_string())
    log('Settings models:\n' + study.round(3).to_string())
    log('World model:', best, '| suggestions written to', OUT)


# ------------------------------------------------------------------ predict a new print + suggest settings
def predict(images, speed, distance, temperature, nozzle, model_name=K.PRIMARY_CNN):
    from PIL import Image
    ck = MODELS_DIR / f'{model_name}_final.pt'
    if not ck.exists():
        ck = MODELS_DIR / f'{model_name}_fold0.pt'
    c = torch.load(ck, map_location='cpu', weights_only=True)
    s = c['spec']
    m = build(s['arch'], s['head'], s['aux'], pretrained=False); m.load_state_dict(c['state_dict']); m.eval()
    x = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert('L').resize(tuple(c['size'])), dtype=np.float32) / 255
                                   for f in images]))[:, None]
    with torch.inference_mode():
        p = class_probs(m(x)).numpy()
    mean = p.mean(0)
    sev = float(mean @ K.CLASS_LABEL)
    res = {'model': model_name, 'frames': [{'image': str(f), 'class': CLASSES[int(q.argmax())],
                                             'probabilities': dict(zip(CLASSES, np.round(q, 3).tolist()))} for f, q in zip(images, p)],
           'print_verdict': {'class': CLASSES[int(mean.argmax())], 'stringing_0to3': round(sev, 2)}}
    if None not in (speed, distance, temperature, nozzle):
        w = pd.read_csv(OUT / 'recipe_world.csv')
        sc = StandardScaler().fit(w[K.SETTINGS])
        here = sc.transform(pd.DataFrame([[speed, distance, temperature]], columns=K.SETTINGS))[0]
        g = w[(w[K.NOZZLE] - nozzle).abs() < 1e-6]
        good = g[g.world_severity <= 1.0]
        if res['print_verdict']['class'] == 'low':
            res['suggestion'] = 'Predicted low stringing: keep these settings.'
        elif len(good):
            dist = ((sc.transform(good[K.SETTINGS]) - here) ** 2).sum(1)
            t = good.iloc[int(np.argmin(dist))]
            res['suggestion'] = {'target_recipe': t.recipe, 'predicted_stringing_0to3': round(float(t.world_severity), 2),
                                 **{f'{K.SHORT[k]} ({K.UNITS[k]})': {'now': v, 'suggested': round(float(t[k]), 1), 'change': round(float(t[k]) - v, 1)}
                                    for k, v in zip(K.SETTINGS, [speed, distance, temperature])}}
        else:
            res['suggestion'] = 'No printed recipe with this nozzle is predicted low; try the 0.4 mm nozzle settings in suggestions_per_nozzle.csv.'
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


# Command-line entry point: choose the stage to run (train, leakage, final, merge or predict).
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all', action='store_true', help='whole CNN stage in one process (overwrites 03_Results/cnn)')
    ap.add_argument('--train', action='store_true'); ap.add_argument('--leakage', action='store_true')
    ap.add_argument('--final', action='store_true'); ap.add_argument('--merge', action='store_true')
    ap.add_argument('--models', default=','.join(DEFAULT_MODELS)); ap.add_argument('--part', default='all')
    ap.add_argument('--repeat', type=int, default=0, help='0 = the shared folds; 1 = a second CV repeat (metrics only)')
    ap.add_argument('--predict', nargs='+', metavar='IMAGE'); ap.add_argument('--speed', type=float); ap.add_argument('--distance', type=float)
    ap.add_argument('--temperature', type=float); ap.add_argument('--nozzle', type=float); ap.add_argument('--model', default=K.PRIMARY_CNN)
    a = ap.parse_args()
    ps.apply()
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    models = [m for m in a.models.split(',') if m]
    if a.predict is not None:
        return predict(a.predict, a.speed, a.distance, a.temperature, a.nozzle, a.model)
    if not (a.all or a.train or a.leakage or a.final or a.merge):
        ap.print_help()          # never start a long, results-overwriting run by accident
        return
    log('Device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '(no CUDA GPU: training will be slow)')
    OUT.mkdir(parents=True, exist_ok=True)
    if a.all:
        import shutil
        shutil.rmtree(PARTS, ignore_errors=True)                 # fresh run: no stale worker outputs to merge
        for rep in (0, 1):
            train_part(models, f'all_r{rep}', device, rep)
    if a.train:
        train_part(models, a.part, device, a.repeat)
    if a.leakage or a.all:
        leakage_part('leak', device)                            # own folder: never overwrites a training part
    if a.final or a.all:
        final_models([m for m in models if m in ('stringnet', 'stringnet_compact')] or ['stringnet'], device)
    if a.merge or a.all:
        merge()


if __name__ == '__main__':
    main()
