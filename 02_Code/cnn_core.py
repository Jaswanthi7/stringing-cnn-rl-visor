# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : cnn_core.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Shared CNN machinery: image loading, recipe-grouped splits, training loops, classical baselines, metrics and CNN figures.
# Inputs  : 01_Data/02_Images/ and the frame index (through common.py)
# Outputs : returned arrays and data frames; figures written by the calling script
# Usage   : imported by 1_cnn_predict.py (not run directly)
# ==================================================================================================
"""Stage 1: recognising print-level stringing severity from layer images.

Protocols
  grouped  repeated 5-fold cross-validation; whole recipes (all prints of a slicer recipe) are held out
           together (StratifiedGroupKFold). An inner recipe-grouped validation split chooses the checkpoint;
           each test fold is scored once. Repeat 0 / fold 0 reproduces the v1 split exactly.
  random   5-fold split of frames that ignores prints (the protocol of the 2025 IJPEM paper). It is run
           only to measure how much a random image split inflates accuracy.
Models: majority, logistic regression, PCA+RBF SVM, gradient boosting, TinyCNN (v1), StringNet (proposed)
        with three ablations, and an ImageNet-pretrained ResNet-18. Bootstrap rows are never used.
"""
import argparse, json, time, math, os, stat, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import plotstyle as ps
import matplotlib.pyplot as plt
from model import CLASSES, SIZE, FULL_SIZE, build, class_probs, n_params

AUX_WEIGHT = .5
# Pretrained-backbone settings (proposed model, its ablations and the plain ResNet-18 reference share them).
R18 = dict(size=FULL_SIZE, aug='full', lr=3e-4, head_lr_mult=10, wd=1e-4, epochs=15, patience=6, sched='onecycle',
           arch='stringnet_r18')
DEEP = {
    'tinycnn': dict(label='TinyCNN (v1)', arch='tiny', head='ce', aux=False, size=SIZE, aug='brightness',
                    lr=1e-3, wd=1e-3, epochs=30, patience=8, sched='plateau'),
    'resnet18_imagenet': dict(R18, label='ResNet-18 (ImageNet, softmax)', arch='resnet18', head='ce', aux=False),
    'stringnet_compact': dict(label='StringNet-Compact (from scratch)', arch='stringnet', head='ordinal', aux=True,
                              size=FULL_SIZE, aug='full', lr=2e-3, wd=5e-4, epochs=40, patience=12, sched='onecycle'),
    'stringnet': dict(R18, label='StringNet (proposed)', head='ordinal', aux=True),
    'stringnet_ce_aux': dict(R18, label='StringNet: softmax head', head='ce', aux=True),
    'stringnet_ord_noaux': dict(R18, label='StringNet: no coverage head', head='ordinal', aux=False),
    'stringnet_ce_noaux': dict(R18, label='StringNet: neither (softmax, no coverage)', head='ce', aux=False),
}
CLASSICAL = {'majority': 'Majority class', 'logreg': 'Logistic regression (16×12 px)',
             'svm': 'PCA + RBF SVM (64×50 px)', 'gboost': 'Gradient boosting (32×25 px)'}
LABELS = {**CLASSICAL, **{k: v['label'] for k, v in DEEP.items()}}
TIMELINE = ['stringnet', 'stringnet_compact', 'tinycnn']
ABLATION = ['stringnet_ce_noaux', 'stringnet_ce_aux', 'stringnet_ord_noaux', 'stringnet']
PCOLS = ['p_low', 'p_medium', 'p_high']


# Print a time-stamped log line.
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# Stop with a clear message if an image is a cloud placeholder that is not downloaded.
def check_local(p):
    st = os.stat(p)
    if hasattr(st, 'st_flags') and st.st_flags & getattr(stat, 'SF_DATALESS', 0x40000000):
        raise RuntimeError(f'iCloud file is not downloaded: {p}. Download the dataset in Finder first.')


# ------------------------------------------------------------------ data
def load_index(root):
    for p in [root / '02_Images/image_index.csv', root / '01_Excel/Actual_runs_124.xlsx']:
        check_local(p)
    idx = pd.read_csv(root / '02_Images/image_index.csv')
    key = pd.read_excel(root / '01_Excel/Actual_runs_124.xlsx', sheet_name='Run key', engine='openpyxl')
    key = key[['Run ID', 'Recipe (first print)', 'Nozzle diameter (mm)']].rename(
        columns={'Run ID': 'run_id', 'Recipe (first print)': 'recipe', 'Nozzle diameter (mm)': 'nozzle'})
    idx = idx.merge(key, on='run_id', validate='many_to_one')
    assert idx.recipe.notna().all()
    idx['y'] = idx.stringing_class.map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    idx['upper_half'] = idx.upper_half.astype(str).str.lower().eq('true')
    idx['progress'] = idx.layer / idx.layers_in_print
    return idx.reset_index(drop=True)


# Load all layer photos as grayscale arrays, in parallel threads.
def load_images(root, files, workers=8):
    # Load and resize one layer photo.
    def one(f):
        p = root / '02_Images' / f
        check_local(p)
        with Image.open(p) as im:
            im = im.convert('L')
            if im.size != FULL_SIZE:
                im = im.resize(FULL_SIZE, Image.BICUBIC)
            return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(one, files, chunksize=64)))


def select_frames(idx, per_run):
    """Up to per_run evenly spaced later-half frames per print (v1 rule)."""
    out = []
    for _, g in idx[idx.upper_half].groupby('run_id', sort=False):
        g = g.sort_values('layer')
        out.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(per_run, len(g))).astype(int))])
    return pd.concat(out).rename_axis('row').reset_index()


# Recipe-grouped, class-stratified outer folds, each with an inner validation split for early stopping.
def grouped_splits(runs, repeat, n_folds):
    outer = StratifiedGroupKFold(n_folds, shuffle=True, random_state=42 + repeat)
    for fold, (dev, test) in enumerate(outer.split(runs, runs.y, runs.recipe)):
        sub = runs.iloc[dev]
        tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=43 + repeat).split(sub, sub.y, sub.recipe))
        parts = {'train': sub.iloc[tr], 'val': sub.iloc[va], 'test': runs.iloc[test]}
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            assert not set(parts[a].recipe) & set(parts[b].recipe), 'recipe leakage'
        yield fold, {k: set(v.run_id) for k, v in parts.items()}


# ------------------------------------------------------------------ deep training
def augment(x, kind):
    B, d = x.shape[0], x.device
    if kind == 'brightness':  # v1: mild brightness only
        return (x * (.9 + .2 * torch.rand(B, 1, 1, 1, device=d))).clamp(0, 1)
    flip = torch.rand(B, device=d) < .5           # towers are left-right symmetric; never flip vertically
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    u = lambda s: (torch.rand(B, device=d) * 2 - 1) * s
    ang, sc = u(math.radians(4)), 1 + u(.06)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, u(.05)], 1), torch.stack([sin, cos, u(.05)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), padding_mode='border',
                      align_corners=False)
    m = x.mean((2, 3), keepdim=True)
    x = (x - m) * (.85 + .3 * torch.rand(B, 1, 1, 1, device=d)) + m * (.88 + .24 * torch.rand(B, 1, 1, 1, device=d))
    return (x + .015 * torch.randn_like(x)).clamp(0, 1)


# Training loss: class-weighted ordinal (CORAL) or cross-entropy, plus the coverage auxiliary loss.
def loss_fn(out, y, cov, w_class):
    w = w_class[y]
    if 'ordinal' in out:
        t = torch.stack([y > 0, y > 1], 1).float()
        per = F.binary_cross_entropy_with_logits(out['ordinal'].float(), t, reduction='none').sum(1)
    else:
        per = F.cross_entropy(out['logits'].float(), y, reduction='none')
    loss = (w * per).sum() / w.sum()
    if 'coverage' in out:
        m = ~torch.isnan(cov)
        if m.any():
            loss = loss + AUX_WEIGHT * F.binary_cross_entropy_with_logits(out['coverage'].float()[m], cov[m])
    return loss


# Class probabilities (and coverage estimates) of a model for the given frames, in batches.
@torch.inference_mode()
def predict(model, X, rows, device, bs=256):
    model.eval()
    P, C = [], []
    for i in range(0, len(rows), bs):
        b = torch.as_tensor(rows[i:i + bs], device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model(X[b].float() / 255)
        P.append(class_probs(out).cpu())
        C.append(torch.sigmoid(out['coverage'].float()).cpu() if 'coverage' in out else torch.full((len(b),), float('nan')))
    return torch.cat(P).numpy(), torch.cat(C).numpy()


# Train one deep model (AdamW, learning-rate schedule, augmentation); keep the checkpoint with the best validation macro F1.
def train_deep(spec, X, Y, COV, tr, va, device, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = build(spec['arch'], spec['head'], spec['aux']).to(device)
    y_tr = Y[torch.as_tensor(tr, device=device)].cpu().numpy()
    counts = np.bincount(y_tr, minlength=3)
    if (counts == 0).any():
        raise RuntimeError(f'a class has no training frames: {counts}')
    w_class = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=device)
    # Discriminative learning rates: a pretrained backbone gets the base LR, new layers head_lr_mult times more.
    backbone = {id(p) for p in model.backbone.parameters()} if hasattr(model, 'backbone') else set()
    groups = [dict(params=[p for p in model.parameters() if id(p) in backbone], lr=spec['lr']),
              dict(params=[p for p in model.parameters() if id(p) not in backbone], lr=spec['lr'] * spec.get('head_lr_mult', 1))]
    groups = [g for g in groups if g['params']]
    opt = torch.optim.AdamW(groups, weight_decay=spec['wd'])
    bs = 64
    steps = math.ceil(len(tr) / bs)
    if spec['sched'] == 'onecycle':
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups], total_steps=spec['epochs'] * steps, pct_start=.2)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=3, factor=.5)
    gen = torch.Generator().manual_seed(seed)
    y_va = Y[torch.as_tensor(va, device=device)].cpu().numpy()
    best, best_state, best_epoch, stale, hist, t0 = (-1, 1e9), None, 0, 0, [], time.time()
    for epoch in range(1, spec['epochs'] + 1):
        model.train()
        perm = torch.as_tensor(tr)[torch.randperm(len(tr), generator=gen)]
        tl = tc = tn = 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs].to(device)
            if len(b) < 2:
                continue
            xb, yb, cb = augment(X[b].float() / 255, spec['aug']), Y[b], COV[b]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                out = model(xb)
            loss = loss_fn(out, yb, cb, w_class)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if spec['sched'] == 'onecycle':
                sched.step()
            tl += float(loss.detach()) * len(b); tn += len(b)
            tc += int((class_probs(out).argmax(1) == yb).sum())
        vprob, _ = predict(model, X, va, device)
        vf1 = f1_score(y_va, vprob.argmax(1), labels=[0, 1, 2], average='macro', zero_division=0)
        vloss = float(-np.log(np.clip(vprob[np.arange(len(y_va)), y_va], 1e-7, 1)).mean())
        if spec['sched'] == 'plateau':
            sched.step(vf1)
        hist.append(dict(epoch=epoch, train_loss=tl / tn, train_accuracy=tc / tn, val_nll=vloss,
                         val_accuracy=accuracy_score(y_va, vprob.argmax(1)), val_macro_f1=vf1, lr=opt.param_groups[0]['lr']))
        if vf1 > best[0] + 1e-5 or (abs(vf1 - best[0]) <= 1e-5 and vloss < best[1]):
            best, best_epoch, stale = (vf1, vloss), epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= spec['patience']:
                break
    model.load_state_dict(best_state)
    return model, hist, best_epoch, time.time() - t0


# ------------------------------------------------------------------ classical baselines
def classical_features(imgs):
    # Downscale every photo to w x h and flatten it, for the classical baselines.
    def down(w, h):
        return np.stack([np.asarray(Image.fromarray(im).resize((w, h), Image.BICUBIC), dtype=np.float32).ravel() / 255
                         for im in imgs])
    return {'logreg': down(16, 12), 'svm': down(64, 50), 'gboost': down(32, 25)}


# Fit a classical baseline (majority, logistic regression, SVM, gradient boosting) and return test probabilities.
def fit_classical(name, Xtr, ytr, Xte):
    if name == 'majority':
        p = np.zeros((len(Xte), 3)); p[:, np.bincount(ytr, minlength=3).argmax()] = 1
        return p
    model = {'logreg': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight='balanced', max_iter=3000)),
             'svm': lambda: make_pipeline(StandardScaler(), PCA(60, random_state=0),
                                          SVC(C=3, gamma='scale', class_weight='balanced', probability=True, random_state=0)),
             'gboost': lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=.06, max_leaf_nodes=15,
                                                              l2_regularization=1., class_weight='balanced',
                                                              early_stopping=False, random_state=0)}[name]()
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)


# ------------------------------------------------------------------ metrics
def metrics(y, prob):
    p = prob.argmax(1)
    conf, correct = prob.max(1), (p == y)
    ece = 0.
    edges = np.linspace(0, 1, 11)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += abs(correct[m].mean() - conf[m].mean()) * m.mean()
    r = recall_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    qwk = cohen_kappa_score(y, p, labels=[0, 1, 2], weights='quadratic') if len(set(p)) > 1 else 0.
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0),
                qwk=float(np.nan_to_num(qwk)), mae=float(np.abs(y - p).mean()), recall_low=r[0], recall_medium=r[1],
                recall_high=r[2], ece=float(ece))


# Average frame probabilities per print to get print-level labels and probabilities.
def run_level(frames, prob):
    d = pd.DataFrame(prob, columns=CLASSES).assign(run_id=frames.run_id.values, y=frames.y.values)
    g = d.groupby('run_id').agg(y=('y', 'first'), **{c: (c, 'mean') for c in CLASSES})
    return g.y.to_numpy(), g[CLASSES].to_numpy(), g.index.to_numpy()


# ------------------------------------------------------------------ interpretability
def gradcam(model, x):
    """Grad-CAM on StringNet's last residual stage for the severity score (ordinal) or the top class."""
    model.eval()
    with torch.enable_grad():
        f = model.feature_map(x)
        f.retain_grad()
        z = model.neck(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))
        score = model.rank(z)[:, 0] if model.head_type == 'ordinal' else model.cls(z).max(1).values
        score.sum().backward()
        cam = F.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
    return cam.detach().cpu().numpy()


# ------------------------------------------------------------------ figures
def _clean(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# Grid of later-layer photos from five random prints of each class.
def fig_samples(idx, imgs, out):
    fig, axs = plt.subplots(3, 5, figsize=(10, 5.6))
    rng = np.random.default_rng(3)
    for r, c in enumerate(CLASSES):
        runs = idx[idx.stringing_class == c].run_id.unique()
        for k, run in enumerate(rng.choice(runs, 5, replace=False)):
            g = idx[(idx.run_id == run) & idx.upper_half].sort_values('layer')
            row = g.iloc[int(len(g) * .8)]
            ax = axs[r, k]
            ax.imshow(imgs[row.name], cmap='gray', vmin=0, vmax=255); _clean(ax)
            ax.set_title(f'{c} · layer {row.layer}/{row.layers_in_print}', fontsize=8.5, fontweight='normal', color=ps.INK2)
    fig.suptitle('Later-layer frames from five random prints of each class (rows: low, medium, high)', x=.02, ha='left',
                 fontsize=11, fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_samples.png'); plt.close(fig)


# Bar chart of frame and print macro F1 for every recognition model.
def fig_comparison(summary, out):
    s = summary[summary.protocol == 'grouped']
    order = [m for m in ['majority', 'logreg', 'svm', 'gboost', 'tinycnn', 'resnet18_imagenet', 'stringnet_compact', 'stringnet',
                         'stringnet_ensemble'] if m in set(s.model) and m in LABELS]
    fig, ax = plt.subplots(figsize=(8.6, .55 * len(order) + 1.4))
    y = np.arange(len(order))
    for k, (lvl, col, name) in enumerate([('frame', ps.BLUE, 'Frame level'), ('run', ps.ORANGE, 'Print level (mean of frames)')]):
        d = s[s.level == lvl].set_index('model').loc[order]
        bars = ax.barh(y + (k - .5) * .38, d.macro_f1_mean, .36, xerr=d.macro_f1_std, color=col, label=name,
                       error_kw=dict(ecolor=ps.INK2, lw=.8, capsize=2), edgecolor='white', linewidth=1)
        for b, v, e in zip(bars, d.macro_f1_mean, d.macro_f1_std.fillna(0)):
            ax.text(v + e + .015, b.get_y() + b.get_height() / 2, f'{v:.2f}', va='center', fontsize=7.5, color=ps.INK2)
    ax.set_yticks(y, [LABELS[m] for m in order]); ax.invert_yaxis(); ax.set_xlim(0, 1.12)
    ax.set_xlabel('Macro F1 on held-out recipes (mean ± SD over folds)'); ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2); ax.set_title('Recognition models under recipe-grouped cross-validation')
    fig.tight_layout(); fig.savefig(out / 'fig_dl_comparison.png'); plt.close(fig)


# Row-normalised out-of-fold confusion matrices of the main models.
def fig_confusions(oof, out):
    models = [m for m in ['stringnet', 'resnet18_imagenet', 'tinycnn'] if m in set(oof.model)]
    if not models:
        return
    fig, axs = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.5), squeeze=False)
    for ax, m in zip(axs[0], models):
        d = oof[oof.model == m]
        cm = confusion_matrix(d.y, d[PCOLS].to_numpy().argmax(1), labels=[0, 1, 2])
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap=ps.BLUES, vmin=0, vmax=1); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{norm[i, j]:.0%}\n{cm[i, j]}', ha='center', va='center', fontsize=8.5,
                        color='white' if norm[i, j] > .55 else ps.INK)
        ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(LABELS[m], fontsize=9.5)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle('Out-of-fold confusion matrices, frame level (row-normalised; counts below)', x=.02, ha='left',
                 fontsize=10.5, fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_confusion.png'); plt.close(fig)


# Training loss and validation curves of fold 0.
def fig_learning(hist, out):
    h = hist[(hist.protocol == 'grouped') & (hist.repeat == 0) & (hist.fold == 0)]
    models = [m for m in ['stringnet', 'resnet18_imagenet', 'stringnet_compact', 'tinycnn'] if m in set(h.model)]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.7))
    for k, m in enumerate(models):
        d = h[h.model == m]
        axs[0].plot(d.epoch, d.train_loss, color=ps.SERIES[k], label=f'{LABELS[m]}: train')
        axs[0].plot(d.epoch, d.val_nll, color=ps.SERIES[k], ls='--', lw=1.5, label=f'{LABELS[m]}: validation')
        axs[1].plot(d.epoch, d.val_macro_f1, color=ps.SERIES[k], label=LABELS[m])
    axs[0].set(xlabel='Epoch', ylabel='Loss', title='Training loss (solid) and validation NLL (dashed)')
    axs[1].set(xlabel='Epoch', ylabel='Validation macro F1', ylim=(0, 1), title='Validation macro F1 selects the checkpoint')
    axs[0].legend(fontsize=7.5); axs[1].legend(fontsize=8, loc='lower right')
    fig.tight_layout(); fig.savefig(out / 'fig_learning_curves.png'); plt.close(fig)


# Frame accuracy with a random photo split against the recipe-held-out split.
def fig_leakage(summary, out, paper_acc=.97):
    models = [m for m in ['logreg', 'tinycnn', 'stringnet'] if m in set(summary[summary.protocol == 'random'].model)]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(len(models))
    for k, (prot, col, name) in enumerate([('random', ps.ORANGE, 'Random frame split (paper protocol)'),
                                           ('grouped', ps.BLUE, 'Recipe-grouped split (this study)')]):
        d = summary[(summary.protocol == prot) & (summary.level == 'frame')].set_index('model').loc[models]
        bars = ax.bar(x + (k - .5) * .36, d.accuracy_mean, .34, yerr=d.accuracy_std, color=col, label=name,
                      error_kw=dict(ecolor=ps.INK2, lw=.8, capsize=2), edgecolor='white', linewidth=1)
        for b, v in zip(bars, d.accuracy_mean):      # value inside the bar, clear of the error bar
            ax.text(b.get_x() + b.get_width() / 2, v - .05, f'{v:.1%}', ha='center', va='top', fontsize=8.5, color='white', fontweight='semibold')
    ax.axhline(paper_acc, color=ps.INK2, lw=1, ls=':', label=f'IJPEM 2026 paper, CNN on a random split (reported): {paper_acc:.0%}')
    ax.set_xticks(x, [LABELS[m] for m in models]); ax.set_ylim(0, 1.1); ax.set_ylabel('Frame accuracy')
    ax.grid(axis='x', visible=False); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=1, fontsize=8)
    ax.set_title('Same models, two ways to split the data')
    fig.tight_layout(); fig.savefig(out / 'fig_leakage.png'); plt.close(fig)


# Accuracy of the StringNet ablations (heads and pooling).
def fig_ablation(summary, out):
    s = summary[summary.protocol == 'grouped'].set_index(['level', 'model'])
    models = [m for m in ABLATION if ('frame', m) in s.index]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    x = np.arange(len(models))
    for k, (lvl, col, name) in enumerate([('frame', ps.BLUE, 'Frame level'), ('run', ps.ORANGE, 'Print level')]):
        v = [s.loc[(lvl, m), 'macro_f1_mean'] for m in models]; e = [s.loc[(lvl, m), 'macro_f1_std'] for m in models]
        bars = ax.bar(x + (k - .5) * .36, v, .34, yerr=e, color=col, label=name,
                      error_kw=dict(ecolor=ps.INK2, lw=.8, capsize=2), edgecolor='white', linewidth=1)
        ps.bar_labels(ax, bars, v)
    names = {'stringnet_ce_noaux': 'softmax\nno coverage', 'stringnet_ce_aux': 'softmax\n+ coverage',
             'stringnet_ord_noaux': 'ordinal\nno coverage', 'stringnet': 'ordinal + coverage\n(proposed)'}
    ax.set_xticks(x, [names[m] for m in models]); ax.set_ylim(0, 1.1); ax.set_ylabel('Macro F1')
    ax.grid(axis='x', visible=False); ax.legend(loc='lower right'); ax.set_title('Ablation of the StringNet heads (same backbone)')
    fig.tight_layout(); fig.savefig(out / 'fig_ablation.png'); plt.close(fig)


# Print-level accuracy by tenth of print progress, from the layers printed so far.
def timeline_tables(tl):
    tl = tl.copy()
    tl['decile'] = np.clip(np.ceil(tl.progress * 10), 1, 10).astype(int)
    rows = []
    for m, d in tl.groupby('model'):
        for t in range(1, 11):
            sub = d[d.decile <= t]
            g = sub.groupby('run_id').agg(y=('y', 'first'), **{c: (c, 'mean') for c in PCOLS})
            fr = d[d.decile == t]
            rows.append(dict(model=m, progress=t / 10,
                             run_accuracy_causal=accuracy_score(g.y, g[PCOLS].to_numpy().argmax(1)),
                             run_macro_f1_causal=f1_score(g.y, g[PCOLS].to_numpy().argmax(1), labels=[0, 1, 2], average='macro', zero_division=0),
                             frame_accuracy=accuracy_score(fr.y, fr[PCOLS].to_numpy().argmax(1)) if len(fr) else np.nan))
    return pd.DataFrame(rows)


# Plot early-detection accuracy against print progress.
def fig_timeline(tl, ttab, out):
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for k, m in enumerate([m for m in TIMELINE if m in set(ttab.model)]):
        d = ttab[ttab.model == m]
        axs[0].plot(d.progress * 100, d.run_accuracy_causal, color=ps.SERIES[k], marker='o', ms=4, label=LABELS[m])
    axs[0].set(xlabel='Share of the print completed (%)', ylabel='Print-level accuracy (frames so far)', ylim=(0, 1.02),
               title='How early is the final severity predictable?')
    axs[0].legend(loc='lower right', fontsize=8)
    d = tl[tl.model == 'stringnet'].copy()
    if len(d):
        d['sev'] = d.p_medium + 2 * d.p_high
        d['decile'] = np.clip(np.ceil(d.progress * 10), 1, 10)
        for c, col in zip(range(3), ps.CLASS_COLORS):
            g = d[d.y == c].groupby('decile').sev.agg(['mean', 'std'])
            axs[1].plot(g.index * 10, g['mean'], color=col, marker='o', ms=4, label=f'true {CLASSES[c]}')
            axs[1].fill_between(g.index * 10, g['mean'] - g['std'], g['mean'] + g['std'], color=col, alpha=.12, lw=0)
        axs[1].set(xlabel='Share of the print completed (%)', ylabel='Expected class (0 low … 2 high)', ylim=(-.05, 2.05),
                   title='StringNet severity score as strings build up')
        axs[1].legend(loc='upper left', fontsize=8)
    fig.tight_layout(); fig.savefig(out / 'fig_timeline.png'); plt.close(fig)


# Grad-CAM maps of the severity score on correct and wrong held-out frames.
def fig_gradcam(model, X_full, frames, prob, device, out):
    pred, yv = prob.argmax(1), frames.y.values
    rng = np.random.default_rng(0)
    picks = []
    for c in range(3):
        ok, bad = np.flatnonzero((yv == c) & (pred == c)), np.flatnonzero((yv == c) & (pred != c))
        nb = min(1, len(bad)); nok = min(3 - nb, len(ok))
        picks += list(rng.choice(ok, nok, replace=False)) + list(rng.choice(bad, nb, replace=False))
    rows = torch.as_tensor(frames.row.values[picks], device=device)
    x = X_full[rows].float() / 255
    cams = gradcam(model, x)
    imgs = x[:, 0].cpu().numpy()
    fig, axs = plt.subplots(3, 3, figsize=(9.6, 7.4))
    for ax, img, cam, i in zip(axs.flat, imgs, cams, picks):
        ax.imshow(img, cmap='gray', vmin=0, vmax=1); ax.imshow(cam, cmap=ps.HEAT, vmin=0, vmax=1, alpha=.8); _clean(ax)
        t, p = CLASSES[yv[i]], CLASSES[pred[i]]
        ax.set_title(f'true {t} · predicted {p} (p={prob[i].max():.2f})' + ('' if t == p else ' · error'), fontsize=8.5,
                     fontweight='normal', color=ps.INK if t == p else ps.RED)
    for ax in list(axs.flat)[len(picks):]:
        ax.axis('off')
    fig.suptitle('Grad-CAM of the StringNet severity score on held-out frames (orange = evidence for more stringing)',
                 x=.02, ha='left', fontsize=10.5, fontweight='semibold')
    fig.tight_layout(); fig.savefig(out / 'fig_gradcam.png'); plt.close(fig)


# Scatter of the coverage head's estimate against the camera's gap reading.
def fig_coverage(oof, out):
    d = oof[(oof.model == 'stringnet') & oof.camera_reading.notna() & oof.coverage_pred.notna()]
    if d.empty:
        return None
    r = float(stats.pearsonr(d.camera_reading, d.coverage_pred)[0])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    hb = ax.hexbin(d.camera_reading, d.coverage_pred, gridsize=28, cmap=ps.BLUES, mincnt=1, bins='log', linewidths=.2, edgecolors='white')
    ax.plot([0, 1], [0, 1], color=ps.INK2, lw=1, ls=':')
    ax.set(xlabel='Camera reading: share of the gap holding strings', ylabel='StringNet coverage head (held-out)',
           xlim=(0, 1), ylim=(0, 1), title=f'Auxiliary head tracks the camera (r = {r:.2f})')
    ax.grid(False); fig.colorbar(hb, ax=ax, label='frames (log scale)', shrink=.8)
    fig.tight_layout(); fig.savefig(out / 'fig_coverage.png'); plt.close(fig)
    return r


def figures_from_results(out):
    """Redraw every figure except samples/Grad-CAM from the saved CSVs (no training)."""
    ps.apply()
    fm = pd.read_csv(out / 'dl_fold_metrics.csv')
    summary = pd.read_csv(out / 'dl_summary.csv')
    oof = pd.read_csv(out / 'oof_frame_predictions.csv')
    hist = pd.read_csv(out / 'histories.csv')
    fig_comparison(summary, out); fig_confusions(oof, out); fig_learning(hist, out); fig_leakage(summary, out); fig_ablation(summary, out)
    r = fig_coverage(oof, out)
    if (out / 'all_layer_predictions.csv').exists():
        tl = pd.read_csv(out / 'all_layer_predictions.csv')
        fig_timeline(tl, timeline_tables(tl), out)
    log(f'Figures redrawn from {out} ({len(fm)} fold rows); coverage r = {r}')


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path)
    ap.add_argument('--output', type=Path, default=Path('results'))
    ap.add_argument('--figures-only', action='store_true', help='redraw figures from saved results, no training')
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--frames-per-run', type=int, default=32)
    ap.add_argument('--models', default='all', help='comma list or "all"')
    ap.add_argument('--no-random-protocol', action='store_true')
    ap.add_argument('--quick', action='store_true', help='smoke test: 2 epochs, 1 repeat, 2 folds')
    ap.add_argument('--max-folds', type=int, default=None, help='debug: stop each repeat after this many folds')
    a = ap.parse_args()
    out = a.output
    if a.figures_only:
        return figures_from_results(out)
    if a.data_root is None:
        ap.error('--data-root is required')
    out.mkdir(parents=True, exist_ok=True); (out / 'models').mkdir(exist_ok=True)
    ps.apply()
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    deep = list(DEEP) if a.models == 'all' else [m for m in a.models.split(',') if m in DEEP]
    classical = list(CLASSICAL) if a.models == 'all' else [m for m in a.models.split(',') if m in CLASSICAL]
    if a.quick:
        for k in DEEP:
            DEEP[k] = dict(DEEP[k], epochs=2, patience=2)
        a.repeats, a.folds = 1, 2
    log('Device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')

    idx = load_index(a.data_root)
    log('Loading', len(idx), 'frames at', FULL_SIZE)
    imgs = load_images(a.data_root, idx.file.tolist())
    sel = select_frames(idx, a.frames_per_run)
    log('Selected', len(sel), 'later-half frames from', sel.run_id.nunique(), 'prints')
    X_full = torch.from_numpy(imgs[:, None]).to(device)
    X_tiny = torch.cat([F.interpolate(X_full[i:i + 512].float(), size=(SIZE[1], SIZE[0]), mode='bicubic', antialias=True,
                                      align_corners=False).clamp(0, 255).round().to(torch.uint8) for i in range(0, len(X_full), 512)])
    Xs = {SIZE: X_tiny, FULL_SIZE: X_full}
    Y = torch.as_tensor(idx.y.values, device=device)
    COV = torch.as_tensor(idx.camera_reading.values, dtype=torch.float32, device=device)
    feats = classical_features(imgs[sel.row.values])
    pos = {r: i for i, r in enumerate(sel.row.values)}            # image row -> position in sel / feats
    runs = idx[['run_id', 'recipe', 'y']].drop_duplicates().reset_index(drop=True)
    fig_samples(idx, imgs, out)

    fold_rows, oof, hists, timeline, run_fold, params, split0 = [], [], [], [], {}, {}, {}
    keep_cols = ['row', 'file', 'run_id', 'recipe', 'y', 'layer', 'camera_reading']

    # Store frame- and print-level metrics of one model on one test fold.
    def record(protocol, repeat, fold, model, frames, prob, extra):
        fm = metrics(frames.y.values, prob)
        ry, rp, _ = run_level(frames, prob)
        rm = metrics(ry, rp)
        fold_rows.append(dict(protocol=protocol, repeat=repeat, fold=fold, model=model, level='frame', n=len(frames), **fm, **extra))
        fold_rows.append(dict(protocol=protocol, repeat=repeat, fold=fold, model=model, level='run', n=len(ry), **rm, **extra))
        return fm, rm

    # Train and evaluate every requested model on one fold and keep its out-of-fold predictions.
    def run_models(protocol, repeat, fold, tr_rows, va_rows, te_frames, deep_list, classical_list, keep):
        te_rows = te_frames.row.values
        for m in classical_list:
            t0 = time.time()
            F_ = feats.get(m, feats['logreg'])
            prob = fit_classical(m, F_[[pos[r] for r in tr_rows]], idx.y.values[tr_rows], F_[[pos[r] for r in te_rows]])
            fm, rm = record(protocol, repeat, fold, m, te_frames, prob, dict(train_seconds=time.time() - t0, best_epoch=np.nan))
            log(f'  {protocol} r{repeat} f{fold} {m:>20}: frame F1 {fm["macro_f1"]:.3f} acc {fm["accuracy"]:.3f} | run F1 {rm["macro_f1"]:.3f}')
            if keep:
                oof.append(te_frames[keep_cols].assign(model=m, p_low=prob[:, 0], p_medium=prob[:, 1], p_high=prob[:, 2],
                                                       coverage_pred=np.nan))
        for m in deep_list:
            spec = DEEP[m]
            X = Xs[spec['size']]
            model, hist, best_epoch, secs = train_deep(spec, X, Y, COV, tr_rows, va_rows, device, seed=1000 * repeat + fold)
            params[m] = n_params(model)
            prob, cov = predict(model, X, te_rows, device)
            fm, rm = record(protocol, repeat, fold, m, te_frames, prob, dict(train_seconds=secs, best_epoch=best_epoch))
            hists.append(pd.DataFrame(hist).assign(protocol=protocol, repeat=repeat, fold=fold, model=m))
            log(f'  {protocol} r{repeat} f{fold} {m:>20}: frame F1 {fm["macro_f1"]:.3f} acc {fm["accuracy"]:.3f} | '
                f'run F1 {rm["macro_f1"]:.3f} | best epoch {best_epoch} | {secs:.0f}s')
            if keep:
                oof.append(te_frames[keep_cols].assign(model=m, p_low=prob[:, 0], p_medium=prob[:, 1], p_high=prob[:, 2],
                                                       coverage_pred=cov))
                if m in TIMELINE:
                    all_te = idx[idx.run_id.isin(set(te_frames.run_id))]
                    pa, _ = predict(model, X, all_te.index.values, device)
                    timeline.append(all_te[['run_id', 'y', 'layer', 'progress']].assign(
                        model=m, p_low=pa[:, 0], p_medium=pa[:, 1], p_high=pa[:, 2]))
                if fold == 0:
                    torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                                'spec': {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
                                'name': m, 'classes': CLASSES, 'size': list(spec['size']), 'best_epoch': best_epoch,
                                'test_runs': sorted(set(te_frames.run_id))}, out / 'models' / f'{m}.pt')
                    if m == 'stringnet':
                        fig_gradcam(model, X_full, te_frames.reset_index(drop=True), prob, device, out)
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()

    t_start = time.time()
    for repeat in range(a.repeats):
        for fold, parts in grouped_splits(runs, repeat, a.folds):
            if a.max_folds is not None and fold >= a.max_folds:
                break
            log(f'Grouped CV repeat {repeat} fold {fold}: prints train {len(parts["train"])} val {len(parts["val"])} test {len(parts["test"])}')
            if repeat == 0:
                run_fold.update({r: fold for r in parts['test']})
                if fold == 0:
                    split0 = {r: s for s, rs in parts.items() for r in rs}
            pick = lambda s: sel[sel.run_id.isin(parts[s])]
            run_models('grouped', repeat, fold, pick('train').row.values, pick('val').row.values, pick('test'),
                       deep, classical, keep=repeat == 0)
    if not a.no_random_protocol:
        rand_deep = [m for m in ['tinycnn', 'stringnet'] if m in deep]
        rand_cls = [m for m in ['logreg'] if m in classical]
        for fold, (dev, test) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=42).split(sel, sel.y)):
            tr, va = train_test_split(dev, test_size=.2, stratify=sel.y.values[dev], random_state=43)
            log(f'Random frame split fold {fold}: frames train {len(tr)} val {len(va)} test {len(test)}')
            run_models('random', 0, fold, sel.row.values[tr], sel.row.values[va], sel.iloc[test], rand_deep, rand_cls, keep=False)
    log(f'All training finished in {(time.time() - t_start) / 60:.1f} min')

    # ---------------- tables
    fm = pd.DataFrame(fold_rows)
    fm.to_csv(out / 'dl_fold_metrics.csv', index=False, encoding='utf-8-sig')
    mcols = ['accuracy', 'macro_f1', 'qwk', 'mae', 'recall_low', 'recall_medium', 'recall_high', 'ece', 'train_seconds', 'best_epoch']
    g = fm.groupby(['protocol', 'level', 'model'])[mcols]
    summary = g.mean().add_suffix('_mean').join(g.std().add_suffix('_std')).join(g.size().rename('folds')).reset_index()
    for c in ['accuracy', 'macro_f1', 'qwk']:
        summary[c + '_ci95'] = stats.t.ppf(.975, np.maximum(summary.folds - 1, 1)) * summary[c + '_std'] / np.sqrt(summary.folds)
    summary['label'] = summary.model.map(LABELS)
    summary.to_csv(out / 'dl_summary.csv', index=False, encoding='utf-8-sig')
    tests = []
    gr = fm[fm.protocol == 'grouped']
    if 'stringnet' in deep:
        for lvl in ['frame', 'run']:
            base = gr[(gr.level == lvl) & (gr.model == 'stringnet')].set_index(['repeat', 'fold'])
            for m in sorted(set(gr.model) - {'stringnet'}):
                other = gr[(gr.level == lvl) & (gr.model == m)].set_index(['repeat', 'fold'])
                j = base.merge(other, left_index=True, right_index=True, suffixes=('_a', '_b'))
                for met in ['macro_f1', 'accuracy', 'qwk']:
                    dlt = j[met + '_a'] - j[met + '_b']
                    p = float(stats.wilcoxon(dlt).pvalue) if (dlt != 0).sum() >= 5 else float('nan')
                    tests.append(dict(level=lvl, metric=met, model=m, label=LABELS[m], stringnet_mean=j[met + '_a'].mean(),
                                      other_mean=j[met + '_b'].mean(), mean_difference=dlt.mean(),
                                      folds_stringnet_better=int((dlt > 0).sum()), folds_tied=int((dlt == 0).sum()),
                                      folds=len(dlt), wilcoxon_p=p))
    tests = pd.DataFrame(tests)
    tests.to_csv(out / 'dl_stats_tests.csv', index=False, encoding='utf-8-sig')
    oof = pd.concat(oof, ignore_index=True)
    oof.to_csv(out / 'oof_frame_predictions.csv', index=False, encoding='utf-8-sig')
    oof_runs = oof.groupby(['model', 'run_id']).agg(recipe=('recipe', 'first'), y=('y', 'first'), p_low=('p_low', 'mean'),
                                                    p_medium=('p_medium', 'mean'), p_high=('p_high', 'mean')).reset_index()
    oof_runs['pred'] = oof_runs[PCOLS].to_numpy().argmax(1)
    oof_runs.to_csv(out / 'oof_run_predictions.csv', index=False, encoding='utf-8-sig')
    hist = pd.concat(hists, ignore_index=True)
    hist.to_csv(out / 'histories.csv', index=False, encoding='utf-8-sig')
    runs.assign(test_fold=runs.run_id.map(run_fold), split=runs.run_id.map(split0)).to_csv(out / 'run_split.csv', index=False, encoding='utf-8-sig')
    sel.drop(columns=['source'], errors='ignore').to_csv(out / 'frame_manifest.csv', index=False, encoding='utf-8-sig')
    if (out / 'models' / 'stringnet.pt').exists():
        (out / 'best_model.pt').write_bytes((out / 'models' / 'stringnet.pt').read_bytes())

    # ---------------- analyses + figures
    tl = pd.concat(timeline, ignore_index=True) if timeline else pd.DataFrame()
    extra = {}
    if len(tl):
        tl.to_csv(out / 'all_layer_predictions.csv', index=False, encoding='utf-8-sig')
        ttab = timeline_tables(tl)
        ttab.to_csv(out / 'detection_timeline.csv', index=False, encoding='utf-8-sig')
        fig_timeline(tl, ttab, out)
        extra['early_layer_check'] = {m: dict(frames=int(len(d)), accuracy=float(accuracy_score(d.y, d[PCOLS].to_numpy().argmax(1))),
                                              majority_rate=float(np.bincount(d.y, minlength=3).max() / len(d)))
                                      for m, d in tl[tl.layer <= 3].groupby('model')}
    extra['coverage_r'] = fig_coverage(oof, out)
    fig_comparison(summary, out); fig_confusions(oof, out); fig_learning(hist, out); fig_leakage(summary, out); fig_ablation(summary, out)

    report = dict(
        device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None, torch=torch.__version__,
        repeats=a.repeats, folds=a.folds, frames_per_run=a.frames_per_run, all_frames=len(idx), selected_frames=len(sel),
        runs=int(runs.run_id.nunique()), recipes=int(runs.recipe.nunique()),
        frames_per_class=idx.groupby('stringing_class').size().to_dict(),
        runs_per_class=runs.y.map(dict(enumerate(CLASSES))).value_counts().to_dict(),
        camera_reading_available=int(idx.camera_reading.notna().sum()),
        parameters=params, specs={m: {k: (list(v) if isinstance(v, tuple) else v) for k, v in DEEP[m].items()} for m in deep},
        labels=LABELS, aux_weight=AUX_WEIGHT, total_minutes=(time.time() - t_start) / 60, quick=a.quick, **extra,
        scope='Later-half frames, print-level labels, recipe-grouped repeated CV. Random frame split only as a leakage check.')
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
    show = summary[summary.protocol == 'grouped'].pivot(index='model', columns='level', values=['accuracy_mean', 'macro_f1_mean', 'qwk_mean'])
    log('Summary (grouped CV):\n' + show.round(3).to_string())
    if len(tests):
        log('StringNet vs others (Wilcoxon, run-level macro F1):\n' +
            tests[(tests.level == 'run') & (tests.metric == 'macro_f1')][['label', 'stringnet_mean', 'other_mean', 'wilcoxon_p']].round(4).to_string())


if __name__ == '__main__':
    main()
