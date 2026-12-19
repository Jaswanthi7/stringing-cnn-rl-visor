# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 6_make_report.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Write the detailed technical report, the one-page summary and the stringing explainer from the result files.
# Inputs  : 03_Results/ (all summary.json and CSV files, figures)
# Outputs : 04_Report/ (HTML and PDF)
# Usage   : python 6_make_report.py
# ==================================================================================================
"""Build the written deliverables from the results. Every result number is read from 03_Results (or counted from the
dataset in 01_Data); the one quoted literature value (the random-split accuracy of [1]) is read from the code that draws
it in cnn/fig_leakage.png. Nothing is trained and the GPU is never used.

  04_Report/Stringing_Project_Report.(html|pdf)   full report, paper structure, all methods + maths + graphs
  04_Report/One_Page_Summary.(html|pdf)           the whole project on exactly one Letter page
  04_Report/What_is_Stringing.(html|pdf)          plain-language explainer with real photos (at most two pages)

Run from 02_Code:  python 6_make_report.py
A value that fails to load prints as '—' and is listed in a warning at the end of the run.
"""
import base64
import io
import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import common as K
import report_tools as T

R = K.RESULTS
OUT = K.PROJECT / '04_Report'
N = T.Numbered(R)
FR, TR = N.ref_fig, N.ref_tab
MISSING = []                                    # where a value failed to load (reported at the end)
METHODS4 = ['cnn', 'dqn', 'qlearning', 'novel']
SHORT = {'cnn': 'Method 1', 'dqn': 'Method 2', 'qlearning': 'Method 3', 'novel': 'VISOR'}

# extra styles shared by the three documents (the base stylesheet lives in report_tools.py)
EXTRA_CSS = """
.frames{display:flex;gap:10px;justify-content:center;margin:.5em 0 .3em}
.frames>div{text-align:center}
.frames img{border-radius:6px;display:block}
.frames .lab{font-family:'Segoe UI',Arial,sans-serif;font-weight:600;margin-top:2px}
figure.photos{break-inside:avoid}
figure{margin:.7em 0 .9em}
.kw{font-family:'Segoe UI',Arial,sans-serif;font-size:8.8pt;color:var(--ink2);margin:-.2em 0 1em}
table.tight{font-size:7.9pt}
table.tight th,table.tight td{padding:3px 4px}
th.n{white-space:normal}
td.nw,th.nw{white-space:nowrap}
td.muted{color:var(--ink2);font-style:italic}
table.steps td{font-size:7.9pt;line-height:1.3}
table.steps td:first-child{font-weight:600;white-space:nowrap}
.box li{margin-bottom:.35em}
"""


# ------------------------------------------------------------------ loading and formatting
def jload(rel):
    p = R / rel
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


# Read a result CSV, or return an empty table if it is missing.
def csv(rel):
    p = R / rel
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# Read a nested value by a dotted path ('a.b.c'), with a default when any key is missing.
def get(d, path, default=None):
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# Return the mean of a {'mean', 'sd'} record, or the value itself.
def mean_of(x):
    return x.get('mean', np.nan) if isinstance(x, dict) else x


# True when the value is a finite number.
def isnum(v):
    try:
        return v is not None and not isinstance(v, (str, bool)) and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


# Convert a value (or the mean of a record) to float, NaN when not numeric.
def num(v):
    v = mean_of(v)
    return float(v) if isnum(v) else np.nan


def f(v, kind='f2', na=None):
    """Format a result value. A missing value prints '—' and is reported at the end of the run;
    na= is the text for a cell that is legitimately empty (e.g. not applicable)."""
    v = mean_of(v)
    if not isnum(v):
        if na is not None:
            return na
        MISSING.append(f'line {sys._getframe(1).f_lineno}')
        return '—'
    v = float(v)
    return {'pct': f'{100 * v:.0f}%', 'pct1': f'{100 * v:.1f}%', 'f1': f'{v:.1f}', 'f2': f'{v:.2f}', 'f3': f'{v:.3f}',
            'int': f'{int(round(v)):,}', 'g': f'{v:g}', 'pts': f'{100 * v:.1f}'}[kind]


def mm(v):
    """Nozzle size in mm as printed in the text (0.6, 1.0)."""
    return f'{float(v):.1f}'


def join_and(items):
    """['a', 'b', 'c'] -> 'a, b and c'."""
    items = [str(i) for i in items]
    if len(items) < 2:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def nice_text(s):
    """Typography for free text stored in the results (x -> ×, 3000 -> 3,000)."""
    s = ' '.join(str(s).split()).replace(' x ', ' × ')
    return re.sub(r'\b(\d{4,})\b', lambda m: f'{int(m.group()):,}', s)


def paper_accuracy():
    """Random-split accuracy reported by [1], a quoted literature value (not a result of this project). It is read from the
    default of cnn_core.fig_leakage, which draws it as the dotted line of cnn/fig_leakage.png, so text and figure agree."""
    try:
        src = Path(__file__).with_name('cnn_core.py').read_text(encoding='utf-8')
    except OSError:
        return np.nan
    m = re.search(r'def fig_leakage\([^)]*paper_acc\s*=\s*([0-9.]+)', src)
    return float(m.group(1)) if m else np.nan


# ------------------------------------------------------------------ figures and tables
def fig(rel, caption, w=None):
    """Numbered figure from 03_Results; w = printed width in inches (the page is 7.3 in wide)."""
    if not (R / rel).exists():
        MISSING.append(f'figure {rel}')
    return N.fig(rel, caption, width_in=w)


# Text reference to a figure, numbered in order of first mention.
def fref(rel):
    return 'Fig.&nbsp;' + FR(rel)


# Text reference to a table, numbered in order of first mention.
def tref(key):
    return 'Table&nbsp;' + TR(key)


# Render a captioned HTML table with optional column widths.
def table_html(head, rows, caption, key, cls='', widths=None):
    cg = ('<colgroup>' + ''.join(f'<col style="width:{w}">' for w in widths) + '</colgroup>') if widths else ''
    return (f'<table id="t-{key}" class="{cls}"><caption><b>Table @@TAB:{key}@@.</b> {caption}</caption>{cg}'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def table(df, caption, key, num_cols=(), hl=None, cls='', widths=None, nowrap=()):
    """Numbered table (same placeholders as report_tools.Numbered) with column-width and no-wrap control."""
    # CSS classes of a column: numeric alignment and no wrapping.
    def k(c):
        return ' '.join(x for x, on in (('n', c in num_cols), ('nw', c in nowrap)) if on)
    head = ''.join(f'<th class="{k(c)}">{T.esc(c)}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        attr = ' class="hl"' if hl is not None and hl(r) else ''
        rows.append(f'<tr{attr}>' + ''.join(f'<td class="{k(c)}">{T.esc(r[c])}</td>' for c in df.columns) + '</tr>')
    return table_html(head, rows, caption, key, cls, widths)


def window_cells(r):
    """Settings window of one nozzle (suggested_windows.csv row): a single value when the window is one recipe."""
    # Format a range 'lo to hi', or a single value when both ends print the same.
    def rng(a, b, fmt):
        lo, hi = format(a, fmt), format(b, fmt)
        return lo if lo == hi else f'{lo}–{hi}'
    return (rng(r.speed_min, r.speed_max, '.0f'), rng(r.distance_min, r.distance_max, '.1f'),
            rng(r.temperature_min, r.temperature_max, '.0f'))


def frames_html(D, width=2.1, label_pt=9):
    """One real layer photo per class (late in the print, typical camera reading for the class)."""
    idx = D.frames
    idx = idx[idx.upper_half & idx.camera_reading.notna() & idx.progress.between(.8, .95)]
    cells = []
    for c in K.CLASSES:
        d = idx[idx.stringing_class == c]
        target = {'low': 0.0, 'medium': d.camera_reading.median(), 'high': d.camera_reading.quantile(.75)}[c]
        row = d.iloc[(d.camera_reading - target).abs().argsort().iloc[0]]
        cells.append(f'<div><img src="{T.data_uri(K.DATA / "02_Images" / row.file)}" style="width:{width}in" alt="{c} stringing">'
                     f'<div class="lab" style="font-size:{label_pt}pt">{c}</div></div>')
    return '<div class="frames">' + ''.join(cells) + '</div>'


# All result files of the project, loaded once, with helpers that read single numbers from them.
class Data:
    # Load every summary JSON and result CSV that the report quotes.
    def __init__(self):
        self.cnn, self.dqn, self.q, self.nov, self.cmp = (jload('cnn/summary.json'), jload('dqn/summary.json'), jload('qlearning/summary.json'),
                                                          jload('novel/summary.json'), jload('comparison/summary.json'))
        self.cv, self.sm, self.tl = csv('cnn/cv_summary.csv'), csv('cnn/settings_models.csv'), csv('cnn/detection_timeline.csv')
        self.sug, self.win = csv('cnn/suggestions_per_nozzle.csv'), csv('cnn/suggested_windows.csv')
        self.methods = {m['key']: m for m in self.cmp.get('methods', [])}
        self.base = self.cmp.get('baselines', {})
        # the dataset itself (counts only; measured labels are used for scoring, never by a method)
        self.runs = K.load_runs()
        self.rec = K.load_recipes(self.runs)
        self.frames = K.load_frames(self.runs)
        rec = self.rec
        self.start_succ = num(get(self.base, 'No tuning (start recipe).success', float((rec.measured_class == 0).mean())))
        has_low = rec.groupby(K.NOZZLE).measured_class.apply(lambda s: bool((s == 0).any()))
        self.no_low_nozzles = [float(n) for n, ok in has_low.items() if not ok]
        self.reach = rec[K.NOZZLE].map(has_low).to_numpy(bool)       # start recipe has a measured-low recipe on its nozzle
        self.ceiling = float(self.reach.mean())
        self.nozzles = sorted(float(n) for n in rec[K.NOZZLE].unique())
        self.cond_per_nozzle = sorted(int(c) for c in rec.groupby(K.NOZZLE).condition.nunique().unique())
        self.repeat_recipes, self.max_prints = int((rec.prints > 1).sum()), int(rec.prints.max())
        from PIL import Image
        with Image.open(K.DATA / '02_Images' / self.frames.file.iloc[0]) as im:
            self.img_w, self.img_h = im.size
        self.runs_per_class = self.runs['Stringing class'].value_counts()
        g = self.cv[(self.cv.protocol == 'grouped') & (self.cv.model == K.PRIMARY_CNN) & (self.cv.level == 'run')] if len(self.cv) else self.cv
        self.folds_total = int(g.folds.iloc[0]) if len(g) else np.nan
        self.repeats = int(self.folds_total // K.N_FOLDS) if isnum(self.folds_total) else np.nan
        self.ncamp = int(num(get(self.methods, 'novel.campaign_campaigns', len(rec))))
        self.camp = self._campaign_breakdown()
        # per nozzle: printed recipes and the share measured low (the nozzle effect is not monotone, and each nozzle has its own recipes)
        self.recipes_per_nozzle = rec.groupby(K.NOZZLE).size()
        self.low_share_per_nozzle = rec.groupby(K.NOZZLE).measured_class.apply(lambda s: float((s == 0).mean()))
        # what the frame-level metrics are computed on, and the same CNN scored on every photo
        self.fm = csv('cnn/cv_fold_metrics.csv')
        self.eval_frames, self.eval_per_print_max, self.eval_per_print_min = self._evaluated_frames()
        self.all_photo_acc, self.all_photo_n = self._all_photo_accuracy(K.PRIMARY_CNN)
        self.paper_acc = paper_accuracy()

    def _evaluated_frames(self):
        """Frames the frame-level metrics are computed on (oof_frame_predictions.csv, primary CNN, first repeat):
        evenly spaced later-half layer photos of each print (cnn_core.select_frames)."""
        p = R / 'cnn/oof_frame_predictions.csv'
        if not p.exists():
            return np.nan, np.nan, np.nan
        d = pd.read_csv(p, usecols=['run_id', 'model', 'repeat'])
        d = d[(d.model == K.PRIMARY_CNN) & (d['repeat'] == d['repeat'].min())]
        per = d.groupby('run_id').size()
        return (len(d), int(per.max()), int(per.min())) if len(d) else (np.nan, np.nan, np.nan)

    def _all_photo_accuracy(self, model):
        """Out-of-fold accuracy on EVERY layer photo, early layers included (all_layer_predictions.csv, first repeat);
        each photo carries its print's label, so early layers (before strings form) are hard by construction."""
        p = R / 'cnn/all_layer_predictions.csv'
        if not p.exists():
            return np.nan, 0
        d = pd.read_csv(p, usecols=['model', 'y', 'p_low', 'p_medium', 'p_high', 'repeat'])
        d = d[(d.model == model) & (d['repeat'] == d['repeat'].min())]
        if not len(d):
            return np.nan, 0
        return float((d[['p_low', 'p_medium', 'p_high']].to_numpy().argmax(1) == d.y.to_numpy()).mean()), len(d)

    def paired(self, a, b, level, col):
        """Paired difference a − b over the recipe-held-out test folds (cv_fold_metrics.csv): mean, SD, folds where a is higher."""
        s = self.fm[(self.fm.protocol == 'grouped') & (self.fm.level == level)] if len(self.fm) else self.fm
        t = s.pivot_table(index=['repeat', 'fold'], columns='model', values=col) if len(s) else s
        if not len(t) or a not in t or b not in t:
            return dict(mean=np.nan, sd=np.nan, higher=0, n=0)
        d = (t[a] - t[b]).dropna()
        return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), higher=int((d > 1e-9).sum()), n=len(d))

    def crossover(self, a, b):
        """Earliest print progress from which model a calls the final severity correctly more often than model b at every
        later progress (detection_timeline.csv), and the progress just before it (where b is not behind)."""
        t = self.tl.pivot_table(index='progress', columns='model', values='run_accuracy_causal') if len(self.tl) else self.tl
        if not len(t) or a not in t or b not in t:
            return np.nan, np.nan
        ok = (t[a] > t[b]).to_numpy()
        prog = list(t.index)
        for i in range(len(prog)):
            if ok[i:].all():
                return prog[i], (prog[i - 1] if i else np.nan)
        return np.nan, np.nan

    def _campaign_breakdown(self):
        """Why campaigns fail (campaign CSVs in 03_Results): the start nozzle has no measured-low recipe at all,
        or the campaign ended on a false accept (CNN graded the print low, measured not low), or something else."""
        files = {'cnn': 'cnn/campaigns_method1.csv', 'dqn': 'dqn/campaigns.csv', 'qlearning': 'qlearning/campaigns.csv', 'novel': 'novel/campaigns.csv'}
        cls = self.rec.measured_class.to_numpy()
        out = {}
        for k, rel in files.items():
            d = csv(rel)
            if not len(d):
                continue
            seeds = d.seed.nunique() if 'seed' in d else 1
            ok, fa = d.success.astype(bool).to_numpy(), d.false_accept.astype(bool).to_numpy()
            reach = self.reach[d.start.to_numpy(int)]
            last = np.array([int(str(p).split(';')[-1]) for p in d.path])
            out[k] = dict(unreachable=float((~ok & ~reach).sum() / seeds), false_accept=float((~ok & reach & fa).sum() / seeds),
                          other=float((~ok & reach & ~fa).sum() / seeds), fa_medium=float((cls[last[fa]] == 1).mean()) if fa.any() else np.nan,
                          rubric0=float((d.measured_final == 0).mean()))      # share of campaigns ending on a recipe measured string-free
        return out

    # One cross-validation metric of a model at frame or print level.
    def cvv(self, model, level, col, prot='grouped'):
        s = self.cv[(self.cv.protocol == prot) & (self.cv.level == level) & (self.cv.model == model)] if len(self.cv) else self.cv
        return float(s[col].iloc[0]) if len(s) else np.nan

    # Print-level accuracy of a model from the layers printed so far, at a given print progress.
    def tlv(self, model, prog):
        s = self.tl[(self.tl.model == model) & (np.isclose(self.tl.progress, prog))] if len(self.tl) else self.tl
        return float(s.run_accuracy_causal.iloc[0]) if len(s) else np.nan

    # One number of a method from the comparison summary.
    def m(self, key, col):
        return num(self.methods.get(key, {}).get(col, np.nan))

    # One metric of a settings model.
    def smv(self, model, col):
        s = self.sm[self.sm.model == model] if len(self.sm) else self.sm
        return float(s[col].iloc[0]) if len(s) else np.nan

    # The suggested settings window of a nozzle diameter.
    def window(self, nozzle):
        w = self.win[np.isclose(self.win.nozzle_mm, nozzle)] if len(self.win) else self.win
        return w.iloc[0] if len(w) else None

    def pred_sets(self):
        """The two evaluation sets behind the prediction MAEs, which are therefore not directly comparable:
        the recipes (Method 1's settings model, VISOR's prior) and (recipe, move) pairs (DQN and Q-learning forecasts)."""
        # Distinct integer counts joined by '/', for captions.
        def counts(vals):
            vals = sorted({int(v) for v in vals if isnum(v)})
            return '/'.join(f'{v:,}' for v in vals) if vals else f(None)
        return dict(n_rec=counts([get(self.nov, 'prediction.n_pairs'), len(self.rec)]),
                    n_pairs=counts([get(self.dqn, 'prediction.n_pairs'), get(self.q, 'prediction.n_pairs')]),
                    world_pairs=num(get(self.dqn, 'prediction.world_severity_vs_measured_mae',
                                        get(self.q, 'prediction.simulator_itself.mae_vs_measured'))))

    # ---- numbers used by several documents
    def headline(self):
        h = {}
        succ = {k: self.m(k, 'campaign_success') for k in METHODS4}
        succ = {k: v for k, v in succ.items() if isnum(v)}
        h['succ_lo'], h['succ_hi'] = (min(succ.values()), max(succ.values())) if succ else (np.nan, np.nan)
        mat = {k: self.m(k, 'campaign_material') for k in METHODS4 if k != 'novel'}
        mat = [v for v in mat.values() if isnum(v)]
        h['mat_lo'], h['mat_hi'] = (min(mat), max(mat)) if mat else (np.nan, np.nan)
        h['mat_mean'] = float(np.mean(mat)) if mat else np.nan
        h['visor_mat'] = self.m('novel', 'campaign_material')
        h['visor_share'] = h['visor_mat'] / h['mat_mean'] if isnum(h['mat_mean']) else np.nan
        h['oracle'] = num(get(self.base, 'Oracle optimum (measured labels).success'))
        h['random'] = num(get(self.base, 'Random tuning moves.success'))
        h['sprt_frac'] = num(get(self.nov, 'sprt.mean_fraction_printed'))
        h['sprt_agree'] = num(get(self.nov, 'sprt.agreement_with_full', get(self.nov, 'sprt.agreement_with_full_print')))
        h['tl50'] = self.tlv(K.PRIMARY_CNN, .5)
        h['sn_acc'] = self.cvv('stringnet', 'frame', 'accuracy_mean')
        h['sn_f1'] = self.cvv('stringnet', 'run', 'macro_f1_mean')
        h['no_low'] = join_and(mm(n) for n in self.no_low_nozzles)
        return h


# ------------------------------------------------------------------ full report
def full_report(D):
    cnn, q, nov, dqn = D.cnn, D.q, D.nov, D.dqn
    H = D.headline()
    cv = D.cvv
    sn_f1, snc_f1, ens_f1 = cv('stringnet', 'run', 'macro_f1_mean'), cv('stringnet_compact', 'run', 'macro_f1_mean'), cv('stringnet_ensemble', 'run', 'macro_f1_mean')
    sn_acc, sn_rand = cv('stringnet', 'frame', 'accuracy_mean'), cv('stringnet', 'frame', 'accuracy_mean', 'random')
    tiny_acc, ens_acc, r18_acc = cv('tinycnn', 'frame', 'accuracy_mean'), cv('stringnet_ensemble', 'frame', 'accuracy_mean'), cv('resnet18_imagenet', 'frame', 'accuracy_mean')
    tl50, tl50_c, tl50_t = D.tlv('stringnet', .5), D.tlv('stringnet_compact', .5), D.tlv('tinycnn', .5)
    reps, folds_total, nf = D.repeats, D.folds_total, K.N_FOLDS
    ncamp = D.ncamp

    # ---- Table: recognition models
    order = ['logreg', 'tinycnn', 'resnet18_imagenet', 'stringnet_compact', 'stringnet', 'stringnet_ensemble']
    labels = {'logreg': 'Logistic regression (16×12 px)', 'tinycnn': 'TinyCNN (v1)', 'resnet18_imagenet': 'ResNet-18 (ImageNet, softmax)',
              'stringnet_compact': 'StringNet-Compact (scratch)', 'stringnet': 'StringNet (ResNet-18, proposed)',
              'stringnet_ensemble': 'StringNet ensemble (both)'}
    params = dict(cnn.get('parameters', {}))
    if 'stringnet' in params and 'stringnet_compact' in params:
        params.setdefault('stringnet_ensemble', params['stringnet'] + params['stringnet_compact'])     # both members
    params.setdefault('logreg', len(K.CLASSES) * (16 * 12 + 1))                                       # one weight per pixel and class + bias
    rows = []
    for k in order:
        if np.isnan(cv(k, 'run', 'macro_f1_mean')):
            continue
        rows.append({'Model': labels[k], 'Parameters': f(params.get(k), 'int'),
                     'Frame acc.': f"{f(cv(k, 'frame', 'accuracy_mean'), 'f3')} ± {f(cv(k, 'frame', 'accuracy_std'), 'f3')}",
                     'Frame macro F1': f(cv(k, 'frame', 'macro_f1_mean'), 'f3'),
                     'Print acc.': f(cv(k, 'run', 'accuracy_mean'), 'f3'),
                     'Print macro F1': f"{f(cv(k, 'run', 'macro_f1_mean'), 'f3')} ± {f(cv(k, 'run', 'macro_f1_std'), 'f3')}",
                     'Print QWK': f(cv(k, 'run', 'qwk_mean'), 'f3'), 'Medium recall': f(cv(k, 'frame', 'recall_medium_mean'), 'f2')})
    ncols = ['Parameters', 'Frame acc.', 'Frame macro F1', 'Print acc.', 'Print macro F1', 'Print QWK', 'Medium recall']
    per_print = (f'{f(D.eval_per_print_max, "int")}' if D.eval_per_print_min == D.eval_per_print_max else f'up to {f(D.eval_per_print_max, "int")}')
    t_cnn = table(pd.DataFrame(rows), f'Method 1, step 1: recognising stringing on recipes the model never saw ({reps} repeats of {nf}-fold recipe-held-out '
                  f'cross-validation = {folds_total} test folds; mean ± SD over folds). Frame = one of the {per_print} evenly spaced <b>later-half</b> layer photos '
                  f'scored per print ({f(D.eval_frames, "int")} of the {len(D.frames):,} photos); the print level averages their class probabilities; medium recall at '
                  f'frame level. The parameter counts of the logistic regression (3 classes × (16·12 pixels + bias)) and of '
                  f'the ensemble (sum of both StringNets) are derived, not stored.', 'cnn', num_cols=ncols, nowrap=['Model'], cls='tight',
                  hl=lambda r: r['Model'].startswith('StringNet (ResNet'))
    # ---- Table: leakage
    leak, infl = [], []
    for k in ['logreg', 'tinycnn', 'stringnet']:
        a, b = cv(k, 'frame', 'accuracy_mean', 'random'), cv(k, 'frame', 'accuracy_mean')
        if not np.isnan(a):
            infl.append(a - b)
            leak.append({'Model': labels[k], 'Random photo split (protocol of [1])': f(a, 'pct1'), 'Recipe-held-out (this work)': f(b, 'pct1'),
                         'Inflation': f'+{f(a - b, "pts")} pts' if a >= b else f'{f(a - b, "pts")} pts'})
    t_leak = table(pd.DataFrame(leak), 'Same later-half frames, two ways to split them (frame accuracy). Neighbouring layers of one print are near-duplicates, so a random '
                   'split puts near-copies of the test photos into training.', 'leak',
                   num_cols=['Random photo split (protocol of [1])', 'Recipe-held-out (this work)', 'Inflation'], nowrap=['Model'])
    # ---- Table: settings models
    sm = D.sm.copy()
    if len(sm):
        sm = pd.DataFrame({'Settings model': sm.label, 'MAE vs CNN verdict': sm.mae_vs_cnn.map(lambda v: f(v, 'f3')),
                           'MAE vs measured': sm.mae_vs_measured.map(lambda v: f(v, 'f3')), 'Spearman vs measured': sm.spearman_vs_measured.map(lambda v: f(v, 'f3')),
                           'Class acc. vs measured': sm.class_acc_vs_measured.map(lambda v: f(v, 'pct1')),
                           'MAE, unseen slicer conditions': sm.mae_condition_out_vs_measured.map(lambda v: f(v, 'f3'))})
    t_sm = table(sm, 'Method 1, step 3: settings models trained ONLY on CNN verdicts (no human labels), out of fold. The model with the lowest error '
                 'against the CNN verdict is selected (no labels used for the choice); the measured columns show how well each predicts reality. '
                 'Unseen slicer conditions: each slicer condition held out in turn.', 'sm',
                 num_cols=['MAE vs CNN verdict', 'MAE vs measured', 'Spearman vs measured', 'Class acc. vs measured', 'MAE, unseen slicer conditions'],
                 nowrap=['Settings model'], hl=lambda r: r['Settings model'] == cnn.get('world_model_label'))
    wm = cnn.get('world_model', 'gp')
    models = [m for m in D.sm.model if m != 'constant'] if len(D.sm) else []
    best_cond = min(models, key=lambda m: D.smv(m, 'mae_condition_out_vs_measured')) if models else ''
    best_cond_label = D.sm.set_index('model').label.get(best_cond, best_cond) if len(D.sm) else ''
    best_cond_label = best_cond_label.replace(' (novel)', '')
    best_cond_label = best_cond_label[:1].lower() + best_cond_label[1:]
    all_worse = len(D.sm) and bool((D.sm.mae_condition_out_vs_measured > D.sm.mae_vs_measured).all())
    # ---- Table: suggestions per nozzle
    sug = D.sug.copy()
    if len(sug):
        sug = pd.DataFrame({'Nozzle (mm)': sug.nozzle_mm.map(mm), 'Recipe': sug.recipe, 'Speed (mm/s)': sug.speed.map('{:.1f}'.format),
                            'Distance (mm)': sug.distance.map('{:.2f}'.format), 'Temperature (°C)': sug.temperature.map('{:.1f}'.format),
                            'Predicted (0–3)': sug.predicted_stringing_0to3.map('{:.2f}'.format), 'Measured label': sug.measured_label.map('{:.0f}'.format)})
    no_low = H['no_low']
    t_sug = table(sug, 'Suggested settings: the printed recipes with the lowest stringing predicted by the CNN-trained settings model, per nozzle (three each). '
                  f'Measured label = the rubric score those prints actually received (scoring only). For the {no_low} mm nozzles no printed recipe was '
                  'measured low, so their rows are only the least-bad explored settings.', 'sug',
                  num_cols=['Speed (mm/s)', 'Distance (mm)', 'Temperature (°C)', 'Predicted (0–3)', 'Measured label'], nowrap=['Recipe'])
    # ---- Table: settings windows
    wrows, singles, missed = [], [], []
    for _, r in D.win.iterrows():
        lead = f'<td class="n">{mm(r.nozzle_mm)}</td><td class="n">{int(r.recipes)}</td><td class="n">{int(r.cnn_low_recipes)}</td>'
        if pd.isna(r.speed_min):
            wrows.append(f'<tr>{lead}<td colspan="4" class="muted">no recipe graded low by the CNN</td></tr>')
            continue
        s, d_, t = window_cells(r)
        wrows.append(f'<tr>{lead}<td class="n">{s}</td><td class="n">{d_}</td><td class="n">{t}</td><td class="n">{f(r.measured_low_share_inside, "pct")}</td></tr>')
        if int(r.cnn_low_recipes) == 1:
            singles.append(mm(r.nozzle_mm))
        if num(r.measured_low_share_inside) < 1:
            missed.append(mm(r.nozzle_mm))
    whead = ''.join(f'<th class="n">{h}</th>' for h in ['Nozzle (mm)', 'Recipes', 'CNN says low', 'Retraction speed (mm/s)',
                                                       'Retraction distance (mm)', 'Temperature (°C)', 'Really measured low'])
    t_win = table_html(whead, wrows, 'Recommended settings window per nozzle: the range of each setting over the recipes whose CNN verdict is ≤ 1 '
                       '(graded low); a single value when only one recipe qualifies. The last column checks the window against the measured labels (scoring only).', 'win')
    w4 = D.window(.4)
    win_txt = ''
    if w4 is not None and not pd.isna(w4.speed_min):
        win_txt = (f'For the 0.4 mm nozzle the window holds {int(w4.cnn_low_recipes)} of {int(w4.recipes)} recipes and '
                   f'{"all of them were" if num(w4.measured_low_share_inside) == 1 else f(w4.measured_low_share_inside, "pct") + " of them were"} measured low. ')
    if singles:
        win_txt += (f'For the {join_and(singles)} mm nozzle{"s" if len(singles) > 1 else ""} the window is a single recipe'
                    + (f', and for {join_and(missed)} mm that recipe was not measured low' if missed else '') + ': one recipe is weak evidence. ')

    # ---- Table: Q-learning configurations
    qrows = []
    for key, name in [('v1', 'v1 schedule (re-run here)'), ('corrected', 'Corrected'), ('double', 'Double Q-learning')]:
        c = get(q, f'configs.{key}', {})
        if c:
            qrows.append({'Configuration': name, 'Episodes': f(c.get('episodes'), 'int'), 'α': f(c.get('alpha'), 'f2'),
                          'Never-updated entries': f(get(c, 'coverage.never_updated'), 'pct1'), 'Median updates per entry': f(get(c, 'coverage.median_updates'), 'int'),
                          'Plan: return gap': f(get(c, 'plan.return_gap'), 'f3'), 'Plan: success': f(get(c, 'plan.success'), 'pct'),
                          'Next-print MAE': f(get(c, 'prediction.mae_vs_measured'), 'f3'), 'Campaign success': f(get(c, 'campaign.success'), 'pct'),
                          'Campaign measured label': f(get(c, 'campaign.measured_final')), 'Prints': f(get(c, 'campaign.prints'))})
    qcols = ['Episodes', 'α', 'Never-updated entries', 'Median updates per entry', 'Plan: return gap', 'Plan: success', 'Next-print MAE',
             'Campaign success', 'Campaign measured label', 'Prints']
    q_seeds, q_entries = get(q, 'configs.corrected.seeds', get(q, 'training.seeds')), get(q, 'configs.corrected.coverage.entries', get(q, 'training.parameters'))
    t_q = table(pd.DataFrame(qrows), f'Method 3: tabular Q-learning configurations (mean over {f(q_seeds, "int")} seeds). v1 schedule: the training schedule of the '
                f'v1 class version, re-run here on this project’s tuning task and campaigns. Never-updated entries: share of the '
                f'{f(q_entries, "int")} Q-table entries that training never changed. Return gap: shortfall of the plan’s simulated return from the '
                f'dynamic-programming optimum. Plan success: share of the open-loop {K.H}-move plans that end on a measured-low recipe. Next-print MAE: '
                '−3·Q with one move left against the measured label.', 'q', num_cols=qcols, nowrap=['Configuration'], cls='tight',
                hl=lambda r: r['Configuration'] == 'Corrected')
    # ---- Table: VISOR ablations
    arows = [{'Variant': 'VISOR (full)', **{k: f(get(nov, f'campaign.{c}'), kind) for k, c, kind in
                                             [('Success', 'success', 'pct'), ('Measured label', 'measured_final', 'f2'), ('Prints', 'prints', 'f2'),
                                              ('Filament', 'material', 'f2'), ('False accepts', 'false_accept', 'pct')]}}]
    for name, a in nov.get('ablations', {}).items():
        if isinstance(a, dict) and name != 'visor':
            arows.append({'Variant': a.get('label', name.replace('_', ' ')), 'Success': f(a.get('success'), 'pct'), 'Measured label': f(a.get('measured_final')),
                          'Prints': f(a.get('prints')), 'Filament': f(a.get('material')), 'False accepts': f(a.get('false_accept'), 'pct')})
    abl_lab = {k: T.esc(get(nov, f'ablations.{k}.label', k)) for k in ['no_abort', 'sprt_greedy']}
    t_abl = table(pd.DataFrame(arows), f'Novel method: VISOR and its ablations (all {ncamp} start recipes; filament in full-print equivalents). '
                  f'“{abl_lab["no_abort"]}”: every test print runs to the end (no early aborts or accepts). “{abl_lab["sprt_greedy"]}”: early stopping kept, '
                  f'but moves chosen by Method 1’s greedy one-step rule on the CNN world (no physics prior, Bayesian update or re-planning).', 'abl',
                  num_cols=['Success', 'Measured label', 'Prints', 'Filament', 'False accepts'], hl=lambda r: r['Variant'] == 'VISOR (full)')
    # ---- Tables: step-by-step comparison
    present = [k for k in METHODS4 if k in D.methods]
    shead = '<th>Step</th>' + ''.join(f'<th>{T.esc(nice_text(D.methods[k].get("method", k)))}</th>' for k in present)
    srows = []
    for step, col in [('Input', 'input'), ('Predicts', 'predicts'), ('Suggests', 'suggests'), ('Training', 'training')]:
        srows.append(f'<tr><td>{step}</td>' + ''.join(f'<td>{T.esc(nice_text(D.methods[k].get(col, "")))}</td>' for k in present) + '</tr>')
    t_steps = table_html(shead, srows, 'Step-by-step comparison, part 1: what each method takes in, predicts and suggests, and how it is trained.', 'steps',
                         cls='steps', widths=['9%'] + [f'{91 / max(len(present), 1):.1f}%'] * len(present))
    crow = []
    for k in ['cnn', 'dqn', 'qlearning', 'qlearning_v1', 'novel']:
        if k in D.methods:
            m_ = D.methods[k]
            crow.append({'key': k, 'Method': nice_text(m_.get('method', k)), 'Prediction MAE': f(m_.get('prediction_mae'), 'f3'),
                         'Success': f(m_.get('campaign_success'), 'pct'), 'Measured label': f(m_.get('campaign_measured_final')),
                         'Prints': f(m_.get('campaign_prints')), 'Filament': f(m_.get('campaign_material')), 'False accepts': f(m_.get('campaign_false_accept'), 'pct')})
    for k, b in D.base.items():
        crow.append({'key': 'ref', 'Method': k, 'Prediction MAE': 'n/a', 'Success': f(b.get('success'), 'pct'), 'Measured label': f(b.get('measured_final')),
                     'Prints': f(b.get('prints')), 'Filament': f(b.get('material')), 'False accepts': f(b.get('false_accept'), 'pct', na='n/a')})
    cdf = pd.DataFrame(crow)
    PS = D.pred_sets()
    t_cmp = table(cdf.drop(columns='key'), f'Step-by-step comparison, part 2: outcomes per campaign from the same {ncamp} start recipes, CNN and real prints. '
                  'Success: ends on a measured-low recipe (rubric 0–1). Measured label: of the recommended recipe. Filament: full-print equivalents. False accept: '
                  f'graded low by the CNN, measured medium or high. Prediction MAE vs the measured label (0–3): on {PS["n_rec"]} recipes for Method 1 and VISOR but '
                  f'{PS["n_pairs"]} (recipe, move) pairs for the RL methods, so not comparable across the two groups; n/a = not applicable.',
                  'cmp', cls='tight',
                  num_cols=['Prediction MAE', 'Success', 'Measured label', 'Prints', 'Filament', 'False accepts'], nowrap=['Method'],
                  hl=lambda r: r['Method'] == nice_text(get(D.methods, 'novel.method', '')))

    # ---- numbers for the text
    dirs = cnn.get('direction_spearman_0p4mm', {})
    dir_txt = ', '.join(f'{k} {v:+.2f}' for k, v in dirs.items())
    falls = [k for k, v in dirs.items() if v < 0]
    rises = [k for k, v in dirs.items() if v > 0]
    med_rec = {k: (cv(k, 'frame', 'recall_low_mean'), cv(k, 'frame', 'recall_medium_mean'), cv(k, 'frame', 'recall_high_mean')) for k in order}
    med_rec = {k: v for k, v in med_rec.items() if not np.isnan(v[1])}
    med_hardest = bool(med_rec) and all(v[1] < min(v[0], v[2]) for v in med_rec.values())
    med_lo, med_hi = (min(v[1] for v in med_rec.values()), max(v[1] for v in med_rec.values())) if med_rec else (np.nan, np.nan)
    n_med = int(D.runs_per_class.get('medium', 0))
    fewest_med = n_med == int(D.runs_per_class.min())
    # recognition: paired per-fold differences, the same uncertainty for StringNet's leads and for its deficits
    snc_acc = cv('stringnet_compact', 'frame', 'accuracy_mean')
    both_higher = bool(min(snc_acc, ens_acc) > sn_acc and min(snc_f1, ens_f1) > sn_f1)
    pf = {k: D.paired('stringnet', k, 'frame', 'accuracy') for k in ['tinycnn', 'resnet18_imagenet', 'stringnet_compact', 'stringnet_ensemble']}
    pr = {k: D.paired('stringnet', k, 'run', 'macro_f1') for k in ['stringnet_compact', 'stringnet_ensemble']}

    # Format a paired difference as mean plus-minus SD, and log it if missing.
    def pm(p):
        if not (isnum(p['mean']) and isnum(p['sd'])):
            MISSING.append(f'line {sys._getframe(1).f_lineno}')
            return '—'
        return f'{p["mean"]:+.3f} ± {p["sd"]:.3f}'.replace('-', '−')
    allp = [p for p in [*pf.values(), *pr.values()] if isnum(p['mean']) and isnum(p['sd'])]
    n_within = sum(abs(p['mean']) <= p['sd'] for p in allp)
    within_txt = (f'every one of these {len(allp)} differences is smaller than its standard deviation over folds' if allp and n_within == len(allp) else
                  f'{n_within} of these {len(allp)} differences are smaller than their standard deviation over folds')
    n_pf = max((p['n'] for p in pf.values()), default=0)
    # timeline: from which print progress StringNet is ahead of the compact model, and the gap just before that
    x_from, x_before = D.crossover('stringnet', 'stringnet_compact')
    tlref = fref('cnn/fig_timeline.png')
    if isnum(x_from):
        tl_txt = (f'From about {f(x_from, "pct")} of the print onward it calls the final severity correctly more often than the compact model '
                  f'({f(tl50, "pct")} vs {f(tl50_c, "pct")} of prints at the half-way layer, {tlref})')
        if isnum(x_before):
            c_b, s_b = D.tlv('stringnet_compact', x_before), D.tlv('stringnet', x_before)
            tl_txt += (f'; earlier the compact model is {"ahead" if c_b > s_b else "level"} ({f(c_b, "pct")} vs {f(s_b, "pct")} at {f(x_before, "pct")} of the '
                       f'print, while VISOR’s SPRT stops after {f(H["sprt_frac"], "pct")} of a print on average)')
        tl_txt += '.'
    else:
        tl_txt = f'It does not call the final severity correctly more often than the compact model throughout the later print ({tlref}).'
    infl_lo, infl_hi = (min(infl), max(infl)) if infl else (np.nan, np.nan)
    tl_best = float(D.tl[D.tl.model == 'stringnet'].run_accuracy_causal.max()) if len(D.tl) else np.nan
    compact_m = params.get('stringnet_compact', np.nan) / 1e6
    # DQN
    d_dev = {'cpu': 'CPU', 'cuda': 'GPU'}.get(str(get(dqn, 'training.device', '')), str(get(dqn, 'training.device', '')))
    d_sec = np.mean(get(dqn, 'training.seconds_per_seed', [np.nan]) or [np.nan])
    d_seed_sd = num(get(dqn, 'campaign_all_seeds.sd.success'))
    d_seed_note = ('; every seed gives the same success' if isnum(d_seed_sd) and d_seed_sd == 0 else
                   f'; {f(get(dqn, "campaign_all_seeds.mean.success"), "pct")} ± {f(d_seed_sd, "pts")} points over seeds' if isnum(d_seed_sd) else '')
    opt_plan = get(dqn, 'reference.optimal_plan', get(q, 'optimal_dp.plan', {}))
    # Q-learning
    qv1, qc, qd = get(q, 'configs.v1', {}), get(q, 'configs.corrected', {}), get(q, 'configs.double', {})
    # near-optimal, not optimal: the larger of the two return gaps as a share of the optimal return
    opt_ret = num(get(dqn, 'reference.optimal_return', get(q, 'reference.optimal_expected_return')))
    gaps = [g for g in (num(get(dqn, 'plan.return_gap')), num(get(qc, 'plan.return_gap'))) if isnum(g)]
    gap_share = max(gaps) / abs(opt_ret) if gaps and isnum(opt_ret) and opt_ret else np.nan
    # VISOR
    sprt = nov.get('sprt', {})
    abl = nov.get('ablations', {})
    ells = [num(v.get('ell')) for v in get(nov, 'gp.physics_prior', {}).values()]
    ell_min = min(get(nov, 'settings.gp_grid.ell', [np.nan]))
    n_short = int(sum(np.isclose(e, ell_min) for e in ells))
    v_succ, v_mat = num(get(nov, 'campaign.success')), num(get(nov, 'campaign.material'))
    nu_succ, na_mat, na_succ = num(get(abl, 'no_update.success')), num(get(abl, 'no_abort.material')), num(get(abl, 'no_abort.success'))
    diff_upd = int(round(abs(v_succ - nu_succ) * ncamp)) if isnum(nu_succ) else 0
    diff_abort = int(round(abs(v_succ - na_succ) * ncamp)) if isnum(na_succ) else 0
    camp_word = lambda n: 'campaign' if n == 1 else 'campaigns'
    early = get(sprt, 'early_severity.aborted', {})
    world_plan = get(opt_plan, 'measured_final')
    # the SPRT stops every print, the good ones too
    sh_ab, sh_acc, sh_end = num(sprt.get('share_aborted')), num(sprt.get('share_accepted_early')), num(sprt.get('share_printed_to_end'))
    stop_txt = ((('No print runs' if sh_end == 0 else f'{f(sh_end, "pct")} of the prints run') + f' to the end: {f(sh_ab, "pct")} are aborted and '
                 f'{f(sh_acc, "pct")} accepted early.') if isnum(sh_end) else '')
    greedy_lab = T.esc(get(abl, 'sprt_greedy.label', 'SPRT + greedy one-step'))
    # recipes of the nozzles where nothing was measured low
    nl_counts = sorted({int(c) for n_, c in D.recipes_per_nozzle.items() if any(np.isclose(float(n_), n) for n in D.no_low_nozzles)})
    nl_txt = (f'none of the {nl_counts[0]} printed recipes of {"each" if len(D.no_low_nozzles) > 1 else "that nozzle"} was measured low'
              if len(nl_counts) == 1 else 'none of the printed recipes was measured low')
    # comparison
    cb = D.camp
    explained = [k for k in ['cnn', 'dqn', 'novel', 'qlearning'] if k in cb and cb[k]['other'] == 0]
    fa_counts = [cb[k]['false_accept'] for k in explained]
    unreach = cb[explained[0]]['unreachable'] if explained else np.nan
    fa_med_all = all(cb[k]['fa_medium'] == 1 for k in cb if isnum(cb[k]['fa_medium']))
    q_other = cb.get('qlearning', {}).get('other', 0)
    r0 = [cb[k]['rubric0'] for k in METHODS4 if k in cb]
    r0_lo, r0_hi = (min(r0), max(r0)) if r0 else (np.nan, np.nan)
    # prediction errors: two evaluation sets (recipes vs (recipe, move) pairs) that are not directly comparable
    nov_mae, cnn_mae = D.m('novel', 'prediction_mae'), D.m('cnn', 'prediction_mae')
    v1_succ, v1_mae = D.m('qlearning_v1', 'campaign_success'), D.m('qlearning_v1', 'prediction_mae')
    pred_txt = (f'Prediction errors in {tref("cmp")} come from two sets that are not directly comparable: Method 1 and VISOR predict the {PS["n_rec"]} recipes '
                + ('(VISOR’s prior slightly better' if nov_mae < cnn_mae else '(VISOR’s prior not better')
                + f', {f(nov_mae, "f3")} vs {f(cnn_mae, "f3")}), the RL methods forecast {PS["n_pairs"]} (recipe, move) pairs, on which the CNN world itself scores '
                f'{f(PS["world_pairs"], "f3")}. The v1 schedule re-run here is '
                + ('the weakest forecaster there' if isnum(v1_mae) and v1_mae > max(D.m('dqn', 'prediction_mae'), D.m('qlearning', 'prediction_mae')) else 'a forecaster there')
                + f' ({f(v1_mae, "f3")}) and '
                + ('the weakest tuner' if isnum(v1_succ) and isnum(H['succ_lo']) and v1_succ < H['succ_lo'] else 'a weaker tuner')
                + f' ({f(v1_succ, "pct")} success'
                + (f', below random moves at {f(H["random"], "pct")}' if isnum(v1_succ) and isnum(H['random']) and v1_succ < H['random'] else '') + ').')
    q_sd = num(get(q, 'campaign_sd.success'))
    spread = int(round((H['succ_hi'] - H['succ_lo']) * ncamp)) if isnum(H['succ_hi']) else 0
    breakdown = ''
    if explained:
        breakdown = (f'Every failed campaign of {join_and(SHORT[k] for k in explained)} either started on one of these nozzles ({f(unreach, "int")} campaigns, '
                     f'nothing low to find) or ended on a false accept ({f(min(fa_counts), "int")}–{f(max(fa_counts), "int")} campaigns): a print the CNN graded low '
                     f'that was measured {"medium" if fa_med_all else "medium or high"}.')
        if 'qlearning' not in explained and q_other:
            breakdown += f' Q-learning in addition ends {f(q_other, "f1")} campaigns per seed without reaching a print the CNN grades low.'

    abstract = (f'Stringing — thin strands of plastic left when the nozzle travels between features — is one of the most common defects of fused-filament '
                f'3D printing. Using {len(D.runs)} twin-tower prints of {len(D.rec)} slicer recipes and {len(D.frames):,} layer photos, we compare three ways to predict '
                f'stringing and suggest retraction speed, retraction distance and nozzle temperature: (1) a convolutional network (StringNet: ImageNet ResNet-18 with '
                f'an ordinal CORAL head and a camera-coverage head) combined with a settings model trained on the CNN’s own verdicts, (2) deep reinforcement learning '
                f'(Double DQN) and (3) tabular Q-learning, both trained in a simulator built from the CNN. We also propose VISOR, a closed-loop tuner that watches each '
                f'test print and stops it as soon as a sequential probability ratio test is decisive (doomed prints are aborted, good ones accepted early), starts from '
                f'a physics-informed monotone prior, updates it with a Gaussian process after every print and re-plans by dynamic programming. On recipes never seen in '
                f'training ({reps} × {nf}-fold recipe-held-out cross-validation) StringNet labels {f(sn_acc, "pct1")} of the later-half layer photos used for evaluation '
                f'correctly (v1 TinyCNN {f(tiny_acc, "pct1")}; an ensemble of two StringNets {f(ens_acc, "pct1")}; print-level macro F1 {f(sn_f1, "f3")}), whereas a '
                f'random photo split would report {f(sn_rand, "pct1")}; from the layers printed so far it calls the final severity of {f(tl50, "pct")} of prints '
                f'correctly by the half-way layer. In tuning campaigns from all {ncamp} start recipes, scored offline on the measured labels of recipes that were really '
                f'printed, the four main methods end {f(H["succ_lo"], "pct")}–{f(H["succ_hi"], "pct")} of campaigns on a measured-low recipe (rubric 0–1), against '
                f'{f(D.start_succ, "pct")} without tuning and {f(H["oracle"], "pct")} for an oracle that knows the labels. VISOR gets there with {f(H["visor_mat"])} '
                f'full-print equivalents of filament per campaign instead of {f(H["mat_lo"])}–{f(H["mat_hi"])}, because it stops every test print, aborted or '
                f'accepted, after {f(H["sprt_frac"], "pct")} of its layers on average. The three settings changed together in the data, so the suggestions '
                f'are directions along the explored settings, not single-setting effects.')

    frames_fig = (f'<figure class="photos" id="photos">{frames_html(D, 2.1)}<figcaption><b>Fig. @@FIG:photos@@.</b> Layer photos from this dataset near the '
                  f'end of three prints, one per class: the two towers with no strings (low), a few strands (medium) and webbing (high).</figcaption></figure>')
    noz_txt = f'{len(D.nozzles)} nozzle sizes, {mm(D.nozzles[0])}–{mm(D.nozzles[-1])} mm'
    cond_txt = f'{D.cond_per_nozzle[0]} slicer conditions per nozzle' if len(D.cond_per_nozzle) == 1 else 'several slicer conditions per nozzle'

    body = f"""
<h1>Seeing and Steering Stringing: CNN, Deep Reinforcement Learning, Q&#8209;learning and a Novel Closed&#8209;Loop Tuner for FFF Retraction Settings</h1>
<div class="meta">Jaswanthi Vijayakumar · ENGR_O 501 Deep and Reinforcement Learning · University of British Columbia Okanagan · {date.today():%d %B %Y}<br>
Builds on: Krishnamurthy, Crawford &amp; Milani, Int. J. Precis. Eng. Manuf. 27:47–62 (2026) [1]. Every result number is generated from the result files in 03_Results;
the {f(D.paper_acc, 'pct')} random-split accuracy marked in {fref('cnn/fig_leakage.png')} is quoted from [1], and two parameter counts in {tref('cnn')} are derived (see its caption).</div>
<div class="abstract"><div class="label">Abstract</div><p>{abstract}</p></div>
<div class="kw"><b>Keywords:</b> fused filament fabrication · stringing · retraction · convolutional neural network · ordinal regression · Double DQN ·
Q&#8209;learning · sequential probability ratio test · Gaussian process · data leakage</div>

<h2>1. What is stringing?</h2>
<p>In fused filament fabrication (FFF) a heated nozzle extrudes molten plastic. When the nozzle <b>travels</b> without printing — for example from one tower to the
other — molten plastic keeps <b>oozing</b> under its own pressure and is pulled into thin hairs. These are <b>strings</b>; many strings form a <b>web</b>.
Printers fight this with <b>retraction</b>: before a travel the extruder pulls the filament back by a <i>retraction distance</i> at a <i>retraction speed</i>,
relieving the pressure in the nozzle. A hotter nozzle makes the plastic runnier and oozing stronger. In general (background, not tested here), too little or too
slow retraction, or too hot a nozzle, produce stringing; too much retraction causes other defects (under-extrusion, clogging). The usual fix is trial and error. Our earlier study detected
stringing in layer photos with a small CNN [1]; reinforcement learning has been proposed for defect mitigation in additive manufacturing [12].
This project closes the loop from the camera to the three settings ({fref('photos')}).</p>
{frames_fig}
<p class="note">Rubric used for every print: 0 none · 1 light (≤ 3 strings, all &lt; 5 mm) · 2 moderate (4–10 strings or any 5–15 mm) · 3 severe (&gt; 10 strings, any &gt; 15 mm, or webbing).
Classes: low = 0–1, medium = 2, high = 3.</p>

<h2>2. Data and evaluation protocol</h2>
<p>The dataset contains {len(D.runs)} prints of {len(D.rec)} slicer recipes ({noz_txt}; {cond_txt}; {D.repeat_recipes} recipes printed {D.max_prints} times, the rest once)
and {len(D.frames):,} layer photos ({D.img_w} × {D.img_h} px, one per layer). Each recipe fixes the three settings studied here. The settings changed <b>together</b>
across slicer conditions, so no single-setting causal effect can be identified; suggestions are directions along the explored settings.</p>
<p><b>Honest evaluation.</b> All prints of a recipe are kept in the same fold of a {nf}-fold cross-validation, so every prediction concerns recipes the model never saw;
a random split of the photos would leak near-duplicate layers into training [13]. The recognition models are evaluated on {reps} differently shuffled repeats of this
split ({folds_total} test folds); every downstream method uses the out-of-fold CNN outputs of the first repeat. <b>Tuning campaigns</b> score every suggestion method the
same way: starting from each of the {ncamp} recipes, the method proposes the next recipe; that recipe’s real print is shown to the CNN layer by layer; a <i>low</i>
verdict ends the campaign; at most {K.H} prints. The campaign’s answer (the printed recipe with the best CNN verdict) is scored on its <b>measured</b> rubric label,
which no method ever sees; the campaign <b>succeeds</b> when that label is low (rubric 0–1: no or light stringing). Filament is counted in full-print equivalents
(layers printed / layers of a full print). Moves stay within one nozzle size, and no printed
recipe of the {no_low} mm nozzles was measured low, so at most {f(D.ceiling, 'pct')} of campaigns can succeed.</p>

<h2>3. Method 1 — CNN: predict stringing from photos, then suggest settings</h2>
<h3>3.1 How it works</h3>
<p><b>StringNet</b> reads a {D.img_w} × {D.img_h} grayscale layer photo with an ImageNet-pretrained ResNet-18 [3], pools the last feature map by global average <i>and</i> global max
(strings are thin and sparse, so the maximum keeps them), and has two heads on a 128-unit layer. The <b>ordinal (CORAL) head</b> [2] outputs one severity score
<i>g</i>(<i>x</i>) and two ordered thresholds:</p>
<div class="eq">P(<i>y</i> &gt; <i>k</i> | <i>x</i>) = σ(<i>g</i>(<i>x</i>) + <i>b<sub>k</sub></i>), <i>b</i><sub>2</sub> = <i>b</i><sub>1</sub> − softplus(<i>δ</i>);
p(low) = 1 − σ<sub>1</sub>, p(medium) = σ<sub>1</sub> − σ<sub>2</sub>, p(high) = σ<sub>2</sub></div>
<p>The <b>coverage head</b> regresses the camera’s automated reading <i>c</i> (share of the tower gap holding strings), used only as a training target:</p>
<div class="eq">ℒ = Σ<sub><i>k</i>=1,2</sub> <i>w<sub>y</sub></i> BCE(σ<sub><i>k</i></sub>, 𝟙[<i>y</i> &gt; <i>k</i>]) + λ BCE(<i>ĉ</i>(<i>x</i>), <i>c</i>), λ = 0.5</div>
<p>Training: AdamW with a one-cycle schedule, 10× learning rate on the new layers, flips, small rotations, brightness/contrast jitter and noise, early stopping on validation macro F1,
bfloat16 on the GPU (three training processes in parallel). A compact from-scratch variant ({f(compact_m)} M parameters) and an ensemble of both backbones are also reported. A print’s
<b>verdict</b> is its expected rubric label <i>v</i> = 0.5 p(low) + 2 p(medium) + 3 p(high), with the probabilities averaged over the print’s later-half frames.</p>
<p><b>From verdicts to settings.</b> Settings models learn <i>v</i> = <i>f</i>(retraction speed, retraction distance, nozzle temperature, nozzle) from the CNN verdicts of other
folds — no human labels. Candidates: ridge, k-NN, Gaussian process, random forest, gradient boosting and a <b>physics-monotone</b> boosting model whose output may only fall with
retraction speed and distance and only rise with temperature. The selected model also defines the <b>CNN-built world</b> (simulator) in which Methods 2 and 3 learn.</p>
<h3>3.2 Results</h3>
{t_cnn}
<p>On the held-out later-half frames StringNet scores {f(sn_acc, 'pct1')}, the v1 TinyCNN {f(tiny_acc, 'pct1')} and a plain ImageNet ResNet-18 {f(r18_acc, 'pct1')}
(softmax on average pooling, without StringNet’s max pooling, 128-unit layer and coverage head); the compact from-scratch variant and the ensemble score
{'higher, ' if both_higher else ''}on frames ({f(snc_acc, 'pct1')} and {f(ens_acc, 'pct1')}) and on full prints (macro F1 {f(snc_f1, 'f3')} and {f(ens_f1, 'f3')} vs {f(sn_f1, 'f3')}). Paired over the {n_pf} test folds,
StringNet’s frame accuracy differs from the TinyCNN by {pm(pf['tinycnn'])} (higher in {pf['tinycnn']['higher']} of {pf['tinycnn']['n']} folds), from the plain
ResNet-18 by {pm(pf['resnet18_imagenet'])} ({pf['resnet18_imagenet']['higher']} of {pf['resnet18_imagenet']['n']}), from the compact variant by {pm(pf['stringnet_compact'])}
and from the ensemble by {pm(pf['stringnet_ensemble'])}, and its print-level macro F1 from theirs by {pm(pr['stringnet_compact'])} and {pm(pr['stringnet_ensemble'])}:
{within_txt}, so the order of these models is not firm. StringNet remains the CNN that feeds every other method. {tl_txt} Scored on all {f(D.all_photo_n, 'int')}
photos of the first repeat, early layers included (each photo carries its print’s label, but few strings have formed early in a print), StringNet’s out-of-fold
accuracy is {f(D.all_photo_acc, 'pct1')}.{f' Medium is the hardest class for every model (frame recall {f(med_lo)}–{f(med_hi)}): it lies between the other two' + (f' and has the fewest prints ({n_med} of {len(D.runs)})' if fewest_med else '') + '.' if med_hardest else ''}</p>
{t_leak}
<p>A random photo split inflates frame accuracy by {f(infl_lo, 'pts')}–{f(infl_hi, 'pts')} points ({tref('leak')}, {fref('cnn/fig_leakage.png')}): with that protocol the
near-perfect scores of [1] are reproduced, but they do not carry over to recipes the model has not seen. {fref('cnn/fig_dl_comparison.png')} compares the macro F1 of the
recognition models under the honest protocol.</p>
{fig('cnn/fig_leakage.png', f'Frame accuracy (later-half frames) with a random photo split versus the recipe-held-out split; dotted line: the {f(D.paper_acc, "pct")} accuracy reported by [1] with a random split (quoted from that paper, not computed here).', 5.0)}
{fig('cnn/fig_dl_comparison.png', 'Macro F1 on held-out recipes for every recognition model, frame and print level (mean ± SD over folds).', 5.0)}
<p>Using only the layers printed so far, StringNet calls the final severity of {f(tl50, 'pct')} of prints correctly at the half-way layer and at most {f(tl_best, 'pct')} later
({fref('cnn/fig_timeline.png')}); the v1 TinyCNN manages {f(tl50_t, 'pct')} at the half-way layer. Its coverage head tracks the camera reading with <i>r</i> = {f(cnn.get('coverage_r'))}
({fref('cnn/fig_coverage.png')}). {fref('cnn/fig_gradcam.png')} shows Grad-CAM [11] maps of the severity score for correct and wrong predictions.</p>
{fig('cnn/fig_timeline.png', 'Left: print-level accuracy from the layers printed so far. Right: StringNet expected class by print progress for each true class (band = ±1 SD).', 6.3)}
{fig('cnn/fig_coverage.png', f'StringNet coverage head versus the camera’s gap reading on held-out frames (r = {f(cnn.get("coverage_r"))}).', 3.5)}
{fig('cnn/fig_confusion.png', 'Out-of-fold confusion matrices at frame level (row-normalised; counts below).')}
{fig('cnn/fig_learning_curves.png', 'Training loss and validation curves (fold 0); validation macro F1 selects the checkpoint.')}
{fig('cnn/fig_gradcam.png', 'Grad-CAM of the StringNet severity score on held-out frames (orange = evidence for more stringing; red titles = errors).', 6.0)}
{t_sm}
<p>The {T.esc(cnn.get('world_model_label', wm))} has the lowest error against the CNN verdicts ({f(D.smv(wm, 'mae_vs_cnn'), 'f3')}) and is selected without looking at labels;
against the measured labels of unseen recipes its MAE is {f(D.smv(wm, 'mae_vs_measured'), 'f3')} on the 0–3 scale (the CNN verdict itself: {f(get(cnn, 'cnn_verdict_vs_measured.mae'), 'f3')}).
The {T.esc(best_cond_label)} model generalises best to unseen slicer conditions ({f(D.smv(best_cond, 'mae_condition_out_vs_measured'), 'f3')} vs
{f(D.smv(wm, 'mae_condition_out_vs_measured'), 'f3')}){'; every model degrades there, because settings models only interpolate inside the explored settings' if all_worse else ''}.
VISOR uses the physics-monotone model as its prior.</p>
{fig('cnn/fig_settings_models.png', 'Settings models trained on CNN verdicts: error against the measured labels on held-out recipes and on held-out slicer conditions.', 5.7)}
{fig('cnn/fig_settings_response.png', 'CNN stringing verdict against each setting (0.4 mm nozzle) with the out-of-fold settings model. The settings changed together, so each panel shows the joint trend, not the effect of that setting alone.')}
{t_sug}
{t_win}
<p>{win_txt}As a one-step tuner (move to the neighbouring recipe with the lowest predicted stringing, only if it promises a better print than the verdict just observed),
Method 1 ends {f(D.m('cnn', 'campaign_success'), 'pct')} of campaigns on a measured-low recipe with {f(D.m('cnn', 'campaign_prints'))} prints on average
({f(D.m('cnn', 'campaign_false_accept'), 'pct')} false accepts).</p>

<h2>4. Method 2 — Deep reinforcement learning (Double DQN)</h2>
<h3>4.1 How it works</h3>
<p>The tuning task is a finite-horizon Markov decision process. <b>State</b> <i>s</i>: the current recipe (its settings and nozzle) and the number of prints left
<i>r</i> ≤ {K.H}. <b>Actions</b>: stay, or raise / lower retraction speed, retraction distance or temperature ({len(K.ACTIONS)} moves); a move goes to the nearest printed
recipe (same nozzle) whose chosen setting changed by at least {f(K.STEP_SD, 'g')} standard deviations. <b>Reward</b>: −<i>v</i>(<i>s′</i>)/3, the stringing the CNN-built
world predicts for the next recipe. The optimal values satisfy the Bellman equation [8]</p>
<div class="eq"><i>V<sub>h</sub></i>(<i>s</i>) = max<sub><i>a</i></sub> [ <i>r</i>(<i>s</i>, <i>a</i>) + γ <i>V</i><sub><i>h</i>−1</sub>(<i>s′</i>) ], γ = {f(K.GAMMA, 'g')}</div>
<p>which dynamic programming solves exactly (the reference). The Double DQN [6, 7] learns <i>Q</i>(<i>s</i>, <i>a</i>) with a {get(dqn, 'config.hidden', '—')}–{get(dqn, 'config.hidden', '—')}
MLP ({f(get(dqn, 'training.parameters'), 'int')} parameters; input: standardised settings, nozzle one-hot and moves left) from sampled transitions, a replay buffer of
{f(get(dqn, 'config.buffer'), 'int')} transitions and a target network copied every {f(get(dqn, 'config.target_every'), 'int')} updates:</p>
<div class="eq"><i>y</i> = <i>r</i> + γ (1 − done) <i>Q</i><sub>target</sub>(<i>s′</i>, argmax<sub><i>a′</i></sub> <i>Q</i><sub>online</sub>(<i>s′</i>, <i>a′</i>)), &nbsp; loss = Huber(<i>Q</i><sub>online</sub>(<i>s</i>, <i>a</i>) − <i>y</i>)</div>
<p>It <b>predicts stringing</b> through its Q-values: with one move left, −3·<i>Q</i>(<i>s</i>, <i>a</i>) is the predicted rubric label of the next print.</p>
<h3>4.2 Results</h3>
<p>Training: {f(get(dqn, 'training.episodes'), 'int')} episodes × {f(get(dqn, 'training.seeds'), 'int')} seeds ({f(get(dqn, 'training.env_moves_per_seed'), 'int')} simulated prints
per seed, about {f(d_sec, 'int')} s per seed on the {d_dev}); the seed with the best training return in the simulator is reported (the selection uses no labels).
Its {K.H}-move plan ends on recipes with a mean measured label of {f(get(dqn, 'plan.measured_final'))}, the same as the optimal plan ({f(world_plan)}); the return gap to the
optimum is {f(get(dqn, 'plan.return_gap'), 'f3')} ({f(get(dqn, 'plan_all_seeds.mean.return_gap'), 'f3')} ± {f(get(dqn, 'plan_all_seeds.sd.return_gap'), 'f3')} over seeds;
{fref('dqn/fig_dqn_sample_efficiency.png')}). In campaigns it ends {f(get(dqn, 'campaign.success'), 'pct')} on a measured-low recipe with {f(get(dqn, 'campaign.prints'))} prints
({f(get(dqn, 'campaign.false_accept'), 'pct')} false accepts){d_seed_note}. Its next-print forecast has MAE {f(get(dqn, 'prediction.mae_vs_measured'), 'f3')} against the measured
label (Spearman {f(get(dqn, 'prediction.spearman_vs_measured'), 'f3')}) and {f(get(dqn, 'prediction.mae_vs_world_severity'), 'f3')} against the simulator it learned
({fref('dqn/fig_dqn_prediction.png')}).</p>
{fig('dqn/fig_dqn_learning.png', 'Double DQN training return in the CNN-built simulator (moving average; band = ±1 SD over seeds; dashed: optimal plan; dotted: random moves).', 5.6)}
{fig('dqn/fig_dqn_sample_efficiency.png', 'Double DQN sample efficiency: return gap to the optimum (left) and measured label of the plans’ final recipes (right).')}
{fig('dqn/fig_dqn_prediction.png', 'Next-print stringing forecast from the Q-network (−3·Q with one move left) against the measured label (left) and against the simulator it was trained on (right).', 6.8)}
{fig('dqn/fig_dqn_policy_map.png', f'Learned {K.H}-move plans of the Double DQN on the settings map (0.4 mm nozzle).', 5.6)}

<h2>5. Method 3 — Tabular Q-learning</h2>
<h3>5.1 How it works</h3>
<p>Q-learning [4] keeps one value per (prints left, recipe, move): a table of {K.H} × {len(D.rec)} × {len(K.ACTIONS)} = {K.H * len(D.rec) * len(K.ACTIONS):,} entries,
updated after every simulated print with Watkins’ rule</p>
<div class="eq"><i>Q</i>(<i>s</i>, <i>a</i>) ← <i>Q</i>(<i>s</i>, <i>a</i>) + α [ <i>r</i> + γ max<sub><i>a′</i></sub> <i>Q</i>(<i>s′</i>, <i>a′</i>) − <i>Q</i>(<i>s</i>, <i>a</i>) ]</div>
<p>with ε-greedy exploration. The v1 class version’s training schedule ({f(qv1.get('episodes'), 'int')} episodes, α = {f(qv1.get('alpha'), 'g')}), re-run here on
this project’s tuning task, leaves {f(get(qv1, 'coverage.never_updated'), 'pct')} of the entries never updated (median {f(get(qv1, 'coverage.median_updates'), 'int')}
updates per entry); because all rewards are negative, an untried move (still 0) looks best. All v1 numbers below come from this re-run. The corrected version trains {f(qc.get('episodes'), 'int')} episodes with α = {f(qc.get('alpha'), 'g')} ({f(get(qc, 'coverage.never_updated'), 'pct')} never updated,
median {f(get(qc, 'coverage.median_updates'), 'int')}); Double Q-learning [5] (two tables, one selects and the other evaluates) is shown as a variant.</p>
<h3>5.2 Results</h3>
{t_q}
<p>The v1 schedule’s poor result comes from under-training, not from the algorithm: with the same update rule the corrected run closes the return gap to the optimum from
{f(get(qv1, 'plan.return_gap'), 'f3')} to {f(get(qc, 'plan.return_gap'), 'f3')}, its plans end on a measured-low recipe from {f(get(qc, 'plan.success'), 'pct')} of starts
(optimal plan: {f(get(opt_plan, 'success'), 'pct')}; v1: {f(get(qv1, 'plan.success'), 'pct')}), its next-print forecast improves from MAE {f(get(qv1, 'prediction.mae_vs_measured'), 'f3')}
to {f(get(qc, 'prediction.mae_vs_measured'), 'f3')}, and campaign success rises from {f(get(qv1, 'campaign.success'), 'pct')} to {f(get(qc, 'campaign.success'), 'pct')}.
Double Q-learning learns more slowly on this problem (return gap {f(get(qd, 'plan.return_gap'), 'f3')} after the same {f(qd.get('episodes'), 'int')} episodes,
{fref('qlearning/fig_q_sample_efficiency.png')}). The learned Q-table itself is shown in Appendix A ({fref('qlearning/fig_q_table_heatmap.png')}).</p>
{fig('qlearning/fig_q_learning_curve.png', 'Q-learning training return in the simulator by configuration (mean ± SD over seeds; dashed: optimal plan).', 6.2)}
{fig('qlearning/fig_q_sample_efficiency.png', 'Q-learning sample efficiency: return gap to the optimum (left) and share of plans ending on a measured-low recipe (right) against training episodes.')}
{fig('qlearning/fig_q_prediction.png', 'Next-print stringing predicted from the Q-table versus the measured label: v1 schedule re-run here (left) and corrected (right); never-updated entries still predict 0.')}
{fig('qlearning/fig_q_policy_map.png', f'Q-learning {K.H}-move plans on the settings map (0.4 mm nozzle): v1 schedule re-run here (left) and corrected (right).')}

<h2>6. Novel method — VISOR (Vision-Informed Sequential Optimal Retuning)</h2>
<h3>6.1 How it works</h3>
<p>VISOR closes the loop between the camera and the settings. <b>(1) Early stopping.</b> While a test print grows, every layer’s CNN probabilities add evidence to a Wald sequential
probability ratio test [9], and the print is stopped as soon as the evidence is decisive either way: doomed prints are aborted, good ones accepted early.</p>
<div class="eq">Λ<sub><i>t</i></sub> = Σ<sub>layers ≥ π<sub>0</sub></sub> κ [ log((<i>p</i><sub>med</sub> + <i>p</i><sub>high</sub> + ε)/(<i>p</i><sub>low</sub> + ε)) − <i>c</i> ], &nbsp; ε = {f(get(nov, 'settings.eps'), 'g')}</div>
<div class="eq">abort (not low) if Λ<sub><i>t</i></sub> ≥ <i>A</i> = log((1 − β)/α); &nbsp; accept (low) if Λ<sub><i>t</i></sub> ≤ <i>B</i> = log(β/(1 − α))</div>
<p>with α = {f(sprt.get('alpha'), 'g')} and β = {f(sprt.get('beta'), 'g')}. Per test fold, (κ, <i>c</i>, π<sub>0</sub>) are tuned on the other folds: the fewest printed layers whose
decision agrees with the full-print verdict on at least {f(sprt.get('agreement_target'), 'pct')} of the training prints.
<b>(2) Physics-informed prior.</b> The monotone boosting model of Section 3 (its predicted stringing may only fall with retraction speed and distance and only rise with temperature), trained on the CNN verdicts of the other folds.
<b>(3) Bayesian update.</b> After each print the residual between the observed verdict and the prior is spread to similar recipes with a Gaussian process [10]:</p>
<div class="eq">μ = <i>m</i> + <i>k</i>(<i>X</i>, <i>X</i><sub>obs</sub>) [ <i>K</i>(<i>X</i><sub>obs</sub>, <i>X</i><sub>obs</sub>) + σ²<i>I</i> ]<sup>−1</sup> (<i>y</i><sub>obs</sub> − <i>m</i><sub>obs</sub>), &nbsp; <i>k</i>(<i>z</i>, <i>z′</i>) = τ² exp(−‖<i>z</i> − <i>z′</i>‖² / 2ℓ²), τ² = ρσ²</div>
<p>σ² is the variance of (CNN verdict − prior) and ℓ, ρ are chosen by inner cross-validation on the other folds (no measured labels).
<b>(4) Re-planning.</b> Dynamic programming on μ chooses the next recipe for the prints left (model-predictive control). No recipe is printed twice.</p>
<p class="note"><b>Honest caveats found in review.</b> The inner cross-validation picks the shortest length-scale in the grid (ℓ = {f(ell_min, 'g')}, standardised settings) in
{n_short} of {len(ells)} folds, so the Gaussian-process update changes few decisions: VISOR and its “no Bayesian update” ablation differ by {diff_upd} {camp_word(diff_upd)} in
success ({tref('abl')}). The filament saving comes from stopping every test print early, accepted ones included. Early verdicts of aborted prints are milder than their full-print verdicts (mean severity
{f(early.get('early_sev'))} vs {f(early.get('full_print_sev'))} on the 0–3 scale; strings keep growing), which the planner sees as slightly optimistic severities.</p>
<h3>6.2 Results</h3>
<p>The SPRT alone prints {f(sprt.get('mean_fraction_printed'), 'pct')} of each print on average ({f(get(sprt, 'mean_fraction_by_measured_class.low'), 'pct')} for measured-low,
{f(get(sprt, 'mean_fraction_by_measured_class.medium'), 'pct')} for medium and {f(get(sprt, 'mean_fraction_by_measured_class.high'), 'pct')} for high prints), and its decision agrees
with the full-print verdict on {f(sprt.get('agreement_with_full'), 'pct')} of the {f(sprt.get('n_prints'), 'int')} prints. Its low/not-low accuracy against the measured labels is
{f(sprt.get('accuracy_vs_measured'), 'pct')} (full-print verdict: {f(sprt.get('full_print_accuracy_vs_measured'), 'pct')}); the price of stopping early is that
{f(sprt.get('false_abort_rate'), 'pct')} of the measured-low prints are aborted (full-print verdict: {f(sprt.get('full_print_false_reject_rate'), 'pct')} rejected). {stop_txt}</p>
{t_abl}
<p>Stopping every test print early is what saves filament: run to the end (“{abl_lab['no_abort']}”), VISOR uses
{f(na_mat / v_mat if isnum(na_mat) and v_mat else np.nan, 'f1')}× as much ({f(na_mat)} vs {f(v_mat)} full-print equivalents per
campaign) for a success that differs by {diff_abort} {camp_word(diff_abort)}. Removing the physics prior or the Bayesian update does not lower success in these offline campaigns
({f(get(abl, 'no_physics_prior.success'), 'pct')} and {f(nu_succ, 'pct')} vs {f(v_succ, 'pct')}). The prior’s advantage is small in prediction (MAE {f(get(nov, 'prediction.mae_vs_measured'), 'f3')}
against the measured label vs {f(get(nov, 'prediction.world_severity.mae_vs_measured'), 'f3')} for the Gaussian-process world, {tref('sm')}) but clear in open-loop plans: a {K.H}-move plan on
the prior ends on recipes with a mean measured label of {f(get(nov, 'plan.measured_final'))}, the optimal plan on the Gaussian-process world on {f(world_plan)}. A campaign, however,
stops at the first print the CNN grades low, so it rewards reaching any low recipe, not the one with the least stringing. “{greedy_lab}”, which drops the physics
prior, the Bayesian update and re-planning at once, reaches only {f(get(abl, 'sprt_greedy.success'), 'pct')}; the drop belongs to that combination, not to re-planning alone.</p>
{fig('novel/fig_visor_sprt_traces.png', 'SPRT evidence Λ<sub>t</sub> against print progress for example prints; dashed lines are the abort and accept thresholds.', 6.3)}
{fig('novel/fig_visor_stop_progress.png', 'Where the SPRT stops each test print and what it decides, by measured class.')}
{fig('novel/fig_visor_ablation.png', 'VISOR against its ablations: success and filament per campaign.', 6.6)}
{fig('novel/fig_visor_campaign_example.png', 'One VISOR campaign on the settings map: belief before the first print (left) and at the last decision (right), with verdicts and abort points.', 6.6)}

<h2>7. Step-by-step comparison</h2>
{t_steps}
{t_cmp}
<p>The four main methods end {f(H['succ_lo'], 'pct')}–{f(H['succ_hi'], 'pct')} of the {ncamp} campaigns on a measured-low recipe — {spread} {camp_word(spread)} between best and worst, while
Q-learning alone varies by ±{f(q_sd, 'pts')} points between seeds — against {f(D.start_succ, 'pct')} without tuning, {f(H['random'], 'pct')} for random moves and
{f(H['oracle'], 'pct')} for an oracle that plans on the measured labels. Low means rubric 0–1; only
{f(r0_lo, 'pct')}–{f(r0_hi, 'pct')} of campaigns end string-free (rubric 0). The ceiling is {f(D.ceiling, 'pct')}: moves stay within a nozzle size, and no recipe of the
{no_low} mm nozzles printed low. {breakdown} The tuner therefore matters less than the recognition step: fewer low/medium confusions of the CNN would raise success for
every method. The methods do differ in cost: VISOR needs {f(H['visor_mat'])} full prints of filament per campaign instead of {f(H['mat_lo'])}–{f(H['mat_hi'])}.
{pred_txt}</p>
{fig('comparison/fig_compare_pipeline.png', 'How each method turns camera data into settings suggestions.')}
{fig('comparison/fig_compare_outcome.png', 'Outcome on real measured prints for every method and reference.')}
{fig('comparison/fig_compare_cost.png', 'Test prints and filament per tuning campaign.')}
{fig('comparison/fig_compare_prediction.png', f'Prediction error (MAE, 0–3): Method 1 and VISOR on {PS["n_rec"]} recipes, RL on {PS["n_pairs"]} recipe-move pairs, so not comparable.', 5.6)}
{fig('comparison/fig_compare_tradeoff.png', 'Success against filament used: up and to the left is better.', 5.6)}

<h2>8. How to reduce stringing — suggestions from this project</h2>
<div class="box warm"><ul>
<li><b>More and faster retraction and a cooler nozzle went with less stringing in the data.</b> For the 0.4 mm nozzle the CNN verdict falls with retraction {join_and(falls)} and rises with {join_and(rises)}
(Spearman: {dir_txt}); the suggested recipes and the CNN-low window are in {tref('sug')} and {tref('win')}. Because the three settings moved together, treat this as
one direction to move in, not as three independent laws.</li>
<li><b>Start from the suggested recipes</b> ({tref('sug')}) and stay inside the CNN-low window of {tref('win')} for each nozzle size. For the {no_low} mm nozzles
{nl_txt}, so settings outside the explored range may be needed there (untried combinations inside the range were never printed).</li>
<li><b>Stop every test print early.</b> VISOR’s SPRT decided after {f(H['sprt_frac'], 'pct')} of the layers on average, aborting doomed prints and accepting good ones
early, and agreed with the full-print verdict on {f(H['sprt_agree'], 'pct')} of prints, cutting filament per campaign from {f(na_mat)} to {f(v_mat)} full prints.</li>
<li><b>When you stop early, plan with a model that learns.</b> With early stopping, VISOR (physics prior + Bayesian update + re-planning) ended {f(v_succ, 'pct')} of
campaigns on a measured-low recipe versus {f(get(abl, 'sprt_greedy.success'), 'pct')} for a greedy one-step rule on the CNN world without prior or update
({tref('abl')}); this compares the three parts together, not re-planning alone. With full prints the one-step rule of Method 1 was already about as good as the learned plans
({f(D.m('cnn', 'campaign_success'), 'pct')} vs {f(D.m('dqn', 'campaign_success'), 'pct')} and {f(D.m('qlearning', 'campaign_success'), 'pct')}).</li>
<li>General practice (not measured here): keep travel moves short, enable combing, dry the filament, and avoid excessive retraction that can grind or clog.</li></ul></div>

<h2>9. Discussion and limitations</h2>
<p>The CNN judges the printed part itself, so it does not depend on the settings, while the settings models only interpolate inside the explored settings (their error
rises on unseen slicer conditions, {tref('sm')}). Reinforcement learning is evaluated offline: its simulator is the CNN-built world and outcomes are the measured labels
of recipes that were really printed; no new prints were made. With only {len(D.rec)} recipes the decision problem is small enough for dynamic programming to solve
exactly, so the RL agents are benchmarks here: the corrected Q-learner and the DQN come within {f(gap_share, 'pct1')} of the optimal return, but only after thousands of simulated tuning episodes
({f(qc.get('episodes'), 'int')} and {f(get(dqn, 'training.episodes'), 'int')}, each up to {K.H} prints) — impossible on a real printer, where every reward is a physical
print. VISOR is designed for that setting: it runs no simulated episodes, tunes {f(get(nov, 'training.parameters'), 'int')} hyper-parameters on CNN outputs only, and learns
from each print. Limitations: in {f(min(D.m(k, 'campaign_false_accept') for k in METHODS4), 'pct')}–{f(max(D.m(k, 'campaign_false_accept') for k in METHODS4), 'pct')} of
campaigns the CNN accepts a print that was really medium or high; one material (PLA), one printer and one geometry; and the dataset varies the three settings
together, so a factorial experiment is needed to separate their effects.</p>

<h2>10. Conclusion and next steps</h2>
<p>A CNN can grade stringing on unseen recipes ({f(sn_acc, 'pct1')} of the later-half layer photos used for evaluation, print-level macro F1 {f(sn_f1, 'f3')}), and a settings model trained only on its
verdicts predicts the measured stringing of unseen recipes with MAE {f(D.smv(wm, 'mae_vs_measured'), 'f2')} on the 0–3 scale. Deep RL and Q-learning learn multi-step
tuning plans in a CNN-built simulator; trained properly, both come close to the optimal plan (return gap {f(get(dqn, 'plan.return_gap'), 'f3')} and {f(get(qc, 'plan.return_gap'), 'f3')},
at most {f(gap_share, 'pct1')} of the optimal return), while the v1 schedule re-run here does not ({f(get(qv1, 'plan.return_gap'), 'f3')}). In closed-loop campaigns on real
measured prints the four main methods reach a similar success rate ({f(H['succ_lo'], 'pct')}–{f(H['succ_hi'], 'pct')} of campaigns end on a measured-low recipe; the v1 schedule:
{f(v1_succ, 'pct')}), limited by recipes that never printed low and by the CNN’s false accepts; VISOR, the proposed closed-loop tuner,
gets there with about {f(H['visor_share'], 'pct')} of the filament because its SPRT stops every test print, aborted or accepted, after about {f(H['sprt_frac'], 'pct')} of its
layers on average. Next: run VISOR live on the printer, a factorial design of
experiments, a CNN that separates low from medium better, and other materials and geometries.</p>

<h2>References</h2>
<ol class="refs">
<li>Krishnamurthy RJ, Crawford B, Milani AS (2026) A preliminary step towards intelligent, layer-by-layer self-correction of stringing defect in fused filament fabrication using limited data. Int J Precis Eng Manuf 27:47–62.</li>
<li>Cao W, Mirjalili V, Raschka S (2020) Rank consistent ordinal regression for neural networks. Pattern Recognit Lett 140:325–331.</li>
<li>He K, Zhang X, Ren S, Sun J (2016) Deep residual learning for image recognition. CVPR.</li>
<li>Watkins CJCH, Dayan P (1992) Q-learning. Mach Learn 8:279–292.</li>
<li>van Hasselt H (2010) Double Q-learning. NeurIPS 23.</li>
<li>Mnih V et al. (2015) Human-level control through deep reinforcement learning. Nature 518:529–533.</li>
<li>van Hasselt H, Guez A, Silver D (2016) Deep reinforcement learning with double Q-learning. AAAI.</li>
<li>Sutton RS, Barto AG (2018) Reinforcement learning: an introduction, 2nd edn. MIT Press.</li>
<li>Wald A (1945) Sequential tests of statistical hypotheses. Ann Math Stat 16:117–186.</li>
<li>Rasmussen CE, Williams CKI (2006) Gaussian processes for machine learning. MIT Press.</li>
<li>Selvaraju RR et al. (2017) Grad-CAM: visual explanations from deep networks. ICCV.</li>
<li>Chung J, Shen B, Law AC, Kong ZJ (2022) Reinforcement learning-based defect mitigation for quality assurance of additive manufacturing. J Manuf Syst 65:822–835.</li>
<li>Kapoor S, Narayanan A (2023) Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4:100804.</li>
</ol>

<h2 class="pb">Appendix A. The learned Q-table</h2>
{fig('qlearning/fig_q_table_heatmap.png', 'The learned Q-table (corrected, seed 0) for the 0.4 mm recipes × moves, read as predicted next-print stringing (−3·Q with one move left). '
     '“same”: no printed recipe in that direction, so the move repeats the recipe; “untried”: an entry that training never updated (it still holds 0).', 4.8)}"""
    return body


# ------------------------------------------------------------------ one page
def mini_chart(D, width_in=3.45):
    """Small, legible bar chart of filament per campaign with the success rate (numbers from comparison/summary.json).
    Rendered in memory for the one-page summary only; nothing is written to 03_Results."""
    import matplotlib.pyplot as plt
    import plotstyle as ps
    ps.apply()
    spec = [('cnn', '1 CNN + settings', ps.BLUE), ('dqn', '2 Deep RL (DQN)', ps.ORANGE), ('qlearning', '3 Q-learning', ps.AQUA),
            ('novel', 'VISOR (novel)', ps.MAGENTA)]
    rows = [(name, D.m(k, 'campaign_material'), D.m(k, 'campaign_success'), col) for k, name, col in spec]
    nt = D.base.get('No tuning (start recipe)', {})
    rows.append(('No tuning', num(nt.get('material')), num(nt.get('success')), ps.MUTED))
    rows = [r for r in rows if isnum(r[1]) and isnum(r[2])]
    if not rows:
        return ''
    fig_, ax = plt.subplots(figsize=(width_in, .25 * len(rows) + .62))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=.64)
    for i, r in enumerate(rows):
        ax.text(r[1] + .05, i, f'{r[1]:.2f}  ·  {100 * r[2]:.0f}% success', va='center', fontsize=6.8, color=ps.INK2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r[1] for r in rows) * 1.75)
    ax.tick_params(axis='x', labelsize=6.5)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Filament per tuning campaign (full-print equivalents)', fontsize=6.8)
    ax.set_title('Filament per campaign, with the success rate', fontsize=7.6, pad=4)
    buf = io.BytesIO()
    fig_.savefig(buf, format='png', dpi=260)
    plt.close(fig_)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="width:{width_in}in" alt="filament and success per method">'


# Build the one-page summary (CSS and HTML) from the same data as the full report.
def one_page(D):
    H = D.headline()
    PS = D.pred_sets()
    q, nov = D.q, D.nov
    sn_f1, sn_acc, sn_rand = H['sn_f1'], H['sn_acc'], D.cvv('stringnet', 'frame', 'accuracy_mean', 'random')
    tiny_acc, ens_acc = D.cvv('tinycnn', 'frame', 'accuracy_mean'), D.cvv('stringnet_ensemble', 'frame', 'accuracy_mean')
    wm = D.cnn.get('world_model', 'gp')
    models = [m for m in D.sm.model if m != 'constant'] if len(D.sm) else []
    best_cond = min(models, key=lambda m: D.smv(m, 'mae_condition_out_vs_measured')) if models else 'physics'
    best_cond_label = D.sm.set_index('model').label.get(best_cond, best_cond) if len(D.sm) else best_cond
    w4 = D.window(.4)
    window = ''
    if w4 is not None and not pd.isna(w4.speed_min):
        s, d_, t = window_cells(w4)
        window = (f' Recipes the CNN grades low for 0.4 mm: {s} mm/s, {d_} mm, {t} °C ({f(w4.measured_low_share_inside, "pct")} of them really printed low).')
    rows = ''
    for k, name in [('cnn', '1 CNN + settings model'), ('dqn', '2 Deep RL (DQN)'), ('qlearning', '3 Q-learning'), ('novel', 'VISOR (novel)')]:
        rows += (f'<tr{" class=hl" if k == "novel" else ""}><td class="nw">{name}</td><td class="n">{f(D.m(k, "prediction_mae"), "f3")}</td><td class="n">{f(D.m(k, "campaign_success"), "pct")}</td>'
                 f'<td class="n">{f(D.m(k, "campaign_measured_final"))}</td><td class="n">{f(D.m(k, "campaign_prints"))}</td><td class="n">{f(D.m(k, "campaign_material"))}</td></tr>')
    nt = D.base.get('No tuning (start recipe)', {})
    rows += (f'<tr><td class="nw">No tuning (reference)</td><td class="n">n/a</td><td class="n">{f(nt.get("success"), "pct")}</td><td class="n">{f(nt.get("measured_final"))}</td>'
             f'<td class="n">{f(nt.get("prints"))}</td><td class="n">{f(nt.get("material"))}</td></tr>')
    sug = D.sug[np.isclose(D.sug.nozzle_mm, .4)].head(1) if len(D.sug) else D.sug
    s04 = (f'{sug.speed.iloc[0]:.0f} mm/s, {sug.distance.iloc[0]:.1f} mm, {sug.temperature.iloc[0]:.0f} °C') if len(sug) else f(None)
    css = T.REPORT_CSS + EXTRA_CSS + """@page{size:Letter;margin:9mm 10mm}body{font-size:8.6pt;line-height:1.36;max-width:none;margin:0;padding:0}
h1{font-size:15pt;margin:0 0 2px}h2{font-size:9.8pt;margin:6px 0 2px;padding-bottom:1px}p{margin:2px 0 4px}ul{margin:2px 0 4px 15px;padding:0}li{margin:0 0 2px}
table{font-size:7.8pt;margin:3px 0 3px}th,td{padding:2.4px 4px}.cols{display:grid;grid-template-columns:1.03fr 1fr;gap:13px}.meta{margin-bottom:4px;font-size:8pt}
.small{font-size:7.3pt;color:#555;line-height:1.3;text-align:left;margin:1px 0 3px}.note{padding:4px 8px;margin:4px 0;font-size:7.7pt;line-height:1.33}"""
    q_v1_ep, q_c_ep = get(q, 'configs.v1.episodes'), get(q, 'configs.corrected.episodes')
    body = f"""<h1>Seeing and Steering Stringing — the project on one page</h1>
<div class="meta">Jaswanthi Vijayakumar · ENGR_O 501 Deep and Reinforcement Learning · University of British Columbia Okanagan · {date.today():%d %B %Y}</div>
<div class="cols"><div>
<h2>What is stringing?</h2><p>Thin strands of plastic left when a 3D printer’s nozzle travels between features: molten plastic oozes and is dragged into hairs or webs.
Printers fight it mainly with <b>retraction distance</b>, <b>retraction speed</b> and <b>nozzle temperature</b>, today tuned by trial-and-error reprints.</p>
<h2>Data</h2><p>{len(D.runs)} twin-tower prints of {len(D.rec)} slicer recipes ({len(D.nozzles)} nozzle sizes), {len(D.frames):,} layer photos, rubric 0–3 → low / medium / high.
Every model is tested on recipes it never saw; every suggestion is scored on how that recipe really printed.</p>
<h2>Methods</h2><ul>
<li><b>1 CNN.</b> StringNet (ResNet-18 + ordinal head + camera-coverage head) grades each photo; a settings model learns stringing = f(speed, distance, temperature) from the CNN’s verdicts and suggests settings.</li>
<li><b>2 Deep RL.</b> Double DQN learns a {K.H}-print tuning plan (raise/lower one setting per print) in a simulator built from the CNN.</li>
<li><b>3 Q-learning.</b> Same task with a Q-table; the v1 class schedule ({f(q_v1_ep, 'int')} episodes), re-run here, under-trains it; {f(q_c_ep, 'int')} episodes fix that.</li>
<li><b>Novel: VISOR.</b> Watches every test print and stops it as soon as a sequential probability ratio test is decisive (doomed prints aborted, good ones accepted early); starts from a physics-informed prior, updates it with a Gaussian process after every print and re-plans optimally.</li></ul>
<h2>Key numbers</h2><p>On recipes it never saw, StringNet labels <b>{f(sn_acc, 'pct1')}</b> of later-half layer photos correctly (v1 TinyCNN {f(tiny_acc, 'pct1')}; ensemble of two StringNets {f(ens_acc, 'pct1')});
a random photo split would claim {f(sn_rand, 'pct1')} — leakage. Print-level macro F1 {f(sn_f1, 'f3')}. From the layers printed so far it calls the final severity of
{f(H['tl50'], 'pct')} of prints correctly at the <b>half-way layer</b> (TinyCNN {f(D.tlv('tinycnn', .5), 'pct')}). A settings model trained only on CNN verdicts predicts the real
stringing of unseen recipes with MAE {f(D.smv(wm, 'mae_vs_measured'))} (0–3 scale); the {T.esc(best_cond_label).lower().replace(' (novel)', '')} model generalises best to unseen slicer conditions
(MAE {f(D.smv(best_cond, 'mae_condition_out_vs_measured'))} vs {f(D.smv(wm, 'mae_condition_out_vs_measured'))} for the {T.esc(D.cnn.get('world_model_label', wm))}).</p>
{frames_html(D, 1.12, 8)}
<h2>Honest caveats</h2><p class="note">The three settings changed together in the data, so the suggestions are directions, not single-setting effects. RL and VISOR were
evaluated offline on the {len(D.rec)} recipes that were really printed; measured labels are used only for scoring. One material (PLA), printer and geometry.</p>
</div><div>
<h2>Step-by-step comparison (same data, same CNN, real prints)</h2>
<table><tr><th>Method</th><th class="n">pred. MAE</th><th class="n">success</th><th class="n">measured</th><th class="n">prints</th><th class="n">filament</th></tr>{rows}</table>
<p class="small">pred. MAE: predicted vs measured stringing (0–3), on the {PS['n_rec']} recipes (1, VISOR) or {PS['n_pairs']} recipe-move pairs (2, 3): compare only within each
group. Success: the tuning campaign ends on a measured-low recipe (rubric 0–1; {D.ncamp} starts; at most {f(D.ceiling, 'pct')} possible, because no {H['no_low']} mm recipe
printed low). Measured: label of the recommended recipe. Filament: full-print equivalents.</p>
<div style="text-align:center">{mini_chart(D)}</div>
<p>All four main methods reach a similar success; VISOR uses about {f(H['visor_share'], 'pct')} of the filament because it stops every test print early, aborted or accepted.
The remaining failures are mostly prints the CNN passed as low that were measured medium.</p>
<h2>How to reduce stringing (from the data)</h2><ul>
<li><b>More and faster</b> retraction and a <b>cooler</b> nozzle went with less stringing (the three moved together: a direction, not separate effects); lowest-predicted 0.4 mm recipe: {s04}.{window}</li>
<li>Stop a test print once the camera model is confident: VISOR decided after {f(H['sprt_frac'], 'pct')} of the layers on average and agreed with the full print on {f(H['sprt_agree'], 'pct')}.</li>
<li>With early stopping, VISOR’s prior + update + re-planning reached {f(get(nov, 'campaign.success'), 'pct')} success vs {f(get(nov, 'ablations.sprt_greedy.success'), 'pct')} for a greedy one-step rule on the CNN world (no prior, no update).</li></ul>
<h2>What is new</h2><ul><li>Honest recipe-held-out evaluation (shows the random-split inflation).</li><li>Ordinal CNN with camera-coverage supervision; settings model learned from CNN verdicts.</li>
<li>Correctly trained Q-learning and a Double DQN with real tuning moves, scored on measured prints.</li><li>VISOR: early stopping (SPRT) + physics prior + Bayesian update + re-planning.</li></ul>
<h2>Next</h2><p>Run VISOR live on the printer; factorial experiment varying the three settings independently; PETG/ABS and new geometries.</p>
</div></div>"""
    return css, body


# ------------------------------------------------------------------ explainer
def explainer(D):
    H = D.headline()
    tbl, singles, missed = '', [], []
    for _, r in (D.win.iterrows() if len(D.win) else []):
        if pd.isna(r.speed_min):
            tbl += f'<tr><td>{mm(r.nozzle_mm)} mm</td><td class="n">0 of {int(r.recipes)}</td><td colspan="4" class="muted">no recipe graded low by the camera model</td></tr>'
            continue
        s, d_, t = window_cells(r)
        tbl += (f'<tr><td>{mm(r.nozzle_mm)} mm</td><td class="n">{int(r.cnn_low_recipes)} of {int(r.recipes)}</td><td class="n">{s}</td><td class="n">{d_}</td>'
                f'<td class="n">{t}</td><td class="n">{f(r.measured_low_share_inside, "pct")}</td></tr>')
        if int(r.cnn_low_recipes) == 1:
            singles.append(mm(r.nozzle_mm))
        if num(r.measured_low_share_inside) < 1:
            missed.append(mm(r.nozzle_mm))
    notes = ''
    if singles:
        notes += f' For the {join_and(singles)} mm nozzle{"s" if len(singles) > 1 else ""} only one recipe was graded low, so the “range” is a single recipe'
        notes += (f'; for {join_and(missed)} mm that recipe actually printed with more stringing.' if missed else '.')
    # nozzle size in this data: share of recipes measured low per nozzle (not necessarily "bigger is worse"; each nozzle had its own recipes)
    sh = [(n, D.low_share_per_nozzle[n]) for n in sorted(D.low_share_per_nozzle.index)]
    falling = all(a >= b for (_, a), (_, b) in zip(sh, sh[1:]))
    noz_list = join_and(f'{f(v, "pct")} for {mm(n)} mm' for n, v in sh)
    noz_txt = (f'Nozzle size shows {"fewer low prints with larger nozzles" if falling else "no simple “bigger is worse” pattern"} in this dataset: the share of '
               f'recipes that printed low was {noz_list} (each nozzle size was printed with its own recipes, so this is not a pure nozzle effect).') if sh else ''
    body = f"""<h1>What is stringing — and how to reduce it</h1>
<div class="meta">A plain-language explainer for the ENGR_O 501 project “Seeing and Steering Stringing”</div>
<h2>In one sentence</h2><p><b>Stringing</b> is the thin hair-like plastic a 3D printer leaves between separate parts of a layer, caused by molten plastic
oozing from the nozzle while it travels without printing.</p>
<figure class="photos">{frames_html(D, 2.0)}
<p style="text-align:center;font:9pt Segoe UI,Arial;color:#555;margin:.2em 0 0">Real camera frames from this project: two printed towers with no strings (low), a few strands (medium) and webbing (high).</p></figure>
<h2>Why it happens (general background)</h2><ul>
<li><b>Travel moves.</b> To go from one tower to the other the nozzle moves without extruding; the plastic inside is still hot and under pressure.</li>
<li><b>Oozing.</b> Molten plastic leaks out and is pulled into a thread that cools into a string.</li>
<li><b>Retraction</b> is the counter-measure: just before the travel the extruder pulls the filament back. <i>Retraction distance</i> = how far (mm), <i>retraction speed</i> = how fast (mm/s).</li>
<li><b>Nozzle temperature</b>: hotter plastic is runnier and oozes more.</li>
<li>Long travels and wet filament are often named too (not tested here). {noz_txt}</li></ul>
<h2>How it is graded in this project</h2><p>0 none · 1 light (≤ 3 short strings) · 2 moderate (4–10 strings or 5–15 mm) · 3 severe (more strings, longer than 15 mm, or webbing).
Low = 0–1, medium = 2, high = 3.</p>
<h2>How to reduce it (common practice)</h2><ul>
<li><b>Increase retraction distance and speed</b> (within the limits of your extruder; too much retraction can grind the filament or clog the nozzle).</li>
<li><b>Lower the nozzle temperature</b> a few degrees, as long as layers still bond.</li>
<li>Shorten travels (combing, “avoid crossing perimeters”), and dry the filament.</li>
<li><b>Let a camera judge the test print</b>: in this project the camera model called the final stringing correctly for {f(H['tl50'], 'pct')} of prints by the half-way layer,
so a test print can be stopped as soon as the verdict is clear.</li></ul>
<h2>Settings the camera model graded low in this dataset</h2>
<table><tr><th>Nozzle</th><th class="n">recipes graded low</th><th class="n">retraction speed (mm/s)</th><th class="n">retraction distance (mm)</th><th class="n">temperature (°C)</th>
<th class="n">really printed low</th></tr>{tbl}</table>
<p class="note">For each nozzle: the range of settings over the recipes the camera model (CNN) graded low (PLA, this printer and geometry); the last column is how many of
them really printed low.{notes} In this data more and faster retraction and a cooler nozzle went with less stringing, but the three settings were changed together, so use
them as a direction rather than as exact rules.</p>
<h2>What this project found</h2><ul>
<li>A camera model recognised the stringing level in {f(H['sn_acc'], 'pct')} of photos from the second half of prints whose recipes it had never seen
({f(D.all_photo_acc, 'pct')} over all photos, including early layers before strings form).</li>
<li>The four main tuning methods — each a short series of test prints, chosen by the method — found a low-stringing recipe (rubric 0–1) in {f(H['succ_lo'], 'pct')}–{f(H['succ_hi'], 'pct')} of tries,
against {f(D.start_succ, 'pct')} of recipes that were fine to begin with. The misses were mostly nozzles that never printed low, and prints the camera passed that people graded as moderate.</li>
<li>The new method, VISOR, decides about each test print after about {f(H['sprt_frac'], 'pct')} of its layers on average and stops every print there (bad ones abandoned,
good ones accepted early), so it used about {f(H['visor_share'], 'pct')} of the plastic of the other methods.</li></ul>"""
    return body


# ------------------------------------------------------------------ output
def pdf_pages(path):
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        n = len(doc)
        doc.close()
        return n
    except Exception:
        return None


def write(name, body, css=T.REPORT_CSS + EXTRA_CSS, title=None, max_pages=None):
    """HTML + PDF. With max_pages, the page is scaled down in small steps until the PDF fits (or a warning is printed)."""
    OUT.mkdir(parents=True, exist_ok=True)
    body = N.finish(body)
    for bad in ['@@', 'Fig. ?', 'Table ?']:
        if bad in body:
            MISSING.append(f'{name}: unresolved "{bad}"')
    hp = OUT / f'{name}.html'
    pages = None
    for zoom in ([1.0] if max_pages is None else [1.0, .98, .96, .94, .92, .90]):
        extra = '' if zoom == 1.0 else f'@media print{{body{{zoom:{zoom}}}}}'
        hp.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{T.esc(title or name)}</title><style>{css}{extra}</style></head>'
                      f'<body>{body}</body></html>', encoding='utf-8')
        ok = T.html_to_pdf(hp, OUT / f'{name}.pdf')
        pages = pdf_pages(OUT / f'{name}.pdf') if ok else None
        if not ok or max_pages is None or pages is None or pages <= max_pages:
            break
    K.log(name, f'pdf ok ({pages} page{"s" if pages != 1 else ""})' if pages else 'pdf FAILED')
    if max_pages is not None and pages and pages > max_pages:
        MISSING.append(f'{name}: {pages} pages (limit {max_pages})')


# Write the full report, the one-page summary and the explainer as HTML and PDF.
def main():
    D = Data()
    write('Stringing_Project_Report', full_report(D), title='Seeing and Steering Stringing — full report')
    css, body = one_page(D)
    write('One_Page_Summary', body, css=css, title='Stringing project on one page', max_pages=1)
    write('What_is_Stringing', explainer(D), title='What is stringing', max_pages=2)
    if MISSING:
        K.log('WARNING — values or layout checks that failed:', '; '.join(map(str, MISSING)))
    else:
        K.log('all values loaded; page limits met')


if __name__ == '__main__':
    main()
