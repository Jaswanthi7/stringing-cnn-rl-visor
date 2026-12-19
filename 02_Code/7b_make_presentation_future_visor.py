# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 7b_make_presentation_future_visor.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Variant of the 5-minute presentation that shows VISOR as future work.
# Inputs  : 03_Results/ (summaries and figures), 01_Data/02_Images/
# Outputs : 05_Presentation/future_visor/
# Usage   : python 7b_make_presentation_future_visor.py
# ==================================================================================================
"""Build the 5-minute presentation, VERSION WITH VISOR AS FUTURE WORK (12 main slides + appendix) from the results.

Copy of 7_make_presentation.py (which is left unchanged). Differences: the three methods (CNN, Double DQN, Q-learning) are
the results; VISOR is shown only on the last main slide as a future-improvement plan, with its numbers labelled
preliminary, simulation only. Comparison figures come from 03_Results/comparison_no_visor (5b_compare_figs_no_visor.py).
Visible text says "setting combination" where the original said "recipe".

Outputs (05_Presentation/future_visor/): Stringing_5min_brief_future_VISOR.html (editable source), .pdf,
.pptx (one 1920 x 1080 picture per slide + speaker notes), Speaker_script_5min_future_VISOR.md, slides_png/.
Every result number on the slides and in the speaker notes is read from 03_Results (dataset counts from 01_Data,
design constants such as the horizon and discount from common.py, the loss weight from cnn_core.py). The one quoted
number is the random-split accuracy reported by the IJPEM paper [1] (the dotted line of cnn/fig_leakage.png): it is
read from that figure's default in cnn_core.py and labelled as quoted wherever it appears."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import common as K
import report_tools as T

R = K.RESULTS
OUT = K.PROJECT / '05_Presentation' / 'future_visor'
CMP = 'comparison_no_visor'      # VISOR-free comparison figures (5b_compare_figs_no_visor.py)
NAME = 'Stringing_5min_brief_future_VISOR'
BODY_W, BODY_H = 1728, 790      # usable box under a slide title, in px of the 1920 x 1080 slide
MAIN_SLIDES = 12
PITCH_DATE = 'December 2026'     # the class pitches are on 1 and 3 December 2026 (not the build date)
REF1 = 'Krishnamurthy, Crawford &amp; Milani, Int. J. Precis. Eng. Manuf. 27:47–62 (2026)'   # [1], the IJPEM paper


# Read a result JSON, or return an empty dict if it is missing.
def jload(rel):
    p = R / rel
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


# Read a result CSV, or return an empty table if it is missing.
def cload(rel):
    p = R / rel
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# Read a nested value by a dotted path ('a.b.c'), with a default when any key is missing.
def get(d, path, default=None):
    for k in path.split('.'):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


# Return the mean of a {'mean', 'sd'} record, the value itself, or NaN for None.
def mean_of(x):
    return x.get('mean', np.nan) if isinstance(x, dict) else (np.nan if x is None else x)


def quoted_paper_acc():
    """Random-split accuracy reported by the IJPEM paper [1]: quoted, not computed here. It is the dotted line of
    cnn/fig_leakage.png, so it is read from that figure's default in cnn_core.py rather than typed in twice."""
    m = re.search(r'def fig_leakage\([^)]*paper_acc\s*=\s*([0-9.]+)', (K.CODE / 'cnn_core.py').read_text(encoding='utf-8'))
    return float(m.group(1)) if m else np.nan


# Format a number for a slide (percent, decimals or integer); a dash when missing.
def f(v, kind='f2'):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return '—'
        return {'pct': f'{100 * v:.0f}%', 'f2': f'{v:.2f}', 'f3': f'{v:.3f}', 'int': f'{int(round(v)):,}', 'pct1': f'{100 * v:.1f}%'}[kind]
    except Exception:
        return '—'


def human(n):
    """Parameter count -> '39 k' / '11.3 M'."""
    try:
        n = float(n)
    except (TypeError, ValueError):
        return '—'
    if np.isnan(n):
        return '—'
    return f'{n / 1e6:.1f} M' if n >= 1e6 else f'{n / 1e3:.0f} k'


def span(values, kind='f2', to='–'):
    """Range of values: '2.15–2.26', '64–67%' (to=' to ' for the spoken notes)."""
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return '—'
    lo, hi = f(min(v), kind), f(max(v), kind)
    if lo == hi:
        return lo
    return f'{lo.rstrip("%") if kind == "pct" else lo}{to}{hi}'


def nw(s):
    """Keep a number range on one line."""
    return f'<span class="nw">{s}</span>'


# ------------------------------------------------------------------ figures sized to fill their box
def aspect(rel):
    p = R / rel
    if not p.exists():
        return None
    with Image.open(p) as im:
        return im.size[0] / im.size[1]


def fig(rel, w, h):
    """A results figure scaled to the largest size that fits a w x h px box (aspect ratio kept)."""
    a = aspect(rel)
    if a is None:
        return f'<div class="missing">missing: {T.esc(rel)}</div>'
    fw = min(w, h * a)
    return (f'<img class="figimg" src="{T.data_uri(R / rel)}" style="width:{fw:.0f}px;height:{fw / a:.0f}px" '
            f'alt="{T.esc(Path(rel).stem)}">')


def stack(rels, w, h=BODY_H, gap=16):
    """Figures stacked in one column at a common width, as large as w x h allows."""
    ars = [aspect(r) or 2.0 for r in rels]
    fw = min(w, (h - gap * (len(rels) - 1)) / sum(1 / a for a in ars))
    return f'<div class="stack" style="gap:{gap}px">' + ''.join(fig(r, fw, fw / a) for r, a in zip(rels, ars)) + '</div>'


def grid(rows, w=BODY_W, h=BODY_H, gap=22):
    """Rows of figures; each row fills the width, then all rows shrink together to fit the height."""
    ars = [[aspect(r) or 2.0 for r in row] for row in rows]
    hs = [(w - gap * (len(row) - 1)) / sum(a) for row, a in zip(rows, ars)]
    s = min(1.0, (h - gap * (len(rows) - 1)) / sum(hs))
    body = ''.join(f'<div class="frow" style="gap:{gap}px">' + ''.join(fig(r, rh * s * x, rh * s) for r, x in zip(row, a)) + '</div>'
                   for row, a, rh in zip(rows, ars, hs))
    return f'<div class="fgrid" style="gap:{gap}px">{body}</div>'


# HTML for one big-number tile with its label.
def kpi(value, label):
    return f'<div class="kpi"><b>{value}</b><span>{label}</span></div>'


CSS = """
@page{size:1920px 1080px;margin:0}
*{box-sizing:border-box;margin:0}
body{font-family:'Segoe UI',system-ui,Arial,sans-serif;color:#1d2433;background:#e9e7e1}
.slide{width:1920px;height:1080px;padding:72px 96px 64px;position:relative;overflow:hidden;background:#F7F6F2;break-after:page;display:flex;flex-direction:column;gap:26px}
.slide.dark{background:#10172A;color:#D5DAE3}
.eyebrow{font-size:24px;font-weight:700;letter-spacing:3px;text-transform:uppercase;color:#B4440E}
.dark .eyebrow{color:#F26B2B}
h1{font-size:84px;line-height:1.02;font-weight:700;letter-spacing:-1.5px;color:#10172A}
h2{font-size:58px;line-height:1.08;font-weight:700;letter-spacing:-.8px;color:#10172A}
.dark h1,.dark h2,.dark h3{color:#F7F6F2}
h3{font-size:32px;font-weight:650;color:#10172A;margin-bottom:4px}
p,li{font-size:30px;line-height:1.38}
ul,ol{padding-left:34px} li{margin-bottom:8px} li:last-child{margin-bottom:0}
.lead{font-size:34px;line-height:1.35}
.muted{color:#5B6375}.dark .muted{color:#9AA3B5}
.note{font-size:22px;line-height:1.35;color:#5B6375}
.row{display:flex;gap:40px;align-items:flex-start;flex:1;min-height:0}
.col{display:flex;flex-direction:column;gap:18px;min-width:0}
.card{background:#ECEAE3;border-radius:18px;padding:24px 30px;display:flex;flex-direction:column;gap:10px}
.dark .card{background:#1B2540}
.card p,.card li{font-size:25px}
.card.accent{border-left:8px solid #F26B2B}
.card.lg p,.card.lg li{font-size:28px}
.nw{white-space:nowrap}
.math{font-family:'Cambria Math',Cambria,Georgia,serif;font-size:29px;background:#FFFFFF;border:2px solid #E3E0D6;border-radius:14px;padding:16px 22px;line-height:1.5;color:#10172A}
.math.sm{font-size:26px}
.dark .math{background:#1B2540;border-color:#2A3349;color:#F7F6F2}
.math i{font-style:italic}
.big{font-size:88px;font-weight:750;line-height:1;color:#B4440E;letter-spacing:-2px}
.dark .big{color:#F26B2B}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:28px}
.tiles4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:24px}
.tile{background:#FFFFFF;border:2px solid #E3E0D6;border-radius:18px;padding:24px 28px;display:flex;flex-direction:column;gap:12px}
.tile p{font-size:25px;line-height:1.32}
.tile .big{font-size:80px;line-height:1}
.tiles.lg .tile p{font-size:27px}
.tiles.lg .tile .big{font-size:84px}
.tiles4 .tile p{font-size:23px}
.tiles4 .tile .big{font-size:62px;letter-spacing:-1.5px}
.dark .tile{background:#1B2540;border-color:#2A3349}
.kpis{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.kpi{background:#FFFFFF;border:2px solid #E3E0D6;border-radius:16px;padding:16px 20px;display:flex;flex-direction:column;gap:8px}
.kpi b{font-size:50px;font-weight:750;line-height:1;color:#B4440E;letter-spacing:-1px}
.kpi span{font-size:21px;line-height:1.3;color:#5B6375}
table{border-collapse:collapse;width:100%;font-size:22px;font-variant-numeric:tabular-nums}
th{text-align:left;border-bottom:2px solid #10172A;padding:8px 10px;font-weight:650;vertical-align:bottom}
td{border-bottom:1px solid #D9D6CC;padding:7px 10px;vertical-align:top}
td.n,th.n{text-align:right;white-space:nowrap}
tr.hl td{background:#FFF1E8;font-weight:650}
tr.ref td{color:#5B6375}
table.lg{font-size:27px} table.lg th{padding:10px 14px} table.lg td{padding:17px 14px;line-height:1.35}
.fig{display:flex;justify-content:center;align-items:center;min-height:0;flex:1}
.figimg{display:block;border-radius:8px;background:#fff}
.stack{display:flex;flex-direction:column;align-items:center}
.fgrid{display:flex;flex-direction:column;align-items:center;justify-content:center;flex:1;min-height:0}
.frow{display:flex;justify-content:center;align-items:center}
.frames{display:flex;gap:22px}
.frames div{display:flex;flex-direction:column;gap:8px}
.frames img{width:330px;height:264px;object-fit:cover;border-radius:12px}
.vframes{display:flex;flex-direction:column;gap:18px}
.vframes img{width:340px;height:272px;object-fit:cover;border-radius:12px}
.vframes div{display:flex;align-items:center;gap:20px}
.flist{display:flex;flex-direction:column;justify-content:space-between;gap:20px;flex:1}
.flist>div{display:flex;align-items:center;gap:26px}
.flist img{width:300px;height:240px;object-fit:cover;border-radius:12px}
.flist .desc{font-size:24px;line-height:1.3;color:#5B6375;width:300px}
.tag{font-size:26px;font-weight:650;color:#10172A}
.dark .tag{color:#F7F6F2}
.foot{position:absolute;left:96px;right:96px;bottom:24px;font-size:20px;color:#8A90A0;display:flex;justify-content:space-between}
.pill{align-self:flex-start;background:#F26B2B;color:#10172A;font-weight:650;border-radius:999px;padding:12px 30px;font-size:26px}
.missing{color:#c00;font-family:monospace;font-size:20px}
.flow{display:flex;align-items:center;gap:14px;flex-wrap:nowrap}
.flow .b{background:#FFFFFF;border:2px solid #9DC8F7;border-radius:14px;padding:16px 18px;font-size:23px;text-align:center;line-height:1.25}
.flow .b.h{border-color:#F26B2B;background:#FFF4EE}
.flow .a{font-size:34px;color:#8A90A0}
.mgrid{display:grid;grid-template-columns:1fr 1fr;grid-auto-rows:1fr;gap:20px 28px;flex:1;min-height:0}
.mcard{background:#FFFFFF;border:2px solid #E3E0D6;border-radius:14px;padding:18px 26px;display:flex;flex-direction:column;justify-content:center;gap:8px}
.mcard h3{font-size:22px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:#B4440E;margin:0}
.mcard .eq{font-family:'Cambria Math',Cambria,Georgia,serif;font-size:27px;line-height:1.55;color:#10172A}
"""

RUBRIC = {'low': 'none or light strings<br>rubric 0–1', 'medium': 'moderate strings<br>rubric 2', 'high': 'severe strings or webbing<br>rubric 3'}


def pick_frames(idx, exclude=()):
    """One representative later-layer frame per class: camera gap reading at 0 (low), the class median (medium),
    the class upper quartile (high). `exclude` skips prints already shown."""
    idx = idx[idx.upper_half & idx.camera_reading.notna() & idx.progress.between(.8, .95) & ~idx.run_id.isin(list(exclude))]
    out = []
    for c in K.CLASSES:
        d = idx[idx.stringing_class == c]
        target = {'low': 0.0, 'medium': d.camera_reading.median(), 'high': d.camera_reading.quantile(.75)}[c]
        out.append((c, d.iloc[(d.camera_reading - target).abs().argsort().iloc[0]]))
    return out


# HTML for a row or list of layer photos chosen as examples.
def frames_html(picks, layout='row'):
    src = lambda r: T.data_uri(K.DATA / '02_Images' / r.file)
    if layout == 'list':
        return '<div class="flist">' + ''.join(
            f'<div><img src="{src(r)}" alt="{c} stringing frame"><div><p class="tag">{c}</p><p class="desc">{RUBRIC[c]}</p></div></div>'
            for c, r in picks) + '</div>'
    cls = 'vframes' if layout == 'column' else 'frames'
    return f'<div class="{cls}">' + ''.join(f'<div><img src="{src(r)}" alt="{c} stringing frame"><p class="tag">{c}</p></div>'
                                           for c, r in picks) + '</div>'


# Build every slide's HTML and its speaker notes from the result files.
def build():
    cnn, dqn, q, nov, cmp_ = (jload(p) for p in ['cnn/summary.json', 'dqn/summary.json', 'qlearning/summary.json',
                                                  'novel/summary.json', 'comparison/summary.json'])
    cv, sm, tl = cload('cnn/cv_summary.csv'), cload('cnn/settings_models.csv'), cload('cnn/detection_timeline.csv')
    sug, win = cload('cnn/suggestions_per_nozzle.csv'), cload('cnn/suggested_windows.csv')

    # ---------------- dataset facts (counted from 01_Data) and design constants (code)
    runs = K.load_runs()
    rec = K.load_recipes(runs)
    idx = K.load_frames(runs)
    n_runs, n_rec, n_frames = len(runs), len(rec), len(idx)
    noz = sorted(float(v) for v in rec[K.NOZZLE].unique())
    per_class = runs.y.value_counts().reindex(range(len(K.CLASSES)), fill_value=0).tolist()
    with Image.open(K.DATA / '02_Images' / idx.file.iloc[0]) as im:
        img_w, img_h = im.size
    core_src = (K.CODE / 'cnn_core.py').read_text(encoding='utf-8')
    m = re.search(r'^AUX_WEIGHT\s*=\s*([0-9.]+)', core_src, re.M)
    lam = f'{float(m.group(1)):g}' if m else '—'
    paper_acc = quoted_paper_acc()
    # background claims on slide 2 that this data set cannot confirm: one print geometry, nozzle trend
    n_geom = runs.run_id.astype(str).str.split('_').str[2].nunique()
    low_by_noz = rec.groupby(K.NOZZLE).measured_class.apply(lambda s: float((s == 0).mean())).sort_index()
    if low_by_noz.is_monotonic_decreasing and low_by_noz.nunique() > 1:
        noz_txt = 'larger nozzles went with more stringing in this data'
    elif low_by_noz.is_monotonic_increasing and low_by_noz.nunique() > 1:
        noz_txt = 'larger nozzles went with less stringing in this data'
    else:
        noz_txt = 'nozzle size showed no simple trend in this data'
    travel_txt = 'travel was not varied here (one print geometry)' if n_geom == 1 else 'travel was not varied on purpose here'

    # ---------------- Method 1
    def cvv(model, level, col, prot='grouped'):
        s = cv[(cv.protocol == prot) & (cv.level == level) & (cv.model == model)] if len(cv) else cv
        return float(s[col].iloc[0]) if len(s) else np.nan

    # Print-level accuracy of a model from the layers printed so far, at a given print progress.
    def tlv(model, prog):
        s = tl[(tl.model == model) & (np.isclose(tl.progress, prog))] if len(tl) else tl
        return float(s.run_accuracy_causal.iloc[0]) if len(s) else np.nan

    sn_acc, sn_rand = cvv('stringnet', 'frame', 'accuracy_mean'), cvv('stringnet', 'frame', 'accuracy_mean', 'random')
    tiny_acc, ens_acc = cvv('tinycnn', 'frame', 'accuracy_mean'), cvv('stringnet_ensemble', 'frame', 'accuracy_mean')
    half_sn, half_tiny = tlv('stringnet', .5), tlv('tinycnn', .5)
    folds = cvv('stringnet', 'frame', 'folds')
    n_rep = int(round(folds / K.N_FOLDS)) if not np.isnan(folds) else 1
    cv_txt = f'{n_rep} × {K.N_FOLDS} folds' if n_rep > 1 else f'{K.N_FOLDS} folds'
    n_test_folds = f'{int(folds)}' if not np.isnan(folds) else '—'

    # StringNet minus another model, paired over the same test folds (frame accuracy on the later-half photos)
    cvf = cload('cnn/cv_fold_metrics.csv')

    # Mean and SD over folds of StringNet's frame-accuracy difference to another model.
    def paired(other):
        if not len(cvf):
            return np.nan, np.nan
        d = cvf[(cvf.protocol == 'grouped') & (cvf.level == 'frame')].pivot_table(
            index=['repeat', 'fold'], columns='model', values='accuracy')
        if 'stringnet' not in d or other not in d:
            return np.nan, np.nan
        x = (d['stringnet'] - d[other]).dropna()
        return float(x.mean()), float(x.std(ddof=1))

    # Format a paired difference in percentage points.
    def pts(md):
        mean_, sd_ = md
        if np.isnan(mean_):
            return '—'
        return nw(f'{100 * mean_:+.0f} ± {100 * sd_:.0f}'.replace('-', '−') + ' points')

    d_tiny, d_ens = paired('tinycnn'), paired('stringnet_ensemble')
    valid_d = [(mm_, sd_) for mm_, sd_ in (d_tiny, d_ens) if not np.isnan(mm_)]
    within_sd = bool(valid_d) and all(abs(mm_) <= sd_ for mm_, sd_ in valid_d)

    # print-level accuracy over the print: from which share of the print on does StringNet lead every other CNN?
    lead_p = np.nan
    if len(tl):
        wt = tl.pivot(index='progress', columns='model', values='run_accuracy_causal').sort_index()
        rivals = [c for c in wt.columns if c != 'stringnet']
        if 'stringnet' in wt and rivals:
            ahead = wt['stringnet'] > wt[rivals].max(axis=1)
            for prog in ahead.index[::-1]:
                if not ahead[prog]:
                    break
                lead_p = float(prog)
    lead_txt = f'from about {f(lead_p, "pct")} of the print onward'
    params = cnn.get('parameters', {})
    wm = sm[sm.model == cnn.get('world_model')] if len(sm) else sm
    wm_mae = float(wm.mae_vs_measured.iloc[0]) if len(wm) else np.nan
    wm_label = cnn.get('world_model_label', 'settings model')
    w4 = win[np.isclose(win.nozzle_mm, .4)].iloc[0] if len(win) and np.isclose(win.nozzle_mm, .4).any() else None
    if w4 is not None:
        w_speed = nw(f'{w4.speed_min:.0f}–{w4.speed_max:.0f} mm/s')
        w_dist = nw(f'{w4.distance_min:.1f}–{w4.distance_max:.1f} mm')
        w_temp = nw(f'{w4.temperature_min:.0f}–{w4.temperature_max:.0f} °C')
        window_txt = (f'CNN-low window for the 0.4 mm nozzle: speed <b>{w_speed}</b>, distance <b>{w_dist}</b>, temperature <b>{w_temp}</b> '
                      f'({w4.measured_low_share_inside:.0%} of these setting combinations really printed low).')
        advice_window = f' ({nw("0.4 mm")}: {w_speed}, {w_dist}, {w_temp})'
    else:
        window_txt = advice_window = ''

    # ---------------- comparison (all methods, campaigns from every start recipe)
    methods = {mm['key']: mm for mm in cmp_.get('methods', [])}
    base = cmp_.get('baselines', {})
    mrow = lambda k, c: methods.get(k, {}).get(c, np.nan)
    core = [k for k in ['cnn', 'dqn', 'qlearning'] if k in methods]     # VISOR is future work, not a result here
    succ_all = [mrow(k, 'campaign_success') for k in core]
    mat_others = [mrow(k, 'campaign_material') for k in core]
    visor_mat = mrow('novel', 'campaign_material')
    no_tune = base.get('No tuning (start recipe)', {}).get('success', np.nan)
    rand_succ = base.get('Random tuning moves', {}).get('success', np.nan)
    v1_succ = mrow('qlearning_v1', 'campaign_success')
    opt_succ = base.get('Optimal plan on CNN world (DP)', {}).get('success', np.nan)
    plan_succ = [mrow(k, 'campaign_success') for k in ['dqn', 'qlearning'] if k in methods]
    # the prediction MAEs are scored on different sets: recipes (Method 1, VISOR) vs (recipe, move) pairs (DQN, Q-table)
    n_rec_pred = f(get(nov, 'prediction.n_pairs', n_rec), 'int')
    n_pair_pred = f(get(dqn, 'prediction.n_pairs', get(q, 'prediction.n_pairs')), 'int')
    pred_sets = (f'CNN + settings on the {n_rec_pred} setting combinations, the DQN and Q-learning on {n_pair_pred} next-print '
                 f'(combination–move) pairs')

    # ---------------- Method 2, Method 3, VISOR
    dq_tr, dq_cfg = dqn.get('training', {}), dqn.get('config', {})
    dq_eps = dq_tr.get('episodes', np.nan)
    dq_dev = {'cpu': 'the CPU', 'cuda': 'the GPU'}.get(str(dq_tr.get('device', '')).lower(), str(dq_tr.get('device', '')))
    dq_train = (f'{f(dq_eps, "int")} episodes × {dq_tr.get("seeds", "—")} seeds, {dq_tr.get("seconds", np.nan) / 60:.1f} min on {dq_dev}'
                if dq_tr else '')
    qv1, qco = get(q, 'configs.v1', {}), get(q, 'configs.corrected', {})
    qx = lambda c, p: mean_of(get(c, p))
    sprt, abl = nov.get('sprt', {}), nov.get('ablations', {})
    every_txt = 'every' if sprt.get('share_printed_to_end', 1) == 0 else 'most'    # the SPRT stops accepted prints early too

    slides, notes = [], []

    # Append one slide (with footer and page number) and its speaker notes.
    def add(html_, note, dark=False):
        n = len(slides) + 1
        ft = f'<div class="foot"><span>Seeing and Steering Stringing · ENGR_O 501</span><span>{n}</span></div>'
        slides.append(f'<section class="slide{" dark" if dark else ""}">{html_}{ft}</section>')
        notes.append(' '.join(note.split()))

    # Slide heading: small eyebrow line and title.
    def head(eyebrow, title):
        return f'<p class="eyebrow">{eyebrow}</p><h2>{title}</h2>'

    title_frames = pick_frames(idx)
    wm_spoken = wm_label if wm_label.split()[0] in ('Gaussian',) else wm_label[:1].lower() + wm_label[1:]

    # 1 title
    add(f"""<div class="row" style="align-items:center;gap:64px"><div class="col" style="flex:1;gap:30px">
<p class="eyebrow">ENGR_O 501 · Deep and Reinforcement Learning · Project brief</p>
<h1>Seeing and Steering Stringing</h1>
<p class="lead">A CNN that sees stringing in layer photos, and deep RL (Double DQN) and <span class="nw">Q-learning</span> that choose retraction settings,
plus a plan for what comes next.</p>
<p class="lead" style="color:#F7F6F2;font-weight:650">Jaswanthi Vijayakumar · {PITCH_DATE}</p></div>
<div class="col">{frames_html(title_frames, 'column')}</div></div>""",
        f"""Hi everyone, I'm Jaswanthi. My project is about stringing in 3D printing. In the next five minutes I'll show three ways to
        predict and fix it: a CNN, deep reinforcement learning with a Double DQN, and Q-learning, and at the end a plan for what comes
        next.""", dark=True)

    # 2 what is stringing
    add(f"""{head('The problem', 'What is stringing?')}
<div class="row" style="gap:56px;align-items:stretch"><div class="col" style="flex:1;gap:26px;justify-content:space-between">
<p class="lead" style="font-size:40px">When the nozzle <b>travels</b> between the two towers, molten plastic keeps <b>oozing</b> and is pulled into thin hairs
(<b>strings</b>) or whole webs. It ruins the surface finish and costs reprints.</p>
<div class="card lg"><h3>Why it happens <span class="muted" style="font-weight:400">(general background)</span></h3><ul>
<li>Too little or too slow <b>retraction</b> (pulling the filament back before a travel)</li>
<li>Too hot a <b>nozzle</b>: runnier plastic oozes more</li>
<li>Long travels and large nozzles are often blamed too, but {travel_txt} and {noz_txt}</li></ul></div>
<div class="card accent lg"><p><b>Usual fix today:</b> change a setting, print again, look. Trial and error.</p>
<p><b>This project:</b> a camera model grades every layer, and learning agents choose the next retraction settings.</p></div></div>
<div class="col" style="flex:0 0 auto">{frames_html(title_frames, 'list')}</div></div>""",
        """So, what is stringing? When the nozzle travels from one tower to the other, melted plastic keeps oozing out and gets pulled
        into thin hairs, or even whole webs. Here you can see low, medium and high. Retraction and nozzle temperature are the usual
        suspects, and today people tune them by trial and error: change a setting, print again, and look.""")

    # 3 data
    add(f"""{head('Data and questions', f'{n_runs} prints, {n_rec} setting combinations, {n_frames:,} photos')}
<div class="col" style="flex:1;gap:26px;justify-content:space-between">
<div class="tiles lg">
<div class="tile"><p class="big">{n_runs}</p><p>twin-tower prints of <b>{n_rec}</b> slicer setting combinations, {len(noz)} nozzle sizes ({noz[0]:.1f}–{noz[-1]:.1f} mm)</p></div>
<div class="tile"><p class="big">{n_frames:,}</p><p>layer photos, each labelled with its print’s class: <b>{per_class[0]}</b> low, <b>{per_class[1]}</b> medium, <b>{per_class[2]}</b> high prints</p></div>
<div class="tile"><p class="big">{len(K.SETTINGS)}</p><p>settings per combination: <b>retraction speed</b>, <b>retraction distance</b>, <b>nozzle temperature</b></p></div></div>
<div class="row" style="flex:0 0 auto;gap:28px;align-items:stretch">
<div class="card lg" style="flex:1"><h3>1 · Predict</h3><p>Can a CNN grade stringing from layer photos, and can a model predict it from the three settings?</p></div>
<div class="card lg" style="flex:1"><h3>2 · Suggest</h3><p>Can a learner find low-stringing settings within a few test prints?</p></div></div>
<div class="card accent lg"><h3>How everything is tested</h3><ul>
<li>Only on <b>setting combinations the model never saw</b>: cross-validation held out by combination ({cv_txt})</li>
<li>Tuning <b>campaigns from all {n_rec} start combinations</b>, with the same rules and the same CNN for every method</li>
<li>Tuners learn only from the CNN’s verdicts; the <b>measured labels are used only for scoring</b></li></ul></div></div>""",
        f"""My data set has {n_runs} prints from {n_rec} slicer setting combinations, more than {n_frames // 1000} thousand layer photos, and
        the three settings for every combination. I ask two questions: can we predict stringing, and can a model suggest better settings? Everything is
        tested on setting combinations the model never saw, and every suggestion is scored on how that combination really printed.""")

    # 4 method 1: how
    add(f"""{head('Method 1 · CNN', 'StringNet: a CNN that grades stringing')}
<div class="flow"><div class="b">Layer photo<br>{img_w} × {img_h} px</div><div class="a">→</div><div class="b">ResNet-18<br>(ImageNet)</div><div class="a">→</div>
<div class="b">average ‖ max<br>pooling</div><div class="a">→</div><div class="b h">ordinal head<br>low &lt; medium &lt; high</div>
<div class="b h">coverage head<br>camera gap reading</div></div>
<div class="row"><div class="col" style="flex:1;gap:22px">
<div class="math">P(<i>y</i> &gt; <i>k</i> | <i>x</i>) = σ(<i>g</i>(<i>x</i>) + <i>b<sub>k</sub></i>), &nbsp; <i>b</i><sub>2</sub> = <i>b</i><sub>1</sub> − softplus(<i>δ</i>)<br>
ℒ = Σ<sub><i>k</i></sub> <i>w<sub>y</sub></i> BCE(σ<sub><i>k</i></sub>, 𝟙[<i>y</i>&gt;<i>k</i>]) + λ BCE(<i>ĉ</i>(<i>x</i>), <i>c</i>), λ = {lam}</div>
<ul><li><b>Ordinal (CORAL) head</b>: one severity score and two ordered thresholds, because severity is ordered, not three unrelated labels</li>
<li><b>Coverage head</b>: also learns the camera’s “share of the gap holding strings”, free extra supervision</li>
<li>Average + max pooling keeps thin, sparse strings</li>
<li>{human(params.get('stringnet'))} parameters, trained on the GPU and tested with cross-validation held out by setting combination ({cv_txt})</li></ul></div>
<div class="col" style="flex:0 0 auto">{fig('cnn/fig_gradcam.png', 840, 670)}</div></div>""",
        """Method one is a CNN I call StringNet. A ResNet-18, pretrained on ImageNet, looks at each layer photo, and average plus max
        pooling helps it keep the thin strings. It has two heads: an ordinal head, because low, medium and high are ordered, and a
        coverage head that also learns the camera's reading of how much of the gap holds strings. The heat maps show where it looks.""")

    # 5 method 1: results
    add(f"""{head('Method 1 · results on setting combinations never seen in training', 'It predicts stringing on unseen settings')}
<div class="tiles4">
<div class="tile"><p class="big">{f(sn_acc, 'pct')}</p><p>of later-half layer photos graded right (v1 TinyCNN {f(tiny_acc, 'pct')}; {nw('two-StringNet')} ensemble {f(ens_acc, 'pct')})</p></div>
<div class="tile"><p class="big">{f(sn_rand, 'pct')}</p><p>what a random photo split would claim: leakage, not skill</p></div>
<div class="tile"><p class="big">{f(half_sn, 'pct')}</p><p>of prints already called correctly at the half-way layer (TinyCNN {f(half_tiny, 'pct')})</p></div>
<div class="tile"><p class="big">r = {f(cnn.get('coverage_r'))}</p><p>coverage head vs the camera’s measured gap reading</p></div></div>
<p class="note">Photo accuracy is scored on the later-half layer photos of each print. Paired over the {n_test_folds} test folds (mean ± SD),
StringNet minus TinyCNN is {pts(d_tiny)} and StringNet minus the ensemble {pts(d_ens)}{': within about one SD' if within_sd else ''}.
Whole prints: StringNet leads the other CNNs only {lead_txt} (left chart).</p>
<div class="fig">{fig('cnn/fig_timeline.png', BODY_W, 455)}</div>""",
        f"""On setting combinations it never saw, StringNet grades {f(sn_acc, 'pct')} of later-half layer photos correctly, against {f(tiny_acc, 'pct')}
        for my first small CNN{', a gap within one standard deviation over the folds' if within_sd else ''}. A random photo split would claim
        {f(sn_rand, 'pct')}, but that is leakage: photos of one print land in both training and testing. From about
        {f(lead_p, 'pct')} of the print onward it leads the other CNNs, and by the half-way layer it calls {f(half_sn, 'pct')} of prints
        correctly, while the print is still running.""")

    # 6 method 1: suggestions
    rows = ''
    s4 = sug[np.isclose(sug.nozzle_mm, .4)] if len(sug) else sug
    for i, (_, r) in enumerate(s4.iterrows(), 1):
        rows += (f'<tr><td>#{i}</td><td class="n">{r.speed:.1f}</td><td class="n">{r.distance:.2f}</td><td class="n">{r.temperature:.1f}</td>'
                 f'<td class="n">{r.predicted_stringing_0to3:.2f}</td><td class="n">{r.measured_label:.0f}</td></tr>')
    add(f"""{head('Method 1 · suggestions', 'From photos to settings: what to try')}
<div class="fig" style="flex:0 0 auto">{fig('cnn/fig_settings_response.png', BODY_W, 470)}</div>
<div class="row"><div class="col" style="flex:1"><p style="font-size:26px">A settings model ({T.esc(wm_label)}) learns <b>stringing = f(speed, distance, temperature, nozzle)</b>
from the CNN’s verdicts only, with no human labels, and predicts unseen setting combinations with MAE <b>{f(wm_mae)}</b> (0–3 scale).</p>
<p style="font-size:26px">{window_txt}</p></div>
<div class="col" style="flex:1"><table><tr><th>Top 3, 0.4 mm</th><th class="n">speed mm/s</th><th class="n">dist. mm</th><th class="n">temp °C</th><th class="n">predicted</th><th class="n">measured</th></tr>{rows}</table>
<p class="note">Longer, faster retraction and a cooler nozzle went with less stringing, but the settings moved together in the data:
a direction, not a single-setting law.</p></div></div>""",
        f"""To turn photos into advice, a {wm_spoken} learns how the CNN's verdict changes with speed, distance and temperature.
        It never sees a human label, yet it predicts unseen setting combinations with an average error of {f(wm_mae)} on the zero-to-three scale.
        With the 0.4 millimetre nozzle, longer, faster retraction and a lower temperature went with less stringing, but these settings
        changed together, so that's a direction, not a law.""")

    # 7 Method 2: deep RL
    add(f"""{head('Method 2 · deep reinforcement learning', f'Double DQN learns a {K.H}-print tuning plan')}
<div class="row"><div class="col" style="flex:1;gap:22px;align-self:stretch;justify-content:space-between">
<div class="math sm"><i>r</i> = −stringing(next print)/3 · γ = {K.GAMMA:g} · {K.H} moves<br>
<i>y</i> = <i>r</i> + γ <i>Q</i><sub>target</sub>(<i>s′</i>, argmax<sub><i>a′</i></sub> <i>Q</i><sub>online</sub>(<i>s′</i>, <i>a′</i>))<br>
ℒ = Huber(<i>Q</i><sub>online</sub>(<i>s</i>, <i>a</i>) − <i>y</i>)</div>
<ul><li><b>State</b>: the three settings, nozzle and moves left · <b>Action</b>: stay, or raise / lower one setting</li>
<li>Q-network {dq_cfg.get('hidden', '—')}–{dq_cfg.get('hidden', '—')} MLP with replay buffer and target network, trained in a simulator built from the CNN’s verdicts ({dq_train})</li>
<li>Its Q-values also forecast the next print: stringing ≈ −3·<i>Q</i> with one move left</li></ul>
<div class="kpis">{kpi(f(mrow('dqn', 'campaign_success'), 'pct'), 'of campaigns end on measured-low settings')}{kpi(f(mrow('dqn', 'campaign_measured_final')), 'measured label of the recommended settings (0–3)')}{kpi(f(mrow('dqn', 'prediction_mae')), f'next-print forecast error (MAE, {n_pair_pred} combination–move pairs)')}</div></div>
<div class="col" style="flex:0 0 auto">{stack(['dqn/fig_dqn_learning.png', 'dqn/fig_dqn_sample_efficiency.png'], 900)}</div></div>""",
        f"""Method two is deep reinforcement learning. The agent sees the current settings and how many test prints are left, and each move
        raises or lowers one setting. A Double DQN learns in a simulator built from the CNN's verdicts, and the plots show it closing the
        gap to the optimal plan as training goes on. In closed-loop campaigns it ends on a measured-low setting combination
        {f(mrow('dqn', 'campaign_success'), 'pct')} of the time.""")

    # 8 Method 3: Q-learning
    qrow = lambda name, c, hl: (f'<tr{" class=hl" if hl else ""}><td class="nw">{name}</td><td class="n">{f(c.get("episodes", np.nan), "int")}</td>'
                                f'<td class="n">{c.get("alpha", "—")}</td><td class="n">{f(qx(c, "coverage.never_updated"), "pct")}</td>'
                                f'<td class="n">{f(qx(c, "plan.return_gap"), "f3")}</td><td class="n">{f(qx(c, "campaign.success"), "pct")}</td></tr>')
    add(f"""{head('Method 3 · Q-learning', 'Tabular Q-learning: the same task, one table')}
<div class="row"><div class="col" style="flex:1;gap:22px;align-self:stretch;justify-content:space-between">
<div class="math sm"><i>Q</i>(<i>s</i>,<i>a</i>) ← <i>Q</i>(<i>s</i>,<i>a</i>) + α [ <i>r</i> + γ max<sub><i>a′</i></sub> <i>Q</i>(<i>s′</i>,<i>a′</i>) − <i>Q</i>(<i>s</i>,<i>a</i>) ]<br>
table {K.H} × {n_rec} × {len(K.ACTIONS)} (moves left × combination × move) · ε-greedy</div>
<table><tr><th>Q-learning</th><th class="n">episodes</th><th class="n">α</th><th class="n">never<br>updated</th><th class="n">gap to<br>optimum</th><th class="n">success</th></tr>
{qrow('v1 schedule, re-run', qv1, False)}{qrow('corrected', qco, True)}{qrow('Double Q-learning', get(q, 'configs.double', {}), False) if get(q, 'configs.double') else ''}</table>
<p style="font-size:25px">The v1 training schedule, re-run here on this {len(K.ACTIONS)}-move task, is <b class="nw">under-trained</b>: moves it never tried
kept <i>Q</i> = 0, which reads as “no stringing”, so they looked best. More episodes and a larger α fix it.</p>
<div class="kpis">{kpi(f(mrow('qlearning', 'campaign_success'), 'pct'), 'of campaigns end on measured-low settings')}{kpi(f(mrow('qlearning', 'campaign_measured_final')), 'measured label of the recommended settings (0–3)')}{kpi(f(mrow('qlearning', 'prediction_mae')), f'next-print forecast error (MAE, {n_pair_pred} combination–move pairs)')}</div></div>
<div class="col" style="flex:0 0 auto">{stack(['qlearning/fig_q_learning_curve.png', 'qlearning/fig_q_sample_efficiency.png'], 900)}</div></div>""",
        f"""Method three is plain tabular Q-learning: one number per setting combination, move and prints left. Re-run here, the v1 schedule is
        under-trained: with only {f(qv1.get('episodes', np.nan), 'int')} episodes, {f(qx(qv1, 'coverage.never_updated'), 'pct')} of the table
        was never updated, and those zeros looked like the best moves. With {f(qco.get('episodes', np.nan), 'int')} episodes and a larger
        learning rate, that drops to {f(qx(qco, 'coverage.never_updated'), 'pct')} and campaign success goes from
        {f(qx(qv1, 'campaign.success'), 'pct')} to {f(qx(qco, 'campaign.success'), 'pct')}.""")

    # 9 comparison (the three methods and the references; VISOR is shown only as future work on slide 12)
    short = {'No tuning (start recipe)': 'No tuning (start settings)', 'Random tuning moves': 'Random tuning moves',
             'Optimal plan on CNN world (DP)': 'Optimal plan, CNN world', 'Oracle optimum (measured labels)': 'Oracle (knows the labels)'}
    trs = ''
    for k in core:
        mm = methods[k]
        trs += (f'<tr><td>{T.esc(mm.get("short", k))}</td><td class="n">{f(mm.get("prediction_mae"))}</td>'
                f'<td class="n">{f(mm.get("campaign_success"), "pct")}</td><td class="n">{f(mm.get("campaign_measured_final"))}</td>'
                f'<td class="n">{f(mm.get("campaign_prints"))}</td><td class="n">{f(mm.get("campaign_material"))}</td></tr>')
    for k, label in short.items():
        if k in base:
            b = base[k]
            trs += (f'<tr class="ref"><td>{T.esc(label)}</td><td class="n">—</td><td class="n">{f(b.get("success"), "pct")}</td>'
                    f'<td class="n">{f(b.get("measured_final"))}</td><td class="n">{f(b.get("prints"))}</td><td class="n">{f(b.get("material"))}</td></tr>')
    add(f"""{head('Step-by-step comparison', 'Same data, same camera model, same real prints')}
<div class="row"><div class="col" style="flex:1;gap:20px">
<table><tr><th>Method</th><th class="n">prediction<br>error</th><th class="n">success</th><th class="n">measured<br>label</th><th class="n">prints</th><th class="n">filament</th></tr>{trs}</table>
<p class="note">Prediction error = MAE vs the measured label (0–3), not like-for-like: {pred_sets}. Success = the campaign ends on a
measured-low setting combination (rubric 0–1; all {n_rec} starts). Filament = full-print equivalents. Grey rows are references.</p>
<div class="card accent"><p><b>Similar success, similar cost.</b> The three methods end low in {nw(span(succ_all, 'pct'))} of campaigns,
close to the optimal plan on the CNN world ({f(opt_succ, 'pct')}), against {f(no_tune, 'pct')} with no tuning, {f(rand_succ, 'pct')} with random
moves and {f(v1_succ, 'pct')} for the v1 Q-learning schedule, re-run. Each needs {nw(span(mat_others))} prints of filament per campaign.</p></div></div>
<div class="col" style="flex:0 0 auto">{stack([f'{CMP}/fig_compare_tradeoff.png', f'{CMP}/fig_compare_outcome.png'], 860)}</div></div>""",
        f"""Here is the step-by-step comparison on the same real prints. The three methods end on a measured-low setting combination in
        {span(succ_all, 'pct', ' to ')} of campaigns, close to the optimal plan's {f(opt_succ, 'pct')}, against {f(no_tune, 'pct')} with no
        tuning and {f(rand_succ, 'pct')} with random moves. They also cost about the same: {span(mat_others, to=' to ')} prints' worth of
        filament per campaign, because every test print runs to the end.""")

    # 10 improvements
    qsched = lambda c: f'{f(c.get("episodes", np.nan), "int")} episodes, α = {c.get("alpha", "—")}'
    qres = lambda c: (f'{f(qx(c, "coverage.never_updated"), "pct")} of the table never updated, '
                      f'success {f(qx(c, "campaign.success"), "pct")}')
    improv = [
        ('Evaluation', f'random photo split, the protocol of the IJPEM paper [1]: StringNet would score {f(sn_rand, "pct")}',
         f'cross-validation held out by setting combination ({cv_txt}): an honest {f(sn_acc, "pct")} of later-half photos'),
        ('CNN', f'TinyCNN, {human(params.get("tinycnn"))} parameters: {f(tiny_acc, "pct")} of later-half photos, {f(half_tiny, "pct")} of prints at half-way',
         f'StringNet, ordinal + coverage heads: {f(sn_acc, "pct")} of later-half photos ({pts(d_tiny)} over folds), '
         f'{nw(f(half_sn, "pct") + " at half-way")}'),
        ('Suggestions', 'settings model fitted to human labels',
         f'settings model fitted to the CNN’s verdicts only (MAE {f(wm_mae)} on unseen setting combinations)'),
        ('Q-learning', f'v1 schedule ({qsched(qv1)}) re-run here: {qres(qv1)}', f'{qsched(qco)}: {qres(qco)}'),
        ('RL moves', 'jump to a nearby setting combination (got stuck in one cluster)', 'raise or lower one setting per print: real tuning moves')]
    trs = ''.join(f'<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td></tr>' for a, b, c in improv)
    add(f"""{head('How it was improved', 'From the first class version to this one')}
<table class="lg"><tr><th style="width:15%">Step</th><th style="width:41%">Before (first version)</th><th>After (this version)</th></tr>{trs}</table>
<p class="note">Every “Before” number is measured here: the v1 TinyCNN and the v1 Q-learning schedule re-run on this project’s data, folds and
tuning task. [1] {REF1}; it reported {f(paper_acc, 'pct')} with a random photo split (quoted, not computed here).</p>""",
        f"""Compared with my first version: testing is now honest, on held-out setting combinations. The CNN now calls {f(half_sn, 'pct')} of
        prints by the half-way layer, against {f(half_tiny, 'pct')} for the re-tested v1 TinyCNN. The settings model learns from the CNN
        alone, Q-learning is trained properly, and the moves are real tuning moves.""")

    # 11 take-aways
    add(f"""{head('Take-aways', 'What to do about stringing')}
<div class="col" style="flex:1;gap:28px">
<div class="tiles lg">
<div class="tile"><p class="big">{f(sn_acc, 'pct')}</p><p>of later-half layer photos graded right on unseen setting combinations</p></div>
<div class="tile"><p class="big">{f(half_sn, 'pct')}</p><p>of prints called correctly by the half-way layer, while still printing</p></div>
<div class="tile"><p class="big">{f(mrow('dqn', 'campaign_success'), 'pct')}</p><p>of Double DQN campaigns end low; the optimal plan on the CNN world: {f(opt_succ, 'pct')}</p></div></div>
<div class="row" style="flex:0 0 auto;align-items:stretch"><div class="card lg" style="flex:1.6"><h3>What the data suggest</h3><ul>
<li><b>Longer, faster retraction</b> and a <b>cooler nozzle</b> went with less stringing{advice_window}: a direction, as the settings moved together</li>
<li>The <b>CNN calls most prints by half-way</b>, so a test print can be judged before it ends</li>
<li><b>Properly trained RL ≈ the optimal plan</b> in the simulator: DQN {f(mrow('dqn', 'campaign_success'), 'pct')}, {nw('Q-learning ' + f(mrow('qlearning', 'campaign_success'), 'pct'))} vs {f(opt_succ, 'pct')} (v1 schedule {f(v1_succ, 'pct')})</li>
<li>The <b>DQN generalises across similar settings</b>: next-print forecast error {f(mrow('dqn', 'prediction_mae'))} vs
{f(mrow('qlearning', 'prediction_mae'))} for the Q-table</li></ul></div>
<div class="card lg" style="flex:1"><h3>Next</h3><ul>
<li>A factorial experiment that varies speed, distance and temperature <b>independently</b></li>
<li>New materials (PETG, ABS) and geometries</li>
<li>Close the loop: <b>VISOR</b> (next slide)</li></ul></div></div></div>""",
        f"""Four take-aways. Longer, faster retraction and a cooler nozzle went with less stringing, as a direction. The CNN calls
        {f(half_sn, 'pct')} of prints correctly by the half-way layer, so a test print can be judged early. Properly trained reinforcement
        learning matches the optimal plan in the simulator: the DQN ends low in {f(mrow('dqn', 'campaign_success'), 'pct')} of campaigns,
        the optimal plan in {f(opt_succ, 'pct')}. And the DQN generalises across similar settings, so it forecasts the next print better
        than the Q-table.""", dark=True)

    # 12 future improvement: VISOR (a plan; its numbers are preliminary, simulation only)
    add(f"""{head('Future improvement', 'VISOR: watch every test print, stop it early, re-plan')}
<div class="row"><div class="col" style="flex:1;gap:22px;align-self:stretch;justify-content:space-between">
<ol><li><b>Watch</b> every test print layer by layer through the CNN</li>
<li><b>Stop it early</b> with a sequential probability ratio test (SPRT), abort or accept, once the evidence is clear</li>
<li>Start from a <b>physics-informed prior</b>: stringing only falls with retraction, only rises with temperature</li>
<li><b>Update the belief</b> after every print (Gaussian process) and <b>re-plan</b> the remaining moves</li>
<li>Then run it <b>live on the printer</b>: camera → CNN → <span class="nw">next G-code</span></li></ol>
<div class="card accent"><p><b>Preliminary, simulation only</b> (numbers below): replayed offline on the recorded layer photos of the {n_runs} prints; not yet run on the printer.</p></div>
<div class="kpis">{kpi(f(sprt.get('mean_fraction_printed'), 'pct'), 'of each test print printed, on average')}{kpi(f(visor_mat), f'prints of filament per campaign (the three methods: {nw(span(mat_others))})')}{kpi(f(mrow('novel', 'campaign_success'), 'pct'), f'of campaigns end low (the three methods: {nw(span(succ_all, "pct"))})')}</div></div>
<div class="col" style="flex:0 0 auto">{stack(['novel/fig_visor_sprt_traces.png', 'novel/fig_visor_stop_progress.png'], 860)}</div></div>""",
        f"""Finally, what I want to build next: VISOR. It would watch every test print through the CNN and stop it early with a sequential
        probability ratio test once the evidence is clear. It starts from a physics-informed prior, updates its belief after every print
        with a Gaussian process, and re-plans the remaining moves. In a preliminary simulation on the recorded prints, it printed about
        {f(sprt.get('mean_fraction_printed'), 'pct')} of each test print and used {f(visor_mat)} prints of filament per campaign instead of
        {span(mat_others, to=' to ')}, at a similar success. Next, I want to run it live on the printer.
        Thank you, I'm happy to take questions.""")

    # ------------------------------------------------ appendix (maths + every remaining graph)
    cl = K.CLASS_LABEL
    add(f"""{head('Appendix A · all equations', 'The maths in one place (last row: future work)')}
<div class="mgrid">
<div class="mcard"><h3>CNN · ordinal (CORAL) head and loss</h3><div class="eq">σ<sub><i>k</i></sub> = σ(<i>g</i>(<i>x</i>) + <i>b<sub>k</sub></i>), &nbsp; <i>k</i> = 1, 2<br>
p(low) = 1 − σ<sub>1</sub>, p(med) = σ<sub>1</sub> − σ<sub>2</sub>, p(high) = σ<sub>2</sub><br>
ℒ = Σ<sub><i>k</i></sub> <i>w<sub>y</sub></i> BCE(σ<sub><i>k</i></sub>, 𝟙[<i>y</i> &gt; <i>k</i>]) + {lam} BCE(<i>ĉ</i>, <i>c</i>)</div></div>
<div class="mcard"><h3>CNN verdict and metrics</h3><div class="eq"><i>s</i> = {cl[0]:g} p(low) + {cl[1]:g} p(med) + {cl[2]:g} p(high) &nbsp; (expected rubric label)<br>
macro F1 = mean of class F1 · MAE = mean |<i>ŝ</i> − label|<br>
QWK = 1 − Σ <i>w<sub>ij</sub>O<sub>ij</sub></i> / Σ <i>w<sub>ij</sub>E<sub>ij</sub></i>, &nbsp; <i>w<sub>ij</sub></i> = (<i>i</i> − <i>j</i>)²/4</div></div>
<div class="mcard"><h3>Tuning problem · dynamic programming</h3><div class="eq"><i>V<sub>h</sub></i>(<i>s</i>) = max<sub><i>a</i></sub> [ −<i>s</i>(<i>s′</i>)/3 + γ <i>V</i><sub><i>h</i>−1</sub>(<i>s′</i>) ], &nbsp; <i>s′</i> = nb(<i>s</i>, <i>a</i>)<br>
γ = {K.GAMMA:g}, &nbsp; <i>h</i> ≤ {K.H} moves left, &nbsp; {len(K.ACTIONS)} moves (stay, ± one setting)<br>
exact optimum on the CNN-built world (reference plan)</div></div>
<div class="mcard"><h3>Q-learning and Double DQN</h3><div class="eq"><i>Q</i> ← <i>Q</i> + α [ <i>r</i> + γ max<sub><i>a′</i></sub> <i>Q</i>(<i>s′</i>, <i>a′</i>) − <i>Q</i> ]<br>
<i>y</i> = <i>r</i> + γ <i>Q</i><sub>tgt</sub>(<i>s′</i>, argmax<sub><i>a′</i></sub> <i>Q</i><sub>onl</sub>(<i>s′</i>, <i>a′</i>))<br>
ℒ = Huber(<i>Q</i><sub>onl</sub>(<i>s</i>, <i>a</i>) − <i>y</i>), &nbsp; next-print forecast = −3 <i>Q</i>(1, <i>s</i>, <i>a</i>)</div></div>
<div class="mcard"><h3>Future work · VISOR SPRT early stop</h3><div class="eq">Λ<sub><i>t</i></sub> = Σ<sub>layers</sub> κ [ log((<i>p</i><sub>m</sub> + <i>p</i><sub>h</sub>)/<i>p</i><sub>l</sub>) − <i>c</i> ]<br>
abort if Λ<sub><i>t</i></sub> ≥ <i>A</i> = log((1 − β)/α), &nbsp; accept if Λ<sub><i>t</i></sub> ≤ <i>B</i> = log(β/(1 − α))<br>
α = {sprt.get('alpha', '—')}, β = {sprt.get('beta', '—')}; κ, <i>c</i> tuned by nested CV on CNN outputs</div></div>
<div class="mcard"><h3>Future work · VISOR prior + GP update</h3><div class="eq">∂<i>s</i>/∂speed ≤ 0, ∂<i>s</i>/∂distance ≤ 0, ∂<i>s</i>/∂temperature ≥ 0<br>
μ = <i>m</i> + <i>k</i>(<i>X</i>, <i>X</i><sub>o</sub>)[<i>K</i> + σ²<i>I</i>]<sup>−1</sup>(<i>y</i><sub>o</sub> − <i>m</i><sub>o</sub>)<br>
<i>k</i>(<i>z</i>, <i>z′</i>) = τ² exp(−‖<i>z</i> − <i>z′</i>‖² / 2ℓ²), then re-plan by DP on μ</div></div></div>""",
        'All equations used: the CNN head and loss, the verdict and metrics, the tuning problem, and Q-learning and Double DQN. The last row is future work: the sequential test and the physics prior with the Gaussian-process update planned for VISOR.')
    cov = lambda c, k: f(qx(c, f'coverage.{k}'), 'pct')
    q_seeds = qco.get('seeds', get(q, 'training.seeds', '—'))
    qtable_card = f"""<div class="col" style="flex:1;gap:24px"><div class="card lg"><h3>How to read the Q-table</h3><ul>
<li>Each cell is the predicted stringing of the next print, −3·<i>Q</i>(1, <i>s</i>, <i>a</i>), for a 0.4 mm setting combination (row) and a move (column),
from the corrected table of seed 0</li>
<li>“same”: no printed setting combination lies in that direction, so the move repeats it</li>
<li>“untried”: never updated in training; the entry still holds 0, which reads as “no stringing”</li></ul></div>
<div class="kpis">{kpi(f"{cov(qv1, 'never_updated')} → {cov(qco, 'never_updated')}", f'of the whole table never updated (v1 schedule re-run → corrected; mean of {q_seeds} seeds)')}
{kpi(f"{cov(qv1, 'never_updated_last_move')} → {cov(qco, 'never_updated_last_move')}", f'of all one-move-left entries never updated (all nozzles, mean of {q_seeds} seeds)')}
{kpi(f"{f(get(q, 'prediction.mae_vs_measured'))} / {f(get(q, 'prediction.mae_vs_measured_tried'))}", f'corrected forecast error (MAE, {n_pair_pred} combination–move pairs): all moves / tried moves only')}</div></div>"""
    note_h = 92          # px taken by a two-line note under an appendix figure grid (gap included)
    for eyebrow, title, layout, note in [
            ('Appendix B · CNN graphs', 'CNN: models, honesty check, confusion',
             grid([['cnn/fig_dl_comparison.png', 'cnn/fig_leakage.png'], ['cnn/fig_confusion.png']], h=BODY_H - note_h)
             + f'<p class="note">Photo-level scores use the later-half layer photos of each print. Dotted line in the split chart: the '
               f'{f(paper_acc, "pct")} that the IJPEM paper [1] reported with a random split, quoted from that paper (every other result number '
               f'in this deck is computed from 03_Results). [1] {REF1}.</p>',
             f'All recognition models under cross-validation held out by setting combination, the random-split leakage check, and out-of-fold confusion matrices. The dotted '
             f'{f(paper_acc, "pct")} line is quoted from the IJPEM paper [1], not computed here.'),
            ('Appendix C · CNN graphs', 'CNN: training, coverage head, example frames',
             grid([['cnn/fig_learning_curves.png'], ['cnn/fig_coverage.png', 'cnn/fig_samples.png']]),
             'Learning curves, the coverage head against the camera reading, and random later-layer frames of each class.'),
            ('Appendix D · predictions', 'Predicting stringing: every model vs the measured labels',
             grid([['cnn/fig_settings_models.png', f'{CMP}/fig_compare_prediction.png'], ['dqn/fig_dqn_prediction.png', 'qlearning/fig_q_prediction.png']],
                  h=BODY_H - note_h)
             + f'<p class="note">Method MAEs are scored on different sets, so they are not directly comparable: {pred_sets}. The settings models '
               f'(top left) are all scored on the same {n_rec_pred} setting combinations.</p>',
             f'How well each settings model predicts stringing on the same {n_rec_pred} setting combinations, the prediction error of every method '
             f'({n_rec_pred} setting combinations for Method 1, {n_pair_pred} combination–move pairs for the DQN and Q-learning, so not directly '
             f'comparable), and the next-print '
             f'forecasts of the DQN and the Q-tables.'),
            ('Appendix E · tuning plans', 'Tuning plans on the settings map',
             grid([['dqn/fig_dqn_policy_map.png', 'qlearning/fig_q_policy_map.png']], h=BODY_H - note_h)
             + f'<p class="note">Each grey line joins a 0.4 mm start setting combination to where its {K.H}-move plan ends; the rings mark where '
               f'the Q-table plans end (ring size grows with the number of starts).</p>',
             f'{K.H}-move plans of the DQN and the Q-tables on the settings map.'),
            ('Appendix F · Q-learning', 'The learned Q-table',
             f'<div class="row" style="gap:44px;align-items:center">{fig("qlearning/fig_q_table_heatmap.png", 540, BODY_H)}{qtable_card}</div>',
             f'The corrected Q-table (seed 0, 0.4 mm setting combinations) read as next-print stringing, with how often entries were never updated over all '
             f'setting combinations and {q_seeds} seeds.'),
            ('Appendix G · comparison', 'The three methods: cost and pipelines',
             grid([[f'{CMP}/fig_compare_cost.png'], [f'{CMP}/fig_compare_pipeline.png']]),
             'Test prints and filament per campaign for the three methods and the references, and how each method turns camera data into settings suggestions.')]:
        add(f'{head(eyebrow, title)}{layout}', note)

    html_ = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Seeing and Steering Stringing — 5-minute brief (VISOR as future work)</title>'
             f'<style>{CSS}</style></head><body>{"".join(slides)}</body></html>')
    return html_, notes


# Write the slides as HTML, then PDF, PNG images, PPTX and the speaker script.
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    html_, notes = build()
    hp = OUT / f'{NAME}.html'
    hp.write_text(html_, encoding='utf-8')
    pdf = OUT / f'{NAME}.pdf'
    ok = T.html_to_pdf(hp, pdf)
    K.log('PDF', 'ok' if ok else 'FAILED', pdf)
    if ok:
        png_dir = OUT / 'slides_png'
        for old in png_dir.glob('slide_*.png'):          # no stale pages from an older, longer deck
            old.unlink()
        pngs = T.pdf_to_pngs(pdf, png_dir, scale=4 / 3)    # 1440 x 810 pt page -> 1920 x 1080 px
        T.pngs_to_pptx(pngs, OUT / f'{NAME}.pptx', notes)
        K.log('PPTX with', len(pngs), 'slides')
    words = sum(len(n.split()) for n in notes[:MAIN_SLIDES])
    script = ['# 5-minute speaker script (VISOR as future work)', '',
              f'About {words} words for slides 1-{MAIN_SLIDES} (≈ {words / 150:.1f} min at 150 words/min). Appendix slides are for questions.', '',
              f'Every result number is read from 03_Results. The one quoted number is the {f(quoted_paper_acc(), "pct")} random-split accuracy '
              f'reported by the IJPEM paper [1] (dotted line, Appendix B). [1] {REF1.replace("&amp;", "&")}.', '']
    for i, n in enumerate(notes, 1):
        script += [f'**Slide {i}{" (appendix)" if i > MAIN_SLIDES else ""}.** {n}', '']
    (OUT / 'Speaker_script_5min_future_VISOR.md').write_text('\n'.join(script), encoding='utf-8')
    K.log('Speaker notes:', words, 'words for the main slides')


if __name__ == '__main__':
    main()
