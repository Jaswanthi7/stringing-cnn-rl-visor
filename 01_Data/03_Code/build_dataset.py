# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : build_dataset.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Rebuild the twin-tower stringing dataset (Excel tables, layer photos, image index) from the master data.
# Inputs  : a folder with Master Data.xlsx, Master_Data and cropped_master (--data-root)
# Outputs : 01_Data/ (01_Excel/, 02_Images/, image_index.csv, READ_ME.txt)
# Usage   : python build_dataset.py --data-root <folder with Master Data.xlsx>
# ==================================================================================================
"""build_dataset.py: builds the twin-tower stringing dataset folder.

    python build_dataset.py --data-root "<folder with Master Data.xlsx>"              # everything
    python build_dataset.py --data-root ... --step tables     # the three Excel files and the image index
    python build_dataset.py --data-root ... --step images     # copies the frames (resumes where it stopped)
    python build_dataset.py --data-root ... --step zip        # Stringing_Dataset.zip beside the folder

--data-root is the folder that holds Master Data.xlsx, Master_Data (one folder per run, with retract_events.csv) and
cropped_master (the 250 x 200 px frames). The dataset is written to the folder above this script unless --out is given.

Labels. The quality label is the Visual Perception column of Master Data.xlsx (0 none, 1 light, 2 moderate, 3 severe;
sheet Severity_Rubric). The stringing class groups it into three: low = 0 or 1, medium = 2, high = 3 (the workbook's
label_bin also puts 0 and 1 together). Every frame and every retraction event takes the label of its print.

Sources inside this folder (source_tables/)
  run_table_full.csv     one row per printed run (124): set points, label, nozzle, condition, repeat number, layers.
                         It is checked against Master Data.xlsx on every run with --data-root (settings and labels).
  labels_per_layer.csv   one row per frame: the camera reading of the gap between the towers (share of the gap holding
                         strings), used only for the camera_reading column of the image index.
"""
import argparse, json, re, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / 'source_tables'
SEED = 20261004
N_BOOT = 1000
ARTEFACT_MM = 10.0          # the last logged retraction of a run is a parsing artefact of hundreds of mm; the machine limit is 7 mm
CLASS_OF_LABEL = {0: 'low', 1: 'low', 2: 'medium', 3: 'high'}
CLASSES = ('low', 'medium', 'high')
WORDS = {0: 'none', 1: 'light', 2: 'moderate', 3: 'severe'}
COLS = ['Retraction speed (mm/s)', 'Retraction distance (mm)', 'Nozzle temperature (°C)', 'Quality label (0 to 3)', 'Stringing class']
FORMATS = {COLS[0]: '0.0', COLS[1]: '0.00', COLS[2]: '0.0', COLS[3]: '0'}
WIDTHS = [16, 17, 17, 14, 14]


# ------------------------------------------------------------------------------------------------------------ runs
def nice_date(iso):
    t = time.strptime(str(iso)[:10], '%Y-%m-%d')
    return '%d %s %d' % (t.tm_mday, time.strftime('%B', t), t.tm_year)


# Read and check the run table (one row per print, labels 0 to 3).
def load_runs():
    r = pd.read_csv(SRC / 'run_table_full.csv')
    if r.run.duplicated().any() or r.label_obs.isna().any() or not set(r.label_obs.astype(int)) <= set(CLASS_OF_LABEL):
        sys.exit('run table: duplicate runs or labels outside 0 to 3')
    r = r.sort_values(['run_id', 'repeat']).reset_index(drop=True)
    r['label'] = r.label_obs.astype(int)
    r['cls'] = r.label.map(CLASS_OF_LABEL)
    return r


# Standard table of retraction speed, distance, temperature, label and stringing class.
def table(Rv, Rd, T, label, t_decimals=1):
    label = np.asarray(label).astype(int)
    return pd.DataFrame({COLS[0]: np.round(np.asarray(Rv, float), 1), COLS[1]: np.round(np.asarray(Rd, float), 2),
                         COLS[2]: np.round(np.asarray(T, float), t_decimals), COLS[3]: label,
                         COLS[4]: [CLASS_OF_LABEL[k] for k in label]})


def check_against_workbook(r, xlsx):
    """settings and labels of the run table against Master Data.xlsx: the 108 first prints from the sheets DOE_Matrix and
    DOE_Nozzle_Sweep, the 16 repeat prints from the Repeat Data blocks (run number and Visual Perception)"""
    import openpyxl
    want = ['image_filename', 'R_d (mm)', 'R_v (mm/s)', 'T (°C)', 'Visual Perception']
    parts = []
    for sheet in ('DOE_Matrix', 'DOE_Nozzle_Sweep'):
        d = pd.read_excel(xlsx, sheet_name=sheet)
        parts.append(d[d.image_filename.astype(str).str.startswith('run_')][want].assign(sheet=sheet))
    wb = pd.concat(parts)
    m = r.merge(wb, left_on='run', right_on='image_filename', how='inner')      # first prints of 0.4 mm appear in both sheets
    bad = m[((m.Rd_mm - m['R_d (mm)']).abs() > 1e-6) | ((m.Rv_mms - m['R_v (mm/s)']).abs() > 1e-6) |
            ((m.T_set_C - m['T (°C)']).abs() > 1e-6) | (m.label != m['Visual Perception'].astype(int))]
    first = r[r['repeat'] == 1]
    if m.run.nunique() != len(first) or len(bad):
        sys.exit('run table and Master Data.xlsx disagree: matched %d of %d first prints, %d rows differ (%s)'
                 % (m.run.nunique(), len(first), len(bad), ', '.join(bad.run.head(5))))
    by_name, by_number = {}, {}
    book = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    for sheet in ('DOE_Matrix', 'DOE_Nozzle_Sweep'):
        rows = [list(x) for x in book[sheet].iter_rows(values_only=True)]
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                if v == 'run_id' and j + 3 < len(row) and row[j + 3] == 'Visual Perception':
                    jf = row.index('image_filename', j) if 'image_filename' in row[j:j + 12] else None
                    for nxt in rows[i + 1:]:
                        if j + 3 >= len(nxt) or not isinstance(nxt[j], (int, float)) or nxt[j + 3] is None:
                            break
                        by_number.setdefault(int(nxt[j]), set()).add(int(nxt[j + 3]))
                        if jf is not None and isinstance(nxt[jf], str):
                            by_name.setdefault(nxt[jf].strip(), set()).add(int(nxt[j + 3]))
    reps = r[r['repeat'] > 1]
    for _, x in reps.iterrows():
        got = by_name.get(x.run, by_number.get(int(x.run_id)))
        if got != {int(x.label)}:
            sys.exit('repeat %s: label %d in the run table, %s in the Repeat Data blocks' % (x.run, x.label, got))
    named = int(sum(x in by_name for x in reps.run))
    print('run table agrees with Master Data.xlsx: %d first prints (settings and labels, %d sheet rows), %d repeat prints '
          '(labels; %d matched by file name)' % (m.run.nunique(), len(m), len(reps), named))
    return dict(first_prints_checked=int(m.run.nunique()), sheet_rows_checked=len(m), repeats_checked=len(reps),
                repeats_matched_by_name=named)


# ------------------------------------------------------------------------------------------------------------ bootstrap
def allocate(counts, n):
    """largest-remainder allocation of n rows to the labels in proportion to their run counts"""
    tot = sum(counts.values())
    q = {k: n * c / tot for k, c in counts.items()}
    m = {k: int(np.floor(v)) for k, v in q.items()}
    for k in sorted(q, key=lambda k: (-(q[k] - m[k]), k))[:n - sum(m.values())]:
        m[k] += 1
    return m


def stratified_bootstrap(r, n=N_BOOT, seed=SEED):
    """n rows drawn with replacement within each quality label, in proportion to the label's share of the runs, then
    shuffled; returns the row index of the source run of every row and the allocation"""
    rng = np.random.default_rng(seed)
    counts = r.label.value_counts().sort_index().to_dict()
    m = allocate(counts, n)
    draw = np.concatenate([rng.choice(r.index[r.label == k].to_numpy(), size=m[k], replace=True) for k in sorted(counts)])
    return draw[rng.permutation(len(draw))], m


# ------------------------------------------------------------------------------------------------------------ events
def load_events(r, data_root):
    rows, missing, dropped = [], [], 0
    for run in r.run:
        p = data_root / 'Master_Data' / run / 'retract_events.csv'
        if not p.is_file():
            missing.append(run)
            continue
        e = pd.read_csv(p)
        e['event'] = np.arange(1, len(e) + 1)
        last = e.index[-1]
        if e.loc[last, 'retract_distance_mm'] > ARTEFACT_MM:
            e = e.drop(index=last); dropped += 1
        if (e.retract_distance_mm > ARTEFACT_MM).any():
            sys.exit('%s: retraction longer than %.0f mm before the last event' % (run, ARTEFACT_MM))
        e['run'] = run
        rows.append(e)
    ev = pd.concat(rows, ignore_index=True).merge(r[['run', 'label', 'cls']], on='run', how='left')
    return ev, missing, dropped


# ------------------------------------------------------------------------------------------------------------ Excel
def style(ws, widths, formats=None):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    heads = [c.value for c in ws[1]]
    for j, cell in enumerate(ws[1], start=1):
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='0D366B')
        cell.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        ws.column_dimensions[get_column_letter(j)].width = widths[j - 1] if j - 1 < len(widths) else 14
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    centre = Alignment(horizontal='center')
    for j, name in enumerate(heads, start=1):
        fmt = (formats or {}).get(name)
        for (cell,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
            cell.alignment = centre
            if fmt:
                cell.number_format = fmt


# Write a 'Read me' sheet of item and description rows into a workbook.
def readme(ws, rows):
    from openpyxl.styles import Alignment, Font
    ws.append(['Item', 'Description'])
    for a, b in rows:
        ws.append([a, b])
    style(ws, [28, 112])
    ws.auto_filter.ref = None
    for row in ws.iter_rows(min_row=2):
        row[0].font = Font(bold=True)
        row[0].alignment = Alignment(vertical='top', wrap_text=True)
        row[1].alignment = Alignment(vertical='top', wrap_text=True, horizontal='left')


LABEL_ROWS = [
    ('Quality label (0 to 3)', 'Visual Perception column of Master Data.xlsx (sheet Severity_Rubric): 0 none, zero visible strings; '
     '1 light, at most 3 strings, all shorter than 5 mm; 2 moderate, 4 to 10 strings or any string of 5 to 15 mm; '
     '3 severe, more than 10 strings, any string longer than 15 mm, or webbing.'),
    ('Stringing class', 'low = label 0 or 1, medium = label 2, high = label 3. The workbook\'s label_bin also groups 0 with 1.'),
]


# Write Actual_runs_124.xlsx: the runs, the run key and the 0.4 mm nozzle subset.
def write_runs(r, out):
    runs = table(r.Rv_mms, r.Rd_mm, r.T_set_C, r.label)
    key = pd.DataFrame({'Row': np.arange(1, len(r) + 1), 'Run ID': r.run, 'Nozzle diameter (mm)': r.nozzle_mm,
                        'Slicer condition': r.cond, 'Print of the recipe (1, 2 or 3)': r['repeat'].astype(int),
                        'Recipe (first print)': r.design_parent, 'Print date': r.date, 'Layers': r.n_layers.astype(int)})
    n04 = int((r.nozzle_mm == 0.4).sum())
    p = out / '01_Excel' / 'Actual_runs_124.xlsx'
    with pd.ExcelWriter(p, engine='openpyxl') as xw:
        runs.to_excel(xw, sheet_name='Actual runs', index=False)
        key.to_excel(xw, sheet_name='Run key', index=False)
        runs[(r.nozzle_mm == 0.4).to_numpy()].to_excel(xw, sheet_name='0.4 mm nozzle', index=False)
        b = xw.book
        style(b['Actual runs'], WIDTHS, FORMATS); style(b['0.4 mm nozzle'], WIDTHS, FORMATS)
        style(b['Run key'], [7, 22, 12, 11, 13, 20, 12, 8], {'Nozzle diameter (mm)': '0.0'})
        readme(b.create_sheet('Read me'), [
            ('What this file holds', 'One row per printed run of the twin-tower stringing test: %d prints, %s to %s.'
             % (len(r), nice_date(r.date.min()), nice_date(r.date.max()))),
            ('Retraction speed (mm/s)', 'Set point of the slicer recipe; the printer logs show the same value at every retraction.'),
            ('Retraction distance (mm)', 'Set point of the slicer recipe; logged value equal.'),
            ('Nozzle temperature (°C)', 'Hot-end set point. The thermistor read %.1f °C below it on average (telemetry of %d prints).'
             % (-r.T_dev_C.mean(), r.T_dev_C.notna().sum())),
        ] + LABEL_ROWS + [
            ('Sheet Run key', 'Run ID, nozzle, slicer condition, repeat number, print date and layers for every row of Actual runs '
             '(same order). Image files and retraction events carry the same run IDs.'),
            ('Sheet 0.4 mm nozzle', 'The %d prints with the 0.4 mm nozzle. %d prints used other nozzles (0.3, 0.6, 0.8 and 1.0 mm); at '
             'the same settings these strung more (the 0.6 mm nozzle gave label 3 at every setting), which the three setting '
             'columns cannot show.' % (n04, len(r) - n04)),
            ('Correlated settings', 'The four slicer conditions moved the three settings together (pairwise correlation %.2f to %.2f '
             'in size), so their separate effects cannot be told apart from these runs.'
             % tuple(sorted(abs(x) for x in r[['Rd_mm', 'Rv_mms', 'T_set_C']].corr().to_numpy()[np.triu_indices(3, 1)])[::2])),
            ('Repeats', 'Eight recipes were printed three times; all three prints of each received the same label.'),
        ])
    return runs, key, p


# Write Bootstrap_1000.xlsx: rows resampled from the runs, stratified by label.
def write_bootstrap(r, runs, key, out, n, seed):
    draw, m = stratified_bootstrap(r, n, seed)
    bs = runs.loc[draw].reset_index(drop=True)
    mult = np.bincount(draw, minlength=len(r))
    src = pd.DataFrame({'Row': np.arange(1, n + 1), 'Source run ID': key['Run ID'].to_numpy()[draw],
                        'Row in Actual runs': draw + 1, 'Recipe (first print)': key['Recipe (first print)'].to_numpy()[draw]})
    chk = []
    for k in sorted(m):
        a, b = runs[runs[COLS[3]] == k], bs[bs[COLS[3]] == k]
        row = {'Quality label': k, 'Stringing class': CLASS_OF_LABEL[k], 'Runs': len(a), 'Bootstrap rows': len(b),
               'Share of runs (%)': round(100 * len(a) / len(runs), 2), 'Share of bootstrap (%)': round(100 * len(b) / n, 2)}
        for c in COLS[:3]:
            row[c + ': mean, runs'] = round(a[c].mean(), 2); row[c + ': mean, bootstrap'] = round(b[c].mean(), 2)
        chk.append(row)
    p = out / '01_Excel' / 'Bootstrap_1000.xlsx'
    with pd.ExcelWriter(p, engine='openpyxl') as xw:
        bs.to_excel(xw, sheet_name='Bootstrap 1000', index=False)
        src.to_excel(xw, sheet_name='Source runs', index=False)
        pd.DataFrame(chk).to_excel(xw, sheet_name='Check', index=False)
        pd.DataFrame({'Run ID': key['Run ID'], 'Quality label (0 to 3)': runs[COLS[3]], 'Copies in the bootstrap': mult}
                     ).to_excel(xw, sheet_name='Copies per run', index=False)
        b = xw.book
        style(b['Bootstrap 1000'], WIDTHS, FORMATS); style(b['Source runs'], [7, 22, 12, 20])
        style(b['Check'], [9, 10, 8, 10, 10, 11] + [13] * 6); style(b['Copies per run'], [22, 12, 12])
        readme(b.create_sheet('Read me'), [
            ('What this file holds', '{:,} rows resampled with replacement from the {} printed runs of Actual_runs_124.xlsx. Every row is '
             'an exact copy of one printed run, so the file holds no new measurements.'.format(n, len(r))),
            ('Method', 'Stratified bootstrap: within each quality label, rows are drawn with replacement from the runs with that '
             'label, in proportion to the label\'s share of the runs (%s rows for labels 0 to 3, largest-remainder rounding); the '
             'rows are then shuffled. numpy default_rng, seed %d.' % (', '.join(str(m[k]) for k in sorted(m)), seed)),
            ('Copies per run', 'Each run appears %d to %d times (mean %.2f); %s.'
             % (mult.min(), mult.max(), mult.mean(), 'every run was drawn' if mult.min() > 0
                else '%d runs were never drawn' % int((mult == 0).sum()))),
            ('Sheet Source runs', 'The printed run behind every row. When training and testing a model, keep all copies of a run, '
             'better all prints of a recipe, in the same fold; copies on both sides inflate the test score.'),
            ('Columns', 'As in Actual_runs_124.xlsx.'),
        ] + LABEL_ROWS)
    return dict(alloc={int(k): int(v) for k, v in m.items()}, mult_min=int(mult.min()), mult_max=int(mult.max()),
                never_drawn=int((mult == 0).sum()), path=str(p))


# Write Retraction_events_labelled.xlsx: every logged retraction with the label of its print.
def write_events(ev, missing, dropped, out):
    t = table(ev.retract_speed_mms, ev.retract_distance_mm, ev.hotend, ev.label, t_decimals=2)
    key = pd.DataFrame({'Row': np.arange(1, len(ev) + 1), 'Run ID': ev.run, 'Layer': ev.layer.astype(int),
                        'Retraction in the run': ev.event.astype(int), 'Time': ev.wall_time})
    p = out / '01_Excel' / 'Retraction_events_labelled.xlsx'
    with pd.ExcelWriter(p, engine='openpyxl') as xw:
        t.to_excel(xw, sheet_name='Retraction events', index=False)
        key.to_excel(xw, sheet_name='Event key', index=False)
        b = xw.book
        style(b['Retraction events'], WIDTHS, dict(FORMATS, **{COLS[2]: '0.00'}))
        style(b['Event key'], [8, 22, 8, 12, 20])
        readme(b.create_sheet('Read me'), [
            ('What this file holds', 'One row per retraction logged by the printer: {:,} retractions from {} runs. Each row carries the '
             'quality label of its print.'.format(len(ev), ev.run.nunique())),
            ('Retraction speed and distance', 'Values the printer logged at the retraction (equal to the recipe set points).'),
            ('Nozzle temperature (°C)', 'Hot-end thermistor reading at the moment of the retraction (the actual temperature, not the '
             'set point).'),
            ('Removed', 'The last logged retraction of each run (%d rows), a parsing artefact of hundreds of millimetres.' % dropped),
            ('Not included', ('%s: no retraction log was recorded.' % ', '.join(missing)) if missing else 'none'),
            ('Sheet Event key', 'Run ID, layer, number of the retraction within its run and clock time, same row order.'),
            ('Note', 'Rows of one print share its label and its settings; treat the print, not the row, as the unit when '
             'splitting data or counting samples.'),
        ] + LABEL_ROWS)
    return p


# ------------------------------------------------------------------------------------------------------------ images
def image_index(r, data_root):
    rows = []
    for run, lab, cls, nl in zip(r.run, r.label, r.cls, r.n_layers):
        folder = data_root / 'cropped_master' / run
        for f in sorted(folder.glob('layer_*.jpg')):
            layer = int(re.search(r'layer_(\d+)', f.name).group(1))
            rows.append(dict(file='%s/%s_%s' % (cls, run, f.name), stringing_class=cls, quality_label=int(lab), run_id=run,
                             layer=layer, layers_in_print=int(nl), upper_half=layer > nl / 2.0,
                             source='cropped_master/%s/%s' % (run, f.name)))
    idx = pd.DataFrame(rows)
    lp = pd.read_csv(SRC / 'labels_per_layer.csv', usecols=['run', 'layer', 's_band', 'plausible'])
    lp['camera_reading'] = np.where(lp.plausible.astype(bool), lp.s_band, np.nan)
    idx = idx.merge(lp[['run', 'layer', 'camera_reading']].rename(columns={'run': 'run_id'}), on=['run_id', 'layer'], how='left')
    idx['camera_reading'] = idx.camera_reading.round(4)
    idx = idx[['file', 'stringing_class', 'quality_label', 'run_id', 'layer', 'layers_in_print', 'upper_half', 'camera_reading', 'source']]
    assert idx.file.is_unique
    return idx


# Copy the cropped layer photos into class folders, within a time budget.
def copy_images(idx, data_root, out, budget):
    t0, done, copied = time.time(), 0, 0
    for c in CLASSES:
        (out / '02_Images' / c).mkdir(parents=True, exist_ok=True)
    for src, dst in zip(idx.source, idx.file):
        s, d = data_root / src, out / '02_Images' / dst
        if not (d.exists() and d.stat().st_size == s.stat().st_size):
            shutil.copyfile(s, d); copied += 1
        done += 1
        if time.time() - t0 > budget:
            break
    left = len(idx) - done
    print('frames: %d copied now, %d in place, %d still to copy%s' % (copied, done, left, ' (run --step images again)' if left else ''))
    return left


# Number of photos in each class folder.
def count_images(out):
    return {c: len(list((out / '02_Images' / c).glob('*.jpg'))) for c in CLASSES}


# ------------------------------------------------------------------------------------------------------------ read me
def write_readme(out, info):
    n = info
    txt = f"""Twin-tower stringing dataset
Built {n['built']} from {n['data_root']} (Master Data.xlsx, Master_Data, cropped_master).

01_Excel
  Actual_runs_124.xlsx              {n['runs']} printed runs: retraction speed (mm/s), retraction distance (mm),
                                    nozzle temperature (°C), quality label (0 to 3), stringing class.
                                    Sheets: Actual runs, Run key, 0.4 mm nozzle, Read me.
  Bootstrap_1000.xlsx               {n['boot_n']:,} rows resampled with replacement from the {n['runs']} runs, stratified by label
                                    ({n['alloc']} rows for labels 0 to 3), seed {n['seed']}. Sheet Source runs gives the run behind
                                    every row.
  Retraction_events_labelled.xlsx   {n['events']:,} retractions logged by the printer in {n['event_runs']} runs, each with the label of
                                    its print. Temperature = hot-end reading at the retraction.

02_Images
  low/  {n['img']['low']:,} frames      medium/  {n['img']['medium']:,} frames      high/  {n['img']['high']:,} frames
  Cropped frames, 250 x 200 px, one per layer, named <run>_layer_<NNNN>.jpg; each takes the class of its print.
  image_index.csv: one row per frame (class, label, run, layer, upper_half, camera reading of the gap).

03_Code
  build_dataset.py rebuilds the folder: python build_dataset.py --data-root "<folder with Master Data.xlsx>"

Labels (Master Data.xlsx, Visual Perception column, sheet Severity_Rubric)
  0 none      zero visible strings
  1 light     at most 3 strings, all shorter than 5 mm
  2 moderate  4 to 10 strings, or any string of 5 to 15 mm
  3 severe    more than 10 strings, any string longer than 15 mm, or webbing
  Stringing class: low = 0 or 1, medium = 2, high = 3.
  Runs per class: low {n['runs_cls']['low']}, medium {n['runs_cls']['medium']}, high {n['runs_cls']['high']}.

Points to keep in mind
  - Bootstrap rows are copies of printed runs and add no new measurements. Keep all copies of one run (better, one recipe)
    in the same fold when training and testing.
  - {n['sweep']} runs used other nozzles (0.3, 0.6, 0.8, 1.0 mm) and strung more at the same settings; the Run key sheet gives
    the nozzle, and the sheet 0.4 mm nozzle holds the {n['n04']} runs with the standard nozzle.
  - The three settings moved together across the slicer conditions, so their separate effects cannot be told apart.
  - Strings build up layer by layer: early frames of medium and high prints often show none yet (see upper_half and
    camera_reading in image_index.csv).
  - Retraction events: the last logged event of each run (a parsing artefact) is removed; {n['no_log']} {'has' if n['no_log'].count(',') == 0 else 'have'} no event log.
"""
    (out / 'READ_ME.txt').write_text(txt, encoding='utf-8')


# ------------------------------------------------------------------------------------------------------------ zip
def write_zip(out, tmp_dir=None):
    """<dataset folder>.zip beside the folder; frames and Excel files are stored (already compressed), text is deflated.
    The archive is first written to tmp_dir (default: beside the folder) and then moved into place."""
    z = out.parent / (out.name + '.zip')
    tmp = Path(tmp_dir or out.parent) / (out.name + '.zip.part')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    with zipfile.ZipFile(tmp, 'w', allowZip64=True) as zf:
        for p in files:
            comp = zipfile.ZIP_STORED if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.zip', '.xlsx') else zipfile.ZIP_DEFLATED
            zf.write(p, p.relative_to(out.parent).as_posix(), compress_type=comp)
    with zipfile.ZipFile(tmp) as zf:
        bad = zf.testzip()
        n = len(zf.namelist())
    if bad or n != len(files):
        sys.exit('zip check failed (%s, %d of %d files)' % (bad, n, len(files)))
    shutil.move(str(tmp), str(z))
    print('written', z, '(%d files, checked)' % n)
    return z


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-root', required=True, help='folder with Master Data.xlsx, Master_Data and cropped_master')
    ap.add_argument('--out', default=str(HERE.parent), help='dataset folder (default: the folder above this script)')
    ap.add_argument('--step', choices=('all', 'tables', 'images', 'zip'), default='all')
    ap.add_argument('--n-boot', type=int, default=N_BOOT)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--budget', type=float, default=1e9, help='seconds to spend copying frames before stopping')
    ap.add_argument('--source-name', help='how READ_ME.txt names the data folder (default: --data-root as given)')
    ap.add_argument('--zip-tmp', help='folder for the zip while it is written (default: beside the dataset folder)')
    a = ap.parse_args()
    data_root, out = Path(a.data_root).expanduser(), Path(a.out).expanduser()
    for need in ('Master Data.xlsx', 'Master_Data', 'cropped_master'):
        if not (data_root / need).exists():
            sys.exit('%s not found in %s' % (need, data_root))
    (out / '01_Excel').mkdir(parents=True, exist_ok=True)
    r = load_runs()
    info_path = HERE / 'source_tables' / 'build_info.json'
    if a.step in ('all', 'tables'):
        chk = check_against_workbook(r, data_root / 'Master Data.xlsx')
        runs, key, p1 = write_runs(r, out)
        boot = write_bootstrap(r, runs, key, out, a.n_boot, a.seed)
        ev, missing, dropped = load_events(r, data_root)
        p3 = write_events(ev, missing, dropped, out)
        idx = image_index(r, data_root)
        (out / '02_Images').mkdir(exist_ok=True)
        idx.to_csv(out / '02_Images' / 'image_index.csv', index=False, encoding='utf-8-sig')
        info = dict(built=time.strftime('%d %B %Y').lstrip('0'), data_root=a.source_name or str(data_root), runs=len(r),
                    boot_n=a.n_boot, seed=a.seed,
                    alloc=', '.join(str(boot['alloc'][k]) for k in sorted(boot['alloc'])), events=len(ev),
                    event_runs=int(ev.run.nunique()), events_dropped=dropped, no_log=', '.join(missing) or 'every run',
                    runs_cls={c: int((r.cls == c).sum()) for c in CLASSES}, sweep=int((r.nozzle_mm != 0.4).sum()),
                    n04=int((r.nozzle_mm == 0.4).sum()), frames=len(idx),
                    frames_cls={c: int((idx.stringing_class == c).sum()) for c in CLASSES}, check=chk, bootstrap=boot)
        json.dump(info, open(info_path, 'w'), indent=1)
        print('written', p1, boot['path'], p3, 'and 02_Images/image_index.csv (%d frames)' % len(idx))
    info = json.load(open(info_path))
    if a.step in ('all', 'images'):
        idx = pd.read_csv(out / '02_Images' / 'image_index.csv')
        left = copy_images(idx, data_root, out, a.budget)
        if left:
            return
    info['img'] = count_images(out)
    write_readme(out, info)
    if a.step in ('all', 'zip'):
        if sum(info['img'].values()) != info['frames']:
            sys.exit('only %d of %d frames are in 02_Images: run --step images first' % (sum(info['img'].values()), info['frames']))
        write_zip(out, a.zip_tmp)


if __name__ == '__main__':
    main()
