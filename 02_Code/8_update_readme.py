# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : 8_update_readme.py
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Fill a README 'Results' section from the result files, so that no number is typed by hand.
# Inputs  : 03_Results/cnn/cv_summary.csv, comparison/summary.json, cnn/suggested_windows.csv, cnn/detection_timeline.csv
# Outputs : README.md in the project folder (only a section headed '## Results', if present)
# Usage   : python 8_update_readme.py
# ==================================================================================================
"""Fill the 'Results' section of README.md from the result files (no number is typed by hand)."""
import json
import re

import numpy as np
import pandas as pd

import common as K

R = K.RESULTS
cv = pd.read_csv(R / 'cnn/cv_summary.csv')
cmp_ = json.loads((R / 'comparison/summary.json').read_text(encoding='utf-8'))
win = pd.read_csv(R / 'cnn/suggested_windows.csv')
tl = pd.read_csv(R / 'cnn/detection_timeline.csv')


# One cross-validation metric of a model at frame or print level.
def cvv(model, level, col, prot='grouped'):
    s = cv[(cv.protocol == prot) & (cv.level == level) & (cv.model == model)]
    return float(s[col].iloc[0]) if len(s) else np.nan


names = {'stringnet_ensemble': 'StringNet ensemble (both backbones)', 'stringnet_compact': 'StringNet-Compact (0.95 M parameters)',
         'stringnet': 'StringNet (ResNet-18; feeds every method)', 'resnet18_imagenet': 'ResNet-18, plain softmax',
         'tinycnn': 'TinyCNN (original v1)', 'logreg': 'Logistic regression on 16x12 pixels'}
folds = int(cv[(cv.protocol == 'grouped') & (cv.model == 'stringnet') & (cv.level == 'run')].folds.iloc[0])
lines = [f'**Method 1 - recognising stringing on recipes never seen in training** ({folds} recipe-held-out test folds):', '',
         '| CNN / baseline | frame accuracy | print-level macro F1 |', '|---|---|---|']
for m in names:
    lines.append(f"| {names[m]} | {cvv(m, 'frame', 'accuracy_mean'):.1%} | {cvv(m, 'run', 'macro_f1_mean'):.3f} |")
half = tl[(tl.model == 'stringnet') & np.isclose(tl.progress, .5)].run_accuracy_causal
lines += ['', f"The IJPEM 2026 paper's protocol (a random photo split) would report {cvv('stringnet', 'frame', 'accuracy_mean', 'random'):.1%} for StringNet (leakage). "
          f"StringNet calls the final severity of {float(half.iloc[0]):.0%} of prints correctly by the half-way layer.", '']
w4 = win[np.isclose(win.nozzle_mm, .4)].iloc[0]
lines += [f"**Settings suggestion (0.4 mm nozzle):** retraction speed {w4.speed_min:.0f}-{w4.speed_max:.0f} mm/s, retraction distance "
          f"{w4.distance_min:.1f}-{w4.distance_max:.1f} mm, nozzle temperature {w4.temperature_min:.0f}-{w4.temperature_max:.0f} °C "
          f"(the camera model graded these recipes low; {w4.measured_low_share_inside:.0%} of them really printed low). "
          'In the data, recipes with more and faster retraction and a cooler nozzle strung less; the three settings moved together, '
          'so this is a direction to move in, not a proven effect of any single setting.', '',
          '**Step-by-step comparison** (tuning campaigns from all 108 start recipes, scored on the measured label of the recommended recipe; '
          'success = the campaign ends on a recipe whose real prints were low-stringing, rubric 0-1):', '',
          '| Method | prediction error (MAE, 0-3) | success | measured label | test prints | filament (full prints) |', '|---|---|---|---|---|---|']
for m in cmp_['methods']:
    mae = m.get('prediction_mae')
    mae = '-' if mae is None or (isinstance(mae, float) and np.isnan(mae)) else f'{mae:.3f}'
    lines.append(f"| {m['method'].strip()} | {mae} | {m['campaign_success']:.0%} | {m['campaign_measured_final']:.2f} | "
                 f"{m['campaign_prints']:.2f} | {m['campaign_material']:.2f} |")
for k, b in cmp_['baselines'].items():
    lines.append(f"| {k} | - | {b['success']:.0%} | {b['measured_final']:.2f} | {b['prints']:.2f} | {b['material']:.2f} |")
main = [m for m in cmp_['methods'] if m['key'] in ('cnn', 'dqn', 'qlearning', 'novel')]
lo, hi = min(m['campaign_success'] for m in main), max(m['campaign_success'] for m in main)
v1 = [m for m in cmp_['methods'] if m['key'] == 'qlearning_v1']
lines += ['', 'Prediction errors are computed over the 108 recipes (Method 1, VISOR) or over 510 recipe-move pairs (Deep RL, Q-learning), '
          'so compare them within each type.', '',
          f'The four main methods reach a similar success rate ({lo:.0%}-{hi:.0%}'
          + (f'; the original v1 Q-learning schedule, re-run on this task, reaches {v1[0]["campaign_success"]:.0%}' if v1 else '')
          + '). Success is limited by the CNN accepting a few prints that were really not low and by nozzles for which no low-stringing '
          'recipe was ever printed. VISOR reaches it with a fraction of the filament because its sequential test stops every test print '
          'as soon as the camera evidence is decisive (doomed prints aborted, good ones accepted early). '
          'Details: `04_Report/Stringing_Project_Report.pdf`.']
readme = K.PROJECT / 'README.md'
text = readme.read_text(encoding='utf-8')
text = re.sub(r'## Results\n.*', '## Results\n\n' + '\n'.join(lines) + '\n', text, flags=re.S)
readme.write_text(text, encoding='utf-8')
print('\n'.join(lines))
