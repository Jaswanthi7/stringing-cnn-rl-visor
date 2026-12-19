#!/bin/bash
# ==================================================================================================
# Project : Seeing and Steering Stringing (FFF stringing: CNN, Double DQN, Q-learning and VISOR)
# File    : run_all.sh
# Author  : Jaswanthi Vijayakumar
# Course  : ENGR_O 501 Deep and Reinforcement Learning, University of British Columbia Okanagan
# Purpose : Run the whole pipeline on macOS or Linux, step by step.
# Usage   : bash run_all.sh
# ==================================================================================================
# Runs the whole project on macOS/Linux (sequential; Apple silicon uses MPS for the CNNs, which is much slower than a CUDA GPU).
# Usage: bash run_all.sh        (PDF export needs Google Chrome or Microsoft Edge installed)
set -euo pipefail
cd "$(dirname "$0")"
ENV="${STRINGING_PYTHON_ENV:-$HOME/stringing_env}"
rm -rf ../03_Results/cnn/parts        # fresh run: no stale CNN worker outputs to merge
if [ ! -x "$ENV/bin/python" ]; then python3 -m venv "$ENV"; "$ENV/bin/python" -m pip install -r requirements.txt; fi
PY="$ENV/bin/python"
export PYTHONUTF8=1
"$PY" -u 1_cnn_predict.py --train --repeat 0 --models logreg,tinycnn,resnet18_imagenet,stringnet_compact,stringnet --part all
"$PY" -u 1_cnn_predict.py --train --repeat 1 --models logreg,tinycnn,resnet18_imagenet,stringnet_compact,stringnet --part all_r1
"$PY" -u 1_cnn_predict.py --leakage
"$PY" -u 1_cnn_predict.py --final --models stringnet,stringnet_compact
"$PY" -u 1_cnn_predict.py --merge
"$PY" -u 2_reinforcement_dqn.py
"$PY" -u 3_q_learning.py
"$PY" -u 4_novel_visor.py
"$PY" -u 5_compare_all.py
"$PY" -u 8_update_readme.py
"$PY" -u 6_make_report.py
"$PY" -u 7_make_presentation.py
echo "Done. See 04_Report and 05_Presentation."
