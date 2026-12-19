# Seeing and Steering Stringing

**Recipe-held-out deep learning, reinforcement learning and sequential early stopping for retraction tuning in fused filament fabrication (FFF) 3D printing.**

Jaswanthi Vijayakumar · ENGR_O 501 Deep and Reinforcement Learning · University of British Columbia Okanagan

Repository: <https://github.com/Jaswanthi7/stringing-cnn-rl-visor>

| Deliverable | File |
|---|---|
| Technical report (6 pages, IEEE double-column) | [`04_Report/Stringing_IEEE_Paper.pdf`](04_Report/Stringing_IEEE_Paper.pdf) (LaTeX source in [`04_Report/latex/IEEE_Paper/`](04_Report/latex/IEEE_Paper)) |
| Code (every file commented, with its purpose, inputs, outputs and usage) | [`02_Code/`](02_Code), [`01_Data/03_Code/build_dataset.py`](01_Data/03_Code/build_dataset.py), [`04_Report/figures/make_paper_figures.py`](04_Report/figures/make_paper_figures.py) |
| Dataset (124 prints, 12,308 layer photos, 3 Excel tables) | [`01_Data/`](01_Data) (description in [`01_Data/READ_ME.txt`](01_Data/READ_ME.txt)) |
| Results | Section 3 below; all result files in [`03_Results/`](03_Results) |

This repository holds everything needed to reproduce the study on any PC: the dataset, the code, the result files and the paper. The trained CNN weights are not stored; `run_all` retrains them in about an hour on a GPU.

---

## 1. Objective

**Stringing** is the thin, hair-like plastic a 3D printer leaves between separate parts of a layer: while the nozzle travels without printing, molten plastic oozes out and is drawn into strings or webs. It is controlled mainly by **retraction speed**, **retraction distance** and **nozzle temperature**, and it is usually fixed by trial and error, where every trial is a full test print.

This project asks two questions:

1. Can a camera-based CNN grade stringing on **slicer recipes it has never seen**, and how much does the usual random photo split overstate its accuracy?
2. Can learning methods suggest better settings with **fewer and shorter test prints**?

## 2. Methods

| # | Method | Script | Idea |
|---|---|---|---|
| 1 | **CNN + settings model** | `02_Code/1_cnn_predict.py` | StringNet (ImageNet ResNet-18, CORAL ordinal head, coverage head) grades each layer photo; a settings model trained only on the CNN's verdicts suggests the next recipe |
| 2 | **Deep RL (Double DQN)** | `02_Code/2_reinforcement_dqn.py` | a 64-64 Q-network learns a 10-print tuning plan in a simulator built from the CNN |
| 3 | **Tabular Q-learning** | `02_Code/3_q_learning.py` | the same task with a 10 × 108 × 7 Q-table; an under-trained earlier schedule vs a corrected one |
| N | **VISOR (proposed)** | `02_Code/4_novel_visor.py` | Vision-Informed Sequential Optimal Retuning: a sequential probability ratio test (SPRT) stops each test print once the camera evidence is decisive, then a physics-monotone prior, a Gaussian-process update and dynamic-programming re-planning choose the next recipe |
|   | Comparison | `02_Code/5_compare_all.py` | all methods on the same 108 start recipes, scored on measured labels that no method sees |

Key equations (see the paper for details):

- Ordinal head: $P(y>k\mid x)=\sigma(g(x)+b_k)$, with $b_2=b_1-\mathrm{softplus}(\delta)$.
- Retuning MDP: $V_h(s)=\max_a\,[\,r(s,a)+\gamma V_{h-1}(s')\,]$, with $r=-v(s')/3$ and $\gamma=0.9$, solved exactly by dynamic programming as a reference.
- VISOR's SPRT: $\Lambda_t=\sum_{\text{layers}}\kappa\,[\log\frac{p_\text{med}+p_\text{high}+\varepsilon}{p_\text{low}+\varepsilon}-c]$; abort when $\Lambda_t\ge\log\frac{1-\beta}{\alpha}$, accept when $\Lambda_t\le\log\frac{\beta}{1-\alpha}$.

## 3. Key findings

**Recognition on unseen recipes** (2 × 5-fold recipe-held-out cross-validation, 10 test folds, later-half layer photos):

| Model | Parameters | Frame accuracy | Print macro F1 |
|---|---|---|---|
| Logistic regression (16 × 12 px) | 579 | 85.4% | 0.834 |
| TinyCNN (earlier version) | 38.9 k | 85.8% | 0.851 |
| ResNet-18, softmax | 11.2 M | 86.0% | 0.851 |
| StringNet-Compact | 0.95 M | 90.2% | 0.886 |
| **StringNet** (feeds every method) | 11.3 M | **88.9%** | 0.859 |
| Ensemble of both StringNets | 12.3 M | 90.7% | 0.885 |

- A random photo split reports 94.1% to 99.5% for the same models: **leakage inflates accuracy by 8.3 to 14.1 points**, because neighbouring layers of one print are near-duplicates.
- From the layers printed so far, StringNet calls the final severity of **81% of prints by the half-way layer** (earlier TinyCNN: 36%).

**Tuning campaigns** (108 start recipes; success = the campaign ends on a recipe whose real prints were measured low, rubric 0 to 1):

| Method | Success | Test prints | Filament (full prints) |
|---|---|---|---|
| 1 CNN + settings model | 66% | 2.26 | 2.26 |
| 2 Double DQN | 67% | 2.18 | 2.18 |
| 3 Q-learning (corrected) | 64% | 2.15 | 2.15 |
| 3a Q-learning (earlier schedule) | 50% | 2.29 | 2.29 |
| **N VISOR (proposed)** | 65% | 2.11 | **0.39** |
| No tuning | 32% | 1.00 | 1.00 |
| Random moves | 57% | 4.07 | 4.07 |
| Optimal plan on the CNN world (DP) | 67% | 2.25 | 2.25 |
| Oracle (knows measured labels) | 76% | 1.91 | 1.91 |

- All four tuners reach a similar success rate (64% to 67%); success is bounded by the CNN's false accepts and by nozzles that never printed low, **not by the planner**.
- **VISOR uses under a fifth of the filament** (0.39 vs 2.15 to 2.26 full prints per campaign) because its SPRT stops every test print after about 20% of its layers. Without early stopping it would use 6.3 times more.
- Suggested window for a 0.4 mm nozzle (PLA): retraction speed **31 to 50 mm/s**, distance **3.5 to 6.8 mm**, nozzle temperature **201 to 218 °C**; all 30 recipes in this window were measured low. The three settings varied together, so this is a direction to move in, not three independent effects.

## 4. Repository structure

```
01_Data/                           dataset: 01_Excel/ (3 tables), 02_Images/ (12,308 layer photos, image_index.csv), READ_ME.txt
01_Data/03_Code/build_dataset.py   rebuilds the dataset folder (01_Data/) from the master data
02_Code/                           all scripts; run_all.ps1 / run_all.sh run everything; requirements.txt
04_Report/                         IEEE paper (PDF), its LaTeX source, make_paper_figures.py (draws the figures)
03_Results/                        result files of the full run (CSV, JSON, figures)
```

The scripts use this layout as it is: the dataset is read from `01_Data/` (`01_Excel/`, `02_Images/`) and results are written to `03_Results/`.

## 5. Usage

```bash
# 1. Environment (tested with Python 3.13). On Windows, run_all.ps1 uses the virtual environment
#    %USERPROFILE%\stringing_env (or the folder given with -PythonEnv); run_all.sh (Linux / macOS)
#    creates $HOME/stringing_env itself. Windows, in Command Prompt:
python -m venv "%USERPROFILE%\stringing_env"
"%USERPROFILE%\stringing_env\Scripts\activate"
#    On a CUDA machine install the CUDA build of PyTorch first:
#    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r 02_Code/requirements.txt

# 2. Run the full study; the dataset is already in 01_Data/ (about 50 to 60 min on an RTX 3060). This writes 03_Results,
#    a detailed report to 04_Report/ and a 5-minute brief to 05_Presentation/; GPU training is not bit-for-bit reproducible.
cd 02_Code
powershell -ExecutionPolicy Bypass -File run_all.ps1      # Windows
bash run_all.sh                                           # Linux / macOS

# 2b. Without a GPU: rerun everything after CNN training from the saved CNN outputs in 03_Results/cnn/parts/
#     (a few minutes on a CPU; this overwrites 03_Results/, so work on a copy of the repository)
python 1_cnn_predict.py --merge
python 2_reinforcement_dqn.py
python 3_q_learning.py
python 4_novel_visor.py
python 5_compare_all.py

# 3. Predict stringing for a new layer photo and get settings advice (needs the trained model from step 2)
python 1_cnn_predict.py --predict path/to/crop.jpg --speed 20 --distance 0.8 --temperature 230 --nozzle 0.4

# 4. Redraw the paper's journal-style figures from 03_Results
#    (writes the PNGs to 04_Report/figures/; copy them to 04_Report/latex/IEEE_Paper/figs/ to compile the LaTeX source)
python ../04_Report/figures/make_paper_figures.py
```

A photo for `--predict` should look like the dataset's: a crop of the gap between the two towers from the same camera, from the upper half of the print (early layers show no strings yet). It is resized to 250 × 200 px.

## 6. Dataset

124 twin-tower prints of 108 slicer recipes (5 nozzle diameters, 0.3 to 1.0 mm; PLA; one printer), one grayscale photo per layer (12,308 photos, 250 × 200 px). Each print is scored on a rubric: 0 none, 1 light (at most 3 strings, all shorter than 5 mm), 2 moderate (4 to 10 strings or any 5 to 15 mm), 3 severe (more than 10 strings, any longer than 15 mm, or webbing). Classes: low = 0 or 1 (43 prints), medium = 2 (29), high = 3 (52). The dataset is in [`01_Data/`](01_Data); [`01_Data/READ_ME.txt`](01_Data/READ_ME.txt) describes every file.

## 7. Limitations

Tuning results are offline replays of real prints (no new prints were made); one material, one printer and one geometry; the three settings were not varied factorially; and in 10% to 13% of campaigns the CNN accepts a print that was not low. Next steps: a live VISOR trial on the printer, a factorial design of experiments, and a recogniser that separates light from moderate stringing more reliably.

## 8. Citation

See [`CITATION.cff`](CITATION.cff). This project builds on:

> R. J. Krishnamurthy, B. Crawford and A. S. Milani, "A preliminary step towards intelligent, layer-by-layer self-correction of stringing defect in fused filament fabrication using limited data," *Int. J. Precis. Eng. Manuf.*, vol. 27, pp. 47-62, 2026. doi: [10.1007/s12541-025-01339-x](https://doi.org/10.1007/s12541-025-01339-x)

## Acknowledgment

The twin-tower stringing dataset was provided by R. J. Krishnamurthy (University of British Columbia Okanagan).

## License

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The paper is not covered by that license; please contact the author before reusing them. The dataset was provided by R. J. Krishnamurthy; please cite the paper in Section 8 when you use it.
