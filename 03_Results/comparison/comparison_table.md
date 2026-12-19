| Step | CNN + settings | Deep RL (DQN) | Q-learning | VISOR (novel) |
|---|---|---|---|---|
| 1. Input | layer photos (CNN) + retraction speed, distance, temperature (settings model) | state = settings + nozzle + moves left; reward = CNN-built world | state = recipe index + moves left; reward = CNN-built world | CNN layer stream + physics-informed prior + every verdict so far |
| 2. What it predicts | stringing class of a printed part; stringing of untried settings | stringing of the next print after each move (Q-network) | stringing of the next print after each move (Q-table) | stringing of every recipe, updated after each print (Bayesian) |
| 3. Prediction error (MAE vs measured) | 0.251 | 0.327 | 0.493 | 0.243 |
| 4. How it suggests | one step: best neighbouring recipe by predicted stringing | multi-step policy from a neural Q-function | multi-step policy from a Q-table | stops each test print once the camera evidence is decisive (abort or early accept); re-plans after every print |
| 5. Campaign success (ends low) | 66% | 67% | 64% | 65% |
| 6. Measured label of recommendation | 1.35 | 1.31 | 1.40 | 1.38 |
| 7. Test prints per campaign | 2.26 | 2.18 | 2.15 | 2.11 |
| 8. Filament per campaign | 2.26 | 2.18 | 2.15 | 0.39 |
| 9. False accepts | 12% | 11% | 10% | 13% |
| 10. Training | 2 x 5-fold recipe-held-out CV on 124 prints (GPU) | 3000 episodes x 5 seeds | 20000 episodes x 10 seeds | no RL training |

| Reference | success | measured label | prints | filament |
|---|---|---|---|---|
| No tuning (start recipe) | 32% | 1.98 | 1.00 | 1.00 |
| Random tuning moves | 57% | 1.47 | 4.07 | 4.07 |
| Optimal plan on CNN world (DP) | 67% | 1.33 | 2.25 | 2.25 |
| Oracle optimum (measured labels) | 76% | 1.28 | 1.91 | 1.91 |