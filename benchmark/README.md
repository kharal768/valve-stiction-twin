# HAI valve-stiction and closed-loop twin benchmark

Built on the public HAI dataset (releases 21.03, 22.04, 23.05; https://github.com/icsdataset/hai, CC BY-SA 4.0).
The raw HAI files are not redistributed; `../code/prepare_data.py` and `../code/convert_to_parquet.py` prepare them, and `../run_all.sh` regenerates every result.

| Task | Input / split | Score (`score.py`) | Reference score (this paper) |
|---|---|---|---|
| T1 stick-slip identification | OP, PV, SP per 6-h window, 23.05 files 1-4 (40 windows per valve); positions withheld | primary: MAE of fs and fd against the position-referenced values (He-model parameters identified from the logged positions, not a model-free friction value); secondary: share of windows with fs and fd within +/-0.05 %, which equals the reference's grid step | OP/PV indirect inference (LCV01): fs MAE 0.58 %, fd MAE 0.15 %; 1/40 windows with fs within +/-0.05 % |
| T2 closed-loop twin fidelity | identify on file 1 (design on file 2); simulate files 3-4 from the three set-points | mean abs log ratio of nine closed-loop statistics, files 3-4 | calibrated twin 0.118; kappa=1 twin 0.401; ideal valves 0.771 |
| T3a out-of-sample prediction | releases 21.03 and 22.04, level IAE per 6-h window | mean abs relative error | calibrated twin 0.58; no-change twin 1.28 |
| T3b recovery after interventions | 24 episodes in the 23.05 test files, 600 s from the measured state | median level RMSE; share better than tuned exponential return | calibrated twin 7.7 mm, 0.54; kappa=1 twin 7.0 mm, 0.38 |

`splits.json` lists files, windows and episodes. The reference files are not included in the repository: `python make_reference.py`,
run in this folder, generates them from `../results/` (created by `../run_all.sh`). It writes `reference/` with the reference values
(`T1_truth.csv`, `T2_plant.csv`, `T3a_plant.csv`, `T3b_baselines.csv`) and `reference_scores.json`, and `reference_submissions/` with
the reference results in the submission format. Then score a submission with `python score.py T2 my.csv`.

Note on T1 reference: the reference fs, fd are parameters of He's stick-slip model estimated from logged positions. A Karnopp force-balance valve fitted to the same positions has a static band of 0.70 % and a Coulomb band of 0.06 % (paper, Supplementary Table S1). Methods returning a different model's parameters should be mapped to He's model before scoring. Additional reference baselines (ellipse fitting, K-means moving window, default and tuned on file 1) are in reference/reference_scores.json.
