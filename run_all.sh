#!/usr/bin/env bash
# Regenerates every result file and figure from the HAI data (prepare the data first; see README.md).
# Steps run in dependency order.
set -euo pipefail
cd "$(dirname "$0")/code"
PY=${PYTHON:-python3}

# Data preparation
$PY convert_to_parquet.py

# Position-referenced stick-slip identification and sensitivity
$PY stiction_identification.py; $PY sensitivity_table.py; $PY data_checks.py
$PY positioner.py

# Identification chain and behavioural calibration of the three-loop twin
$PY twin.py; $PY inflow_phys.py; $PY level_identification.py; $PY pressure_identification.py; $PY outflow_ident.py; $PY controller_identification.py
$PY calibration_objective.py 3; $PY calibration_objective.py 1
$PY calib_select.py
$PY -c "import json;s=json.load(open('../results/calib_selected.json'));c=json.load(open('../results/three_loop_calibration_lag3.json'));c.update(kappa=s['kappa'],alpha=s['alpha'],obj=s['mismatch_file1'],rule=s['rule']);json.dump(c,open('../results/three_loop_calibration_lag3.json','w'),indent=1)"
$PY closed_loop_fidelity.py
$PY calibrate_two_loop.py; $PY two_loop_fidelity.py

# Compensator and retuning designs, cross-twin tests, harmonic balance
$PY compensation_design.py
$PY df_retune.py; $PY design_ki.py
$PY cross_twin_tests.py
$PY describing.py
$PY delay_test.py; $PY kappa_check.py
for p in rootcause threshold kappa_ens cvar_weight onestep tags; do $PY robustness_checks.py $p; done
$PY physics_valve.py
$PY restricted_designs.py
$PY cross_twin_tests.py; $PY robustness_checks.py kappa_ens   # again, so that these include the restricted design
$PY published_compensator_tests.py A; $PY published_compensator_tests.py B; $PY published_compensator_rows.py
$PY twomove_selfreg_check.py
$PY disturbance.py; for p in fidelity fixed redesign stability; do $PY disturbance_test.py $p; done

# Release comparison (natural experiment)
$PY releases.py; $PY prospective.py; $PY release_factorial4.py; $PY release_factorial6.py; $PY gain_spread.py; $PY predictive_interval.py

# Interventions recorded in the plant
$PY attacks.py; $PY intervention.py; $PY recovery.py; $PY label_sensitivity.py; $PY valve_range.py

# OP/PV-only identifiability and stiction-detection baselines
$PY opv_identifiability.py; for s in synth:11 synth:12 1 2 3 4; do $PY opv_indirect_inference.py $s; done; $PY he_index.py; $PY he_index_check.py
(cd ../benchmark && $PY make_reference.py)   # T1 reference per window, needed by the baselines below
$PY alternative_calibration.py; $PY opv_inference_windows.py 0 1; $PY ellipse_baseline.py; $PY kmeans_baseline.py; $PY daiguji_retune.py; $PY step_robust.py; $PY tune_detectors.py
$PY figs.py
(cd ../benchmark && $PY make_reference.py)   # benchmark reference scores

# Further baselines, statistics and ablations
$PY simc_baseline.py; $PY window_counts.py; $PY window_length.py; $PY alpha_sens.py
$PY statistics_compensation.py
$PY ablation_ident_twin.py
$PY ablation_comp.py a; $PY ablation_comp.py b1; $PY ablation_comp.py b2
$PY robustness_conditions.py a; $PY robustness_conditions.py b; $PY robust_noise_matched.py
$PY direct_band.py; $PY direct_band_designs.py; $PY detection_only.py; $PY trained_detector.py; $PY indirect_fine.py
$PY data_driven_twin.py; $PY ablation_extra.py
$PY joint_calib_grid.py; $PY kappa_joint_grid_results.py mismatch_file2; $PY kappa_joint_grid_results.py sum
$PY disturbance_acf.py; $PY setpoint_effect.py; $PY window_inference.py; $PY ellipse_karnopp.py
$PY kmeans_selfreg_check.py; $PY stepresp_selfreg_check.py
$PY release_2007.py; $PY prospective_2007.py; $PY predictive_interval_2007.py; $PY trial_power.py
$PY margins_loadstep.py; $PY no_model_baselines.py

# Sources of the calibration factor and valve-model variants
$PY friction_variation.py
$PY narx_twin.py
$PY kappa_sources.py
$PY kappa_series.py
$PY dcs_controllers.py
$PY backlash_check.py

# Confirmation on held-out recordings of releases 20.07, 21.03 and 22.04, and follow-up analyses
$PY heldout_confirmation.py fitvalves; $PY heldout_confirmation.py screen; $PY heldout_confirmation.py run; $PY heldout_confirmation.py stats
$PY heldout_followup.py dependence gains regularity magnitude reversals transfer
$PY reversal_overshoot_model.py fit closed releases

# Unit tests
(cd .. && $PY -m pytest -q tests)
