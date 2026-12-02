# R/data — data dictionary

Canonical tidy data of the MA-SPO reproduction, extracted from the original experiment archive. Set MASPO_ARCHIVE to the archive root for raw extraction. The dictionary and index also rebuild from the bundled summaries.

```
python renewal/data/src/build_data.py   # data files + manifest.json
python renewal/data/src/build_docs.py   # this file and experiments_index.json
```

Conventions
- CSV: UTF-8, comma-separated, header row, `.` decimal, empty cell = not available. JSON: UTF-8.
- Percentages end in `_pct` (0-100), differences in percentage points `_pp`, counts per battle `_per_battle`.
- `sim` = `jax` (our JAX port, GPU) or `jsbsim` (JSBSim, CPU). `size` = n of an n-vs-n battle. JAX Table I = 1000 battles; JSBSim = 300/200/100 battles (3v3/5v5/10v10).
- Families (`family`): HH = MA-SPO public-code update, RL = MA-SPO RLlib-style update, PPO / PPO_RL = MA-PPO, MARS, FC (flat), C0-V1, D1a, D1bFT, D1b, ... — see `t1_families.csv`. The 28+28 paper-protocol commanders are HH (8) + RL (20) and PPO (8) + PPO_RL (20); the October 16 are HH s1-8 + RL s1-8.
- 'Beyond reproduction' files (`dev_*`, `ens_*`, `plan_*`, `train_*`, `safe_*`) are test-time additions or training changes, not part of MA-SPO; keep them separate from the reproduction.
- Sources: `ORIG/06_결과_요약데이터/<file>:<key>` (original archive summaries), `numbers.json:<key>` (347 verified numbers, also flattened in `numbers_flat.csv`), raw result files under `ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4`.
- Experiment-level summary with key numbers: `experiments_index.json`.

## Files by topic

- **Provenance**: `numbers_flat.csv`
- **The target paper**: `paper_reported.csv`
- **Table I reproduction**: `t1_runs.csv`, `t1_families.csv`, `t1_family_summary.csv`, `t1_spo_vs_ppo.csv`, `duel_variants.csv`
- **Simulator equivalence**: `s2s_pairs.csv`, `s2s_summary.csv`, `s2s_skill_pairs.csv`, `s2s_training_equivalence.csv`, `s2s_divergence.csv`, `s2s_steps.csv`, `s2s_fdm_errors.csv`, `s2s_subsets.csv`
- **Speed and cost**: `speed_numbers.csv`, `speed_table.csv`, `speed_skill_jobs.csv`
- **Seeds**: `seed_stage_curves.csv`
- **Learning curves**: `curve_commander_training.csv`, `curve_commander_training_summary.csv`, `curve_skill_l1.csv`, `l2fix_curves.csv`
- **Causes of differences**: `t1_update_style.csv`, `t1_update_ablation.csv`, `ammo_per_commander.csv`, `ammo_trained_unlimited.csv`, `ammo_measure.csv`, `crash_diagnosis.csv`, `crash_loss_causes.csv`, `crash_vs_win.csv`, `crash_corr.csv`, `teamsize_per_commander.csv`, `teamsize_summary.json`, `teamsize_attrition_model.csv`
- **Option choices**: `option_by_size.csv`, `option_3v3_family.csv`, `optcond_bins.csv`, `optcond_groups.csv`, `optcond_overall.csv`
- **Fine-tuning runs and specification gaming**: `ft_runs.csv`, `d1b_decomposition.csv`, `d1b_ammo.csv`
- **Cross-play league**: `xp_pairs.csv`, `xp_matrix.csv`, `xp_ratings.csv`, `xp_family_scores.csv`, `xp_summary.json`
- **Generalization**: `fresh_conditions.csv`, `fresh_heldout_opponents.csv`
- **Beyond reproduction: test-time additions**: `safe_skill_1v1.csv`, `safe_commanders.csv`, `dev_per_commander_jax.csv`, `dev_per_commander_jsbsim.csv`, `dev_accounting_jax.csv`, `dev_family_jax.csv`, `dev_family_jsbsim.csv`, `dev_geofence.csv`, `dev_crash_diag.csv`, `dev_rule_commander.csv`, `dev_shield_stage1.csv`, `dev_shield_trained.csv`, `ens_ensemble.csv`, `plan_per_commander.csv`, `plan_pairs.csv`, `plan_battles_jsbsim.csv`, `plan_checks.csv`, `plan_summary.json`
- **Beyond reproduction: training changes**: `train_arms.csv`, `train_per_commander.csv`, `train_paired.csv`, `train_same_seed.csv`, `train_scratch_pool.csv`, `train_long_battle_seeds.csv`
- **Audit**: `audit_n1_n13.csv`
- **Scale**: `scale.json`

## Provenance

### `numbers_flat.csv` (csv, 347 rows)

The 347 verified numbers of the original project (numbers.json), one row per key, value as JSON. Sections: A paper claims, B speed/cost, C simulator equivalence, D Table I, E loss causes, F planner & devices, G training changes, H implementation details (ammo, gaming), I README cross-checks, Z run info.

Source: ORIG/06_결과_요약데이터/numbers.json (same content as numbers.md)

| column / key | description |
|-|-|
| `key` | numbers.json key (cite as numbers.json:<key>) |
| `section` | first letter of the key |
| `value_json` | value, JSON-encoded |
| `definition_ko` | definition (Korean, original) |
| `source` | original source file/line of the number |
| `calculation` | how it was computed (Korean) |

## The target paper

### `paper_reported.csv` (csv, 13 rows)

Values reported by the target paper (Selmonaj et al., arXiv:2510.11474): Table I W/D/L and option shares, L4-vs-L3 duel, opponent strategy mixes. Re-read from the PDF text on 2026-12-02.

Source: ORIG/05_원논문과_초기자료/paper_arXiv_2510.11474.pdf; ORIG/06_결과_요약데이터/numbers.json:A.paper.*

| column / key | description |
|-|-|
| `quantity` | table1 / duel_L4_vs_L3 / opponent_mix_training / opponent_mix_evaluation |
| `model` | model / policy |
| `size` | n of n-vs-n (duel: 1) |
| `airframe` | F-16 / A-4 (duel only) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `attack_pct` | share of attack option (%) (Table I: mean option activation; opponent mix: probability) |
| `engage_pct` | share of engage option (%) |
| `defend_pct` | share of defend option (%) |
| `source` | ORIG-relative source file (and key) of the row |

## Table I reproduction

### `t1_runs.csv` (csv, 555 rows)

Table I evaluation of every commander (all families incl. fine-tuning runs, baselines, ablations), per simulator and battle size: W/D/L, kills and losses per battle, self-crashes, option shares. JAX: 1000 battles, JSBSim: 300/200/100 battles; Table I opponents (scripted 70/20/10), horizon 1000 commander steps.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/table1_{jax,jsbsim}_[x_]<tag>_<n>v<n>.json 'summary' (+ 'episodes' for JSBSim crash counts); run families from ORIG/06_결과_요약데이터/final.json:fam.*.tags (+ SAFE, AMMORAND)

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `battles` | number of evaluated battles (episodes) |
| `ammo_bursts` | cannon bursts per aircraft in this evaluation (10 = public-code rule, 1000 = unlimited); JAX only |
| `mutual_pct` | battles ending with both teams destroyed (%), counted inside win/draw/loss as in HHMARL |
| `kills_per_battle` | opponent aircraft destroyed per battle (shot down by us + opponent self-crashes) |
| `own_losses_per_battle` | own aircraft lost per battle (shot down + self-crash) |
| `own_self_crash_per_battle` | own aircraft lost to self-inflicted crashes (altitude/map/overload) per battle |
| `own_shot_down_per_battle` | own aircraft shot down per battle |
| `opp_self_crash_per_battle` | opponent aircraft lost to self-inflicted crashes per battle |
| `mean_len_cmd_steps` | mean battle length (commander steps of 1.5 s) |
| `attack_share_pct` | share of commander decisions choosing the attack skill (%) |
| `engage_share_pct` | share choosing engage (%) |
| `defend_share_pct` | share choosing defend (%) |
| `source` | ORIG-relative source file (and key) of the row |
| `in_main28` | 1 = one of the 28+28 paper-protocol MA-SPO/MA-PPO commanders |
| `in_orig16` | 1 = one of the October 16+16 (public s1-8 + RLlib s1-8) |

### `t1_families.csv` (csv, 23 rows)

Run families (codes used throughout R/data): algorithm, update style, training recipe, labels (EN/KO), seeds.

Source: ORIG/06_결과_요약데이터/final.json:fam.*.tags; labels from ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/report_v4/seed_dashboard/data.json (methods) and TMLR tab:fair

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `training` | how the commanders were trained |
| `label_en` | English label |
| `label_ko` | Korean label |
| `n_seeds` | number of commanders (seeds) |
| `tags` | space-separated run tags |
| `notes` | remarks |

### `t1_family_summary.csv` (csv, 159 rows)

Table I summary per family/group, simulator and size: mean W/D/L over commanders (seeds), s.d., range. SPO_ALL28 / PPO_ALL28 = the 28 paper-protocol commanders per algorithm (8 public + 20 RLlib-style); *_ORIG16 = the October 16 (public s1-8 + RLlib s1-8).

Source: derived from t1_runs.csv (same formulas as report_v4/final_figures.py and numbers.json D.t1.*)

| column / key | description |
|-|-|
| `group` | family code or pooled group (SPO_ALL28, SPO_ORIG16, RL_S1_8, RL_S9_20, PPO_ALL28, ...) |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `n_commanders` | number of commanders (seeds) |
| `win_mean` | mean win rate over commanders (%) |
| `draw_mean` | mean draw rate (%) |
| `loss_mean` | mean loss rate (%) |
| `win_sd` | sample s.d. of win rate over commanders (pp) |
| `win_min` | lowest commander win rate (%) |
| `win_max` | highest commander win rate (%) |
| `win_median` | median commander win rate (%) |
| `own_self_crash_mean` | mean own self-crashes per battle |
| `battles_per_commander` | battles per commander |

### `t1_spo_vs_ppo.csv` (csv, 38 rows)

MA-SPO minus MA-PPO Table I win-rate differences (pp) with Welch 95% CI and permutation p, for several seed scopes, both simulators and sizes. Paper: +2/+5/+3 pp.

Source: ORIG/06_결과_요약데이터/numbers.json:D.spo_minus_ppo.*, D.rl_new_pairs.*; ORIG/06_결과_요약데이터/final.json:cmp_spo_ppo

| column / key | description |
|-|-|
| `scope` | seed scope (ALL28, ORIG16, RL20, FINAL_HH, FINAL_RL, FINAL_ALL, RL_NEW_S9_20) |
| `description` | what is compared |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `diff_pp` | mean(MA-SPO) - mean(MA-PPO) win rate (pp) |
| `ci95_lo` | Welch 95% CI lower (pp) |
| `ci95_hi` | Welch 95% CI upper (pp) |
| `p_perm` | two-sided permutation p (string; '< 5e-06' = no permutation as extreme) |
| `n_spo` | MA-SPO commanders |
| `n_ppo` | MA-PPO commanders |
| `spo_mean` | MA-SPO mean win (%) |
| `ppo_mean` | MA-PPO mean win (%) |
| `spo_sd` | MA-SPO s.d. (pp) |
| `ppo_sd` | MA-PPO s.d. (pp) |
| `source` | ORIG-relative source file (and key) of the row |

### `duel_variants.csv` (csv, 16 rows)

L4-vs-L3 attack-skill duel (one-on-one), outcome for the L4 skill under the paper, the HHMARL duel script in JSBSim, and six JAX protocol variants (crash rules on one or both sides, sides swapped, 10x horizon).

Source: ORIG/06_결과_요약데이터/thesis_data.json:duel_jax; ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/duel_cannon_*_jaxv4.json; paper p.5

| column / key | description |
|-|-|
| `airframe` |  |
| `variant` | variant code |
| `label` | description |
| `win_incl_mutual_pct` | L4 win incl. mutual kills (%) (HHMARL counts mutual kills as wins, N13) |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `mutual_pct` | mutual kills (%) |
| `l4_shot_pct` | L4 shot down (%) |
| `l4_crash_pct` | L4 crashed (%) |
| `l3_shot_pct` | L3 shot down (%) |
| `l3_crash_pct` | L3 crashed (%) |
| `mean_len_steps` | mean duel length (low-level steps of 0.1 s) |
| `battles` | number of evaluated battles (episodes) |
| `source` | ORIG-relative source file (and key) of the row |

## Simulator equivalence

### `s2s_pairs.csv` (csv, 435 rows)

Step 4 of the equivalence: the same commander evaluated in JAX (1000 battles) and JSBSim (300/200/100), 435 commander-size pairs (145 commanders), with the Agresti-Caffo standardized difference.

Source: ORIG/06_결과_요약데이터/sim2sim_pairs.csv; trained_in from ORIG/06_결과_요약데이터/evidence.json:commander_pairs; z derived (evidence_analysis.py formula)

| column / key | description |
|-|-|
| `commander` | result-file tag ('x_' prefix = runs_hier_v4x) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `trained_in` | simulator the commander was trained in |
| `jax_win_pct` | win rate in JAX (%) |
| `jsbsim_win_pct` | win rate in JSBSim (%) |
| `jsbsim_minus_jax_pp` | JSBSim - JAX (pp) |
| `jax_battles` | JAX battles |
| `jsbsim_battles` | JSBSim battles |
| `baseline` | 1 = one of the 56 baseline MA-SPO/MA-PPO commanders |
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `family` | run-family code (see t1_families.csv) |
| `seed` | training seed number |
| `results_dir` | result folder |
| `z_agresti_caffo` | (p_JSBSim - p_JAX) / s.e. with Agresti-Caffo s.e. (expected ~N(0,1) under equivalence) |

### `s2s_summary.csv` (csv, 8 rows)

Equivalence statistics of step 4 (JSBSim - JAX win/draw/loss differences) for all 435 pairs, by size, JAX-trained only, and for 58 skill pairs: mean difference, CIs, TOST margin, standardized-difference moments, chi-square test.

Source: ORIG/06_결과_요약데이터/evidence.json (commanders, commanders_jax_trained_only, commanders_by_size, commanders_draw, commanders_loss, skills)

| column / key | description |
|-|-|
| `subset` | which pairs |
| `pairs` | number of pairs |
| `mean_diff_pp` | mean JSBSim - JAX (pp; skills: kill-rate pp) |
| `tost_margin_pp` | smallest symmetric margin accepted by TOST at alpha=0.05 (= max /90% CI bound/) |
| `mean_abs_diff_pp` | mean /difference/ (pp) |
| `sd_diff_pp` | s.d. of differences (pp) |
| `z_mean` | mean standardized difference |
| `z_sd` | s.d. of standardized differences |
| `outside_95` | pairs with /z/ > 1.96 |
| `expected_outside_95` | expected under N(0,1) |
| `chi2` | sum of z^2 |
| `chi2_df` | degrees of freedom |
| `chi2_p` | p of the chi-square test (all differences = sampling noise) |
| `ci95_lo` | 95% CI of the mean difference, lower |
| `ci95_hi` | upper |
| `ci90_lo` | 90% CI lower |
| `ci90_hi` | 90% CI upper |

### `s2s_skill_pairs.csv` (csv, 58 rows)

58 skill policies evaluated in both simulators (kill rate for attack skills, task metric otherwise; evidence_analysis.py skill_metric).

Source: ORIG/06_결과_요약데이터/evidence.json:skill_pairs

| column / key | description |
|-|-|
| `skill_run` | skill run (task_level_airframe_seed) |
| `trained_in` | simulator trained in |
| `metric_jax` | task metric in JAX (fraction) |
| `metric_jsbsim` | same metric in JSBSim |
| `jsbsim_minus_jax` | difference |

### `s2s_training_equivalence.csv` (csv, 45 rows)

Step 5: training outcomes in each simulator (attack skills L1, 3 seeds each; commanders after 2M steps, 3 JSBSim-trained vs 8 JAX-trained).

Source: ORIG/06_결과_요약데이터/evidence.json:training_equivalence

| column / key | description |
|-|-|
| `experiment` | skill_cannon_L1_<airframe> / commander_2M_<n>v<n> |
| `trained_in` | jsbsim / jax |
| `replicate` | seed index |
| `value` | outcome of that run |
| `unit` | unit of value |
| `diff_jsbsim_minus_jax` | mean difference |
| `perm_p` | two-sided permutation p |
| `min_detectable_diff_80pct` | minimum detectable difference at 80% power |

### `s2s_divergence.csv` (csv, 14400 rows)

Trajectory divergence of chaotic flight (fig. sim2sim a): running maximum of the 3-D separation between JAX and JSBSim, and between JSBSim and itself perturbed by 1e-9 ft/s, 6 random-control flights x 60 s per airframe, sampled every 0.1 s.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_evidence/divergence_{f16,A4}.npz (tests/divergence_growth.py); running max derived as paper_figures.py

| column / key | description |
|-|-|
| `airframe` | F-16 / A-4 |
| `series` | which pair of trajectories |
| `run` | initial-condition index (0-5) |
| `t_s` | time (s) |
| `sep_running_max_ft` | largest 3-D separation so far (ft), floored at 1e-12 |
| `altitude_ft` | JSBSim altitude at t (ft) ('alt' array) |

### `s2s_steps.csv` (csv, 17 rows)

The five-step simulator-equivalence evidence in one table (one row per reported number).

Source: ORIG/06_결과_요약데이터/numbers.json:C.*, evidence.json; step 3 from TMLR text

| column / key | description |
|-|-|
| `step` | 1-5 |
| `step_name` | name of the step |
| `metric` | what is measured |
| `value` | value |
| `unit` | unit |
| `source` | ORIG-relative source file (and key) of the row |

### `s2s_fdm_errors.csv` (csv, 6 rows)

Step 1: largest absolute JAX-JSBSim error per state variable over 10 short flights (units of the JSBSim property: ft, ft/s, rad, psf, lbf).

Source: numbers.json:C.fdm.max_err_by_var

| column / key | description |
|-|-|
| `variable` | JSBSim property |
| `max_abs_error` | max /JAX - JSBSim/ |

### `s2s_subsets.csv` (csv, 4 rows)

Equivalence statistics for subsets of commanders (all 435 pairs; the 32 baseline commanders; all 56 baselines; the October report's 126 pairs).

Source: numbers.json:C.sim2sim.*

| column / key | description |
|-|-|
| `subset` | all / base16x2 / base_all / oct_2026_10_20 |
| `pairs` | pairs |
| `commanders` | commanders |
| `mean_diff_pp` | mean JSBSim - JAX (pp) |
| `sd_pp` | s.d. (pp) |
| `ci95_lo` | 95% CI lower |
| `ci95_hi` | upper |
| `tost_pp` | TOST margin (+-pp) |
| `outside95` | pairs outside 95% (expected) |
| `chi2_p` | chi-square p |
| `source` | ORIG-relative source file (and key) of the row |

## Speed and cost

### `speed_numbers.csv` (csv, 45 rows)

All speed / compute-cost numbers of numbers.json (section B).

Source: numbers.json:B.*

| column / key | description |
|-|-|
| `key` | numbers.json key |
| `value_json` | value (JSON) |
| `definition_ko` | definition (Korean) |
| `source` | original source (truncated) |

### `speed_table.csv` (csv, 14 rows)

Wall-clock cost of the two implementations (the TMLR speed table plus supporting measurements).

Source: numbers.json:B.*; TMLR main.tex tab:speed

| column / key | description |
|-|-|
| `task` | task |
| `platform` | implementation / hardware |
| `value` | value |
| `unit` | unit |
| `source` | ORIG-relative source file (and key) of the row |

### `speed_skill_jobs.csv` (csv, 24 rows)

Skill-training throughput per job: public HHMARL code with JSBSim on CPU (wall time of the .done record; L4 jobs resumed from a checkpoint have no wall time) vs our JAX port (median logged steps/s of the same job).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/HHMARL_AirCombat/repro/state_spec4/*.done; ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/runs_v4/*/train_log.jsonl

| column / key | description |
|-|-|
| `job` | task_level_airframe |
| `task` | cannon (attack) / track (engage) / escape (defend) |
| `level` | L1-L4 |
| `airframe` | f16 / A4 |
| `cpu_minutes` | CPU wall time of the 30M-step level (min) |
| `cpu_steps_per_s` | CPU steps/s per job |
| `jax_median_steps_per_s` | JAX median steps/s of the same job |
| `source` | ORIG-relative source file (and key) of the row |

## Seeds

### `seed_stage_curves.csv` (csv, 385 rows)

Table I 3v3 win rate (JAX, 1000 battles) measured on the commander snapshots every 5M steps, one series per seed (public-code seed 1 'maspo' has no snapshots).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/table1_jax_x_<run>_<M>M_3v3.json (30M point: the final Table I file)

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `step_M` | commander training steps (millions) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `source` | ORIG-relative source file (and key) of the row |

## Learning curves

### `curve_commander_training.csv` (csv, 13485 rows)

Commander training curves (paper Fig. 5 analogue): mean episode reward per aircraft and kills minus losses per training battle (100 commander steps), moving mean over 25 log records, on a 0.125M-step grid. FC-SPO's x axis is low-level steps.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/runs_hier_v4{,x}/<run>/train_log.jsonl (smoothing as paper_figures.py)

| column / key | description |
|-|-|
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `step_M` | training samples (M commander steps; FC-SPO: M low-level steps) |
| `mean_ep_reward` | mean episode reward per aircraft (smoothed) |
| `net_kills` | kills - losses per episode (smoothed) |

### `curve_commander_training_summary.csv` (csv, 685 rows)

Per-algorithm summary of the commander training curves: mean and interquartile range over seeds (28 MA-SPO, 28 MA-PPO, 1 FC-SPO); only grid steps covered by every run (logs end at 29.875M; the 30.0M grid point has a single run).

Source: derived from curve_commander_training.csv

| column / key | description |
|-|-|
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `step_M` |  |
| `n_runs` | runs with data at this step |
| `reward_mean` | mean of smoothed reward |
| `reward_q25` | 25th percentile |
| `reward_q75` | 75th percentile |
| `net_kills_mean` | mean kills-losses |
| `net_kills_q25` | 25th pct |
| `net_kills_q75` | 75th pct |

### `curve_skill_l1.csv` (csv, 1371 rows)

L1 skill training with SPO vs PPO (paper Fig. 4 analogue; one run per algorithm and skill), mean episode reward, moving mean over 15 log records.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/runs_v4/<task>_L1_<airframe>/train_log.jsonl (SPO), runs_v4_ppoL1/... (PPO)

| column / key | description |
|-|-|
| `skill` | attack / engage / defend |
| `task` | cannon / track / escape (code names) |
| `airframe` | F-16 / A-4 |
| `algo` | SPO / PPO |
| `step_M` | training samples (M low-level steps) |
| `mean_ep_reward` | mean episode reward (smoothed) |

### `l2fix_curves.csv` (csv, 6356 rows)

Level-2 collapse of continuous-action skills and the three fixes: per training log record, crash / kill / killed rates per episode and reward, raw and with a centred 7-record moving mean (as fig. l2fix).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/{runs_v4_collapsed, runs_v4_tc_L2_collapsed, runs_v4_cont_L2L4, runs_v4}/<task>/train_log.jsonl

| column / key | description |
|-|-|
| `variant` | run folder |
| `variant_label` | what was fixed |
| `task` | skill run |
| `step_M` | training step of the log record (M; as logged) |
| `agent_crashed` | fraction of episodes ending in an own crash |
| `opp_killed` | fraction with the opponent shot down |
| `agent_killed` | fraction with our skill shot down |
| `mean_ep_reward` | mean episode reward |
| `agent_crashed_smooth7` | centred 7-record moving mean |
| `opp_killed_smooth7` | same for opp_killed |

## Causes of differences

### `t1_update_style.csv` (csv, 30 rows)

Commander update style: RLlib-style minus public-code MA-SPO Table I win rate (pp) with 1, 3, 5, 8 and 8-vs-20 seeds per variant (the +17 pp one-seed effect shrinks to +6.4 pp in JAX 3v3).

Source: ORIG/06_결과_요약데이터/final.json:cmp_rl_hh, cmp_rl_hh5; numbers.json:D.rllib_minus_public.*; 1- and 3-seed rows derived from t1_runs.csv

| column / key | description |
|-|-|
| `scope` | RL1_vs_HH1 / RL3_vs_HH3 / RL5_vs_HH5 / RL8_vs_HH8 / RL20_vs_HH8 |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `diff_pp` | mean RLlib - mean public (pp) |
| `t` | Welch t |
| `ci95_lo` | Welch 95% CI lower |
| `ci95_hi` | Welch 95% CI upper |
| `p_perm` | two-sided permutation p |
| `n_rllib` | RLlib-style commanders |
| `n_public` | public-code commanders |
| `derived` | 1 = computed here from t1_runs.csv |
| `source` | ORIG-relative source file (and key) of the row |

### `t1_update_ablation.csv` (csv, 12 rows)

Single-factor ablation of the update style (one seed each, JAX Table I): public-code vs per-policy minibatch only vs per-policy critic only vs full RLlib-style.

Source: t1_runs.csv (ORIG/06_결과_요약데이터/final.json:fam.ABL_MB/ABL_CR)

| column / key | description |
|-|-|
| `variant` | update variant |
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `source` | ORIG-relative source file (and key) of the row |

### `ammo_per_commander.csv` (csv, 132 rows)

The undocumented ammunition rule (N2): the same commanders evaluated with the public code's 10 cannon bursts per aircraft and with unlimited ammunition (1000 bursts, both teams), JAX 1000 battles. October evaluation: covers public-code MA-SPO s1-8, RLlib-style s1-8, X, C0, D1b, MA-PPO public s1-8 (s3 missing) and RLlib s1-8, the always-attack rule; plus AMMORAND (D1b trained with a random burst limit).

Source: ORIG/06_결과_요약데이터/final.json:ammo; ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/ammo1000_jax_*.json; 10-burst values from t1_runs.csv

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_10bursts_pct` | win rate with 10 bursts per aircraft (%) |
| `draw_10bursts_pct` | draw (%) |
| `loss_10bursts_pct` | loss (%) |
| `win_unlimited_pct` | win rate with unlimited ammunition (%) |
| `draw_unlimited_pct` | draw (%) |
| `loss_unlimited_pct` | loss (%) |
| `source` | ORIG-relative source file (and key) of the row |

### `ammo_trained_unlimited.csv` (csv, 12 rows)

Commanders trained with unlimited ammunition, evaluated with unlimited ammunition and with 10 bursts (the evaluation rule decides the score).

Source: ORIG/06_결과_요약데이터/final.json:fam.AMMO_BASE/AMMO_D1B, ammo.<tag>@10

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_unlimited_pct` | win with unlimited ammunition (%) |
| `win_10bursts_pct` | win with 10 bursts (%) |
| `draw_10bursts_pct` |  |
| `loss_10bursts_pct` |  |
| `source` | ORIG-relative source file (and key) of the row |

### `ammo_measure.csv` (csv, 24 rows)

Measurement runs for N1 (skill distance normalization 50 km: 'rel50') and N2 (ammunition: 'ammo1000'): ammunition use, share of aircraft out of ammunition at the end, crashes, kills (JAX, 3v3 and 10v10).

Source: ORIG/06_결과_요약데이터/final.json:measure

| column / key | description |
|-|-|
| `commander` | who plays |
| `code` | commander code |
| `condition` | base / rel50 / ammo1000 / rel50_ammo1000 |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `bursts_own_per_battle` | cannon bursts used by our team per battle |
| `bursts_opp_per_battle` | bursts used by the opponents |
| `own_out_of_ammo_pct` | our aircraft out of ammunition at the end (%) |
| `opp_out_of_ammo_pct` | opponent aircraft out of ammunition (%) |
| `own_self_crash_per_battle` |  |
| `opp_self_crash_per_battle` |  |
| `own_losses_per_battle` |  |
| `own_shot_down_per_battle` |  |
| `kills_per_battle` |  |
| `mean_len_cmd_steps` |  |
| `source` | ORIG-relative source file (and key) of the row |

### `crash_diagnosis.csv` (csv, 42 rows)

Crash diagnosis per battle (3v3 and 10v10): own and opponent losses split into shot down vs self-crash causes (floor 2.5 km, ceiling 10 km, map boundary, 9 g overload, diverged, unexplained), crash times, crashes by active skill. 'cpu300_*' = 300 battles on CPU (the fig. crash rows); 'gpu_*' with different skill libraries (runs_v4 = original skills, runs_v4lf / lf2lib_lf2 / lf2alt = safer attack skills; cf16cA4 = attack skills replaced, tf16tA4ef16eA4 = all six skills replaced).

Source: ORIG/06_결과_요약데이터/final.json:crash (from ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/crashdiag/*.json)

| column / key | description |
|-|-|
| `key` | final.json key |
| `platform` | where the evaluation ran |
| `commander` | our team |
| `variant` | evaluation variant / skill library |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `kills_per_battle` |  |
| `own_losses_per_battle` |  |
| `own_shot_down_per_battle` |  |
| `own_self_crash_per_battle` |  |
| `opp_self_crash_per_battle` |  |
| `opp_shot_by_us_per_battle` | opponents shot down by our team = kills - opponent self-crashes |
| `mean_len_cmd_steps` |  |
| `own_crash_diverged_per_battle` | numerical divergence |
| `own_crash_boundary_per_battle` | leaving the map |
| `own_crash_overload_per_battle` | over 9 g |
| `own_crash_floor_per_battle` | own crashes below the 2.5 km floor per battle |
| `own_crash_ceiling_per_battle` | above the 10 km ceiling |
| `own_crash_unexplained_per_battle` | no cause found |
| `opp_crash_diverged_per_battle` |  |
| `opp_crash_boundary_per_battle` |  |
| `opp_crash_overload_per_battle` |  |
| `opp_crash_floor_per_battle` |  |
| `opp_crash_ceiling_per_battle` |  |
| `opp_crash_unexplained_per_battle` |  |
| `own_crash_during_attack_per_battle` | own crashes while flying the attack skill (similar for engage/defend) |
| `own_crash_during_engage_per_battle` |  |
| `own_crash_during_defend_per_battle` |  |
| `own_crash_time_q1_s` |  |
| `own_crash_time_median_s` | median time of own crashes in the battle (s) |
| `own_crash_time_q3_s` |  |
| `option_attack_pct` |  |
| `option_engage_pct` |  |
| `option_defend_pct` |  |
| `source` | ORIG-relative source file (and key) of the row |

### `crash_loss_causes.csv` (csv, 30 rows)

Own-loss accounting (verbatim copy): own losses split into self-crashes and shot down, per algorithm, seed scope (orig16 / all), simulator and size; lost battles only; opponent self-crashes; cause breakdown where diagnosed.

Source: ORIG/06_결과_요약데이터/loss_causes.csv

| column / key | description |
|-|-|
| `algo` |  |
| `scope` | orig16 (16 commanders) / all (28) / diag (diagnosed subset) |
| `sim` |  |
| `size` |  |
| `commanders` | commanders pooled |
| `battles` |  |
| `own_losses` | own aircraft lost (sum) |
| `own_self_crash` | of which self-crashes |
| `own_shot_down` | of which shot down |
| `self_crash_share_pct` | self-crash share of own losses (%) |
| `self_crash_per_battle` |  |
| `shot_down_per_battle` |  |
| `lost_battles` | battles lost |
| `lost_losses` |  |
| `lost_self_crash` |  |
| `lost_shot_down` |  |
| `lost_self_crash_share_pct` |  |
| `lost_with_any_self_crash_pct` | lost battles with >= 1 own self-crash (%) |
| `opp_self_crash_per_battle` |  |
| `cause_floor_per_battle` |  |
| `cause_ceiling_per_battle` |  |
| `cause_boundary_per_battle` |  |
| `cause_overload_per_battle` |  |
| `cause_diverged_per_battle` |  |
| `cause_unexplained_per_battle` |  |
| `seeds` | seed description (Korean) |

### `crash_vs_win.csv` (csv, 336 rows)

Per commander: Table I win rate vs own self-crashes per battle (28 MA-SPO + 28 MA-PPO, JAX and JSBSim, 3 sizes). JAX seed-1 file ('maspo') predates the crash counter (empty in JAX).

Source: subset of t1_runs.csv

| column / key | description |
|-|-|
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `own_self_crash_per_battle` |  |
| `own_shot_down_per_battle` |  |
| `source` | ORIG-relative source file (and key) of the row |

### `crash_corr.csv` (csv, 17 rows)

Correlation across commanders between Table I win rate and own self-crashes per battle, and the least-squares slope (pp of win rate per extra self-crash per battle).

Source: ORIG/06_결과_요약데이터/final.json:crash_corr; numbers.json:E.corr.*; recomputed rows

| column / key | description |
|-|-|
| `scope` | commander set |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `n_commanders` | commanders |
| `r` | Pearson r |
| `slope_pp_per_crash` | slope (pp per self-crash/battle) |
| `source` | ORIG-relative source file (and key) of the row |

### `teamsize_per_commander.csv` (csv, 28 rows)

Team-size trend per paper-protocol MA-SPO commander (trained in 3v3, evaluated unchanged at 3/5/10): win rate per size and simulator, and q = share of all aircraft losses that fall on the opponent (kills / (kills + own losses), JAX).

Source: t1_runs.csv; q from ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/table1_jax_*.json (kills_per_ep, own_losses_per_ep) as report_v4/final_figures.py

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `win_jax_3v3` | JAX win rate at 3v3 (%) (likewise 5v5, 10v10, jsbsim) |
| `win_jax_5v5` |  |
| `win_jax_10v10` |  |
| `win_jsbsim_3v3` |  |
| `win_jsbsim_5v5` |  |
| `win_jsbsim_10v10` |  |
| `kill_share_q_3v3` | q at 3v3 (likewise 5v5, 10v10) |
| `kill_share_q_5v5` |  |
| `kill_share_q_10v10` |  |

### `teamsize_summary.json` (json)

Team-size trend counts (how many of the 28 commanders decrease/increase with team size) and the attrition-model numbers: mean q per size (ours), q needed to produce the paper's 90/87/83 %, model win rate at our mean q.

Source: ORIG/06_결과_요약데이터/final.json:teamsize (recomputed counts in 'trend')

| column / key | description |
|-|-|
| `trend` | list per simulator: n, n_decreasing, n_increasing, n_10v10_gt_3v3, d10_minus_3_min/max (pp) |
| `q_mean_ours_jax` | mean kill share q per size (JAX) |
| `q_required_for_paper` | q that gives the paper's win rate |
| `model_win_at_mean_q` | P(win) of the model at our q (%) |

### `teamsize_attrition_model.csv` (csv, 273 rows)

Attrition model curve (derived, no data): probability of winning an n-vs-n battle when each loss falls on the opponent with probability q.

Source: formula of report_v4/final_figures.py p_win()

| column / key | description |
|-|-|
| `q` | kill share (probability that a loss falls on the opponent) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `p_win_pct` | model win probability (%) |

## Option choices

### `option_by_size.csv` (csv, 21 rows)

Option (skill) shares chosen by the commanders per battle size: ours (JAX Table I, mean over seeds) vs the paper's Table I.

Source: ORIG/06_결과_요약데이터/thesis_data.json:option_by_size

| column / key | description |
|-|-|
| `source_kind` | ours / paper |
| `family` | run-family code (see t1_families.csv) |
| `algo` | algorithm: MA-SPO / MA-PPO / MA-MARS / FC-SPO / rule (scripted) |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `n_commanders` | seeds averaged |
| `attack_pct` | attack share (%) |
| `engage_pct` | engage share (%) |
| `defend_pct` | defend share (%) |
| `source` | ORIG-relative source file (and key) of the row |

### `option_3v3_family.csv` (csv, 5 rows)

Mean option shares at 3v3 (JAX) per family.

Source: ORIG/06_결과_요약데이터/final.json:option_freq_3v3

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `attack_pct` | attack share (%) |
| `engage_pct` | engage (%) |
| `defend_pct` | defend (%) |

### `optcond_bins.csv` (csv, 578 rows)

When does a commander attack? Every decision of 500 Table I 3v3 battles per commander (JAX), binned by situation: distance to the nearest opponent (km), own ATA to it (deg), that opponent's ATA to us ('threat', deg; 0 = it aims at us), own altitude (km).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/optcond/<commander>_3v3.json (commander codes as in the cross-play league)

| column / key | description |
|-|-|
| `commander` | league code (HH1-5 public-code s1-5, RL1-5 RLlib s1-5, D1b1-3, X1, MARS, PPO, ATK) |
| `group` | commander group |
| `decisions_total` | decisions recorded |
| `feature` | dist_km / ata_deg / threat_deg / alt_km (fig. optcond) / bursts (bursts used by the aircraft) / own_alive / opp_alive (aircraft alive) |
| `bin_lo` | bin lower edge (scalar features: the value) |
| `bin_hi` | bin upper edge (181 deg / 100 km = open end) |
| `n` | decisions in the bin |
| `attack_share` | fraction choosing attack |
| `engage_share` | fraction engage |
| `defend_share` | fraction defend |
| `source` | ORIG-relative source file (and key) of the row |

### `optcond_groups.csv` (csv, 102 rows)

Option shares by situation pooled per commander group (decision-weighted; empty where a bin has < 200 decisions), as in fig. optcond.

Source: derived from optcond_bins.csv (paper_figures.py aggregation)

| column / key | description |
|-|-|
| `group` |  |
| `members` | commanders pooled |
| `feature` |  |
| `bin_lo` |  |
| `bin_hi` |  |
| `n` | decisions |
| `attack_pct` | attack share (%) |
| `engage_pct` | engage (%) |
| `defend_pct` | defend (%) |

### `optcond_overall.csv` (csv, 17 rows)

Overall option shares of the 17 optcond commanders (500 battles each).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/optcond/*_3v3.json:overall

| column / key | description |
|-|-|
| `commander` |  |
| `group` |  |
| `attack_share` | fraction attack |
| `engage_share` | engage |
| `defend_share` | defend |
| `decisions` | decisions |

## Fine-tuning runs and specification gaming

### `ft_runs.csv` (csv, 63 rows)

Controlled fine-tuning and opponent-randomization runs (Oct.): seed-mean Table I per simulator. C0-V1, D1a, D1b-FT fine-tune ONE 30M base (seed 1, 'maspo'), so their 3 seeds are not independent (N5); D1b, D1b+PPO are from scratch.

Source: t1_runs.csv (ORIG/06_결과_요약데이터/final.json:fam.C0..XMARS)

| column / key | description |
|-|-|
| `run` | run code (as TMLR tab:fair / fig. fair) |
| `family` | run-family code (see t1_families.csv) |
| `description` | what changed |
| `training` | recipe |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `n_seeds` | commanders |
| `win_mean` | mean win (%) |
| `draw_mean` | mean draw (%) |
| `loss_mean` | mean loss (%) |
| `win_min` | lowest seed (%) |
| `win_max` | highest seed (%) |

### `d1b_decomposition.csv` (csv, 7 rows)

How D1b wins (specification gaming): kills split into opponents shot down by us vs opponent self-crashes, own crashes, battle length; with the 10-burst rule and with unlimited ammunition (3v3).

Source: ORIG/06_결과_요약데이터/final.json:crash.cpu300_*_mean_3v3, measure.*

| column / key | description |
|-|-|
| `commander` |  |
| `condition` | evaluation rule |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `kills_per_battle` |  |
| `opp_shot_by_us_per_battle` |  |
| `opp_self_crash_per_battle` |  |
| `opp_self_crash_share_of_kills_pct` | share of eliminated opponents that crashed by themselves (%) |
| `own_self_crash_per_battle` |  |
| `own_shot_down_per_battle` |  |
| `mean_len_cmd_steps` |  |
| `source` | ORIG-relative source file (and key) of the row |

### `d1b_ammo.csv` (csv, 3 rows)

D1b (3 seeds, JAX): win rate with 10 bursts vs unlimited ammunition.

Source: numbers.json:H.d1b.win

| column / key | description |
|-|-|
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_10bursts_pct` | win with 10 bursts (%) |
| `win_unlimited_pct` | win with unlimited ammunition (%) |
| `source` | ORIG-relative source file (and key) of the row |

## Cross-play league

### `xp_pairs.csv` (csv, 400 rows)

Cross-play league (Oct.): 20 participants, 400 ordered pairs x 500 battles (3v3, JAX, Table I rules), outcome for the blue (first) commander.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/crossplay/xp_3v3_{0..3}of4.json:pairs

| column / key | description |
|-|-|
| `blue` | first-named commander (blue side) |
| `red` | second-named (red side) |
| `win` | blue win fraction |
| `draw` | draw fraction |
| `loss` | blue loss fraction |
| `mutual` | mutual destruction fraction |
| `blue_dead_per_battle` | blue aircraft lost per battle |
| `red_dead_per_battle` |  |
| `blue_shot_per_battle` | blue aircraft shot down per battle |
| `red_shot_per_battle` |  |
| `blue_crash_per_battle` | blue self-crashes per battle |
| `red_crash_per_battle` |  |
| `mean_len_cmd_steps` |  |
| `blue_attack_share` |  |
| `red_attack_share` |  |

### `xp_matrix.csv` (csv, 380 rows)

Cross-play score matrix: score of the row commander vs the column commander = wins + draws/2, averaged over both side assignments (%); ordered by Bradley-Terry Elo.

Source: derived from xp_pairs.csv (= ORIG/06_결과_요약데이터/crossplay.json:score x 100)

| column / key | description |
|-|-|
| `row` | row commander |
| `col` | column commander (opponent) |
| `score_pct` | row's score (%) |
| `row_rank` | Elo rank of row |
| `col_rank` | Elo rank of col |

### `xp_ratings.csv` (csv, 20 rows)

Cross-play participants: Bradley-Terry Elo, average score, self-play side bias, and their Table I 3v3 win rate (JAX) for the correlation figure.

Source: ORIG/06_결과_요약데이터/crossplay.json (bt_elo, avg_score, side_bias_selfplay, families, config.participants); Table I from t1_runs.csv

| column / key | description |
|-|-|
| `name` | league code |
| `family` | run-family code (see t1_families.csv) |
| `participant` | run path or rule |
| `elo` | Bradley-Terry strength on the Elo scale |
| `elo_rank` | rank (1 = strongest) |
| `avg_score` | mean score over all opponents (fraction) |
| `side_bias_selfplay` | blue-minus-red score in self-play |
| `table1_3v3_jax_win_pct` | Table I 3v3 win rate of that run (%), JAX |

### `xp_family_scores.csv` (csv, 64 rows)

Cross-play family-vs-family mean scores (fraction; diagonal 0.5, single-member self cells empty).

Source: ORIG/06_결과_요약데이터/crossplay.json:family_scores

| column / key | description |
|-|-|
| `row_family` | row family |
| `col_family` | column family |
| `score` | mean score of the row family |

### `xp_summary.json` (json)

Cross-play league summary: size, Table I-vs-Elo rank correlation, family Elo-gap tests [gap, p], intransitive triples, side bias.

Source: ORIG/06_결과_요약데이터/crossplay.json; correlations recomputed

| column / key | description |
|-|-|
| `family_tests_elo_gap_p` | {test: [Elo gap, permutation p]} |
| `intransitive_triples` | cycles with margins > 5 pp |

## Generalization

### `fresh_conditions.csv` (csv, 329 rows)

Generalization to 7 evaluation conditions never used during development (JAX, 1000 battles; October: RLlib-style seeds 1-8 only).

Source: ORIG/06_결과_요약데이터/final.json:fresh

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `condition` | condition code |
| `condition_label` | description |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `source` | ORIG-relative source file (and key) of the row |

### `fresh_heldout_opponents.csv` (csv, 350 rows)

Held-out scripted opponent mixes (uniform, defensive, 'mixed' = opponent mix drawn per battle) at several sizes (JAX).

Source: ORIG/06_결과_요약데이터/final.json:held (ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/table1heldout_jax_*, table1mixed_jax_*)

| column / key | description |
|-|-|
| `family` | run-family code (see t1_families.csv) |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `opponent` | uniform / defensive / mixed |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `source` | ORIG-relative source file (and key) of the row |

## Beyond reproduction: test-time additions

### `safe_skill_1v1.csv` (csv, 20 rows)

Safer skills: 300 s one-on-one evaluations of the L4 skills against the L4 league (JAX): crash / kill / killed rates, original vs fine-tuned variants (lf, lf2, lf2alt with the altitude potential).

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/lf/*.json, lf2/*.json (summary.agent_crashed, opp_killed, agent_killed)

| column / key | description |
|-|-|
| `skill` | attack / engage / defend |
| `airframe` |  |
| `variant` | orig / lf / lf2 / lf2alt |
| `variant_label` |  |
| `crash_pct` | episodes ending in an own crash (%) |
| `kill_pct` | episodes in which the opponent is shot down (%) |
| `killed_pct` | episodes in which our skill is shot down (%) |
| `episodes` |  |
| `horizon` | h3000 = 300 s |
| `source` | ORIG-relative source file (and key) of the row |

### `safe_commanders.csv` (csv, 9 rows)

Commanders retrained from scratch on the safer attack skills (3 seeds) vs the original-skill commanders of the same seed numbers (JAX Table I).

Source: t1_runs.csv (ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/table1_jax_x_safe_maspo_s*_30M_*.json)

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `ref_tag` | original-skill commander of the same seed |
| `ref_win_pct` | its win rate (%) |
| `ref_draw_pct` |  |
| `ref_loss_pct` |  |

### `dev_per_commander_jax.csv` (csv, 207 rows)

Test-time devices (beyond reproduction, no retraining): each of the 16 October commanders (+3 commanders trained with the shield, 'shield_rllib_s*') on the same 500 Table I 3v3 battles in JAX with each device/condition.

Source: ORIG/06_결과_요약데이터/improve_summary.json:commanders

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `commander` | public sK / RLlib sK |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `condition` | device code |
| `condition_label` | English label |
| `condition_label_ko` | Korean label |
| `win_pct` | win rate (%) = all opponents destroyed |
| `draw_pct` | draw rate (%) = neither side destroyed |
| `loss_pct` | loss rate (%) = all own aircraft destroyed |
| `own_self_crash_per_battle` |  |
| `opp_self_crash_per_battle` |  |
| `attack_share_pct` | attack option share (%) |
| `battles` | number of evaluated battles (episodes) |
| `source` | ORIG-relative source file (and key) of the row |

### `dev_per_commander_jsbsim.csv` (csv, 96 rows)

Test-time devices in JSBSim: the same 16 commanders on the 300 stored Table I 3v3 battles, without and with each device ('shield' = shield, 'safe' = safe attack skill, 'safe_shield', 'shield_geo', 'safe_shield_geo', 'hybrid_shield').

Source: ORIG/06_결과_요약데이터/improve_summary.json:jsbsim_cond.<HH|RL>|<cond>.per

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `commander` |  |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `condition` | device code (JSBSim naming) |
| `win_none_pct` | win without device (%) |
| `win_device_pct` | win with the device (%) |
| `own_crash_none` | own self-crashes per battle without |
| `own_crash_device` | with |
| `battles` | number of evaluated battles (episodes) |
| `source` | ORIG-relative source file (and key) of the row |

### `dev_accounting_jax.csv` (csv, 192 rows)

Per-battle aircraft accounting of the 16 October commanders with each test-time condition (JAX, same 500 battles): opponents shot down by us vs opponent self-crashes, own aircraft shot down vs own self-crashes.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/improve/<condition>_<tag>_3v3.json (summary kills_per_ep, opp_crashes_per_ep, own_losses_per_ep, own_crashes_per_ep)

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `commander` |  |
| `condition` |  |
| `win_pct` | win rate (%) = all opponents destroyed |
| `kills_per_battle` | opponents destroyed per battle |
| `opp_self_crash_per_battle` |  |
| `opp_shot_by_us_per_battle` | opponents shot down by our team per battle (kills - opponent self-crashes) |
| `own_losses_per_battle` |  |
| `own_self_crash_per_battle` |  |
| `own_shot_down_per_battle` |  |
| `battles` | number of evaluated battles (episodes) |
| `source` | ORIG-relative source file (and key) of the row |

### `dev_family_jax.csv` (csv, 41 rows)

Test-time devices, JAX, per group (HH = public-code s1-8, RL = RLlib-style s1-8, ALL = 16, S2 = 3 commanders trained with the shield): mean W/D/L, crashes, change vs no device, commanders improved, exact sign-test p.

Source: ORIG/06_결과_요약데이터/improve_summary.json:family

| column / key | description |
|-|-|
| `group` |  |
| `condition` |  |
| `condition_label` |  |
| `condition_label_ko` |  |
| `k` | commanders |
| `win` | mean win (%) |
| `draw` | mean draw (%) |
| `loss` | mean loss (%) |
| `own_crash` | own self-crashes per battle |
| `opp_crash` | opponent self-crashes per battle |
| `attack` | attack share (%) |
| `min_win` | weakest commander (%) |
| `max_win` | strongest (%) |
| `d_win` | mean change vs no device (pp) |
| `d_win_sd` | s.d. of change |
| `d_win_min` | smallest change |
| `d_win_max` | largest change |
| `improved` | commanders improved |
| `d_own_crash` | change in own crashes |
| `p` | exact two-sided sign-flip p over commanders, rounded to 4 decimals (0.0 = 2/2^16 = 3.05e-5) |
| `source` | ORIG-relative source file (and key) of the row |

### `dev_family_jsbsim.csv` (csv, 18 rows)

Test-time devices in JSBSim per group: mean win without ('none') and with ('shield' column = the device) and changes.

Source: ORIG/06_결과_요약데이터/improve_summary.json:jsbsim_cond

| column / key | description |
|-|-|
| `group` |  |
| `condition` |  |
| `k` |  |
| `none` | mean win without device (%) |
| `shield` | mean win with the device named in 'condition' (%) |
| `d_win` |  |
| `d_win_min` |  |
| `d_win_max` |  |
| `improved` |  |
| `p` |  |
| `own_crash_none` | own crashes/battle without |
| `own_crash_shield` | with |
| `source` | ORIG-relative source file (and key) of the row |

### `dev_geofence.csv` (csv, 12 rows)

Gain of the flight-phase geofence on top of the shield (and on top of safe skill + shield), JAX and JSBSim, per group.

Source: ORIG/06_결과_요약데이터/improve_summary.json:geo

| column / key | description |
|-|-|
| `key` | sim/group/condition |
| `k` |  |
| `ref` | reference condition |
| `win_ref` | win of the reference (%) |
| `win` | win with geofence (%) |
| `d_win` | change (pp) |
| `d_win_min` |  |
| `d_win_max` |  |
| `improved` | commanders improved |
| `worse` | commanders worse |
| `p` | sign-test p |
| `own_crash_ref` |  |
| `own_crash` |  |
| `loss_ref` |  |
| `loss` |  |

### `dev_crash_diag.csv` (csv, 16 rows)

Crash causes per battle with and without the shield / geofence for 4 commanders (JAX 3v3).

Source: ORIG/06_결과_요약데이터/improve_summary.json:diag

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `commander` |  |
| `condition` |  |
| `win_pct` | win rate (%) = all opponents destroyed |
| `crashes_per_battle` | own self-crashes per battle |
| `floor_per_battle` |  |
| `ceiling_per_battle` |  |
| `boundary_per_battle` |  |
| `overload_per_battle` |  |
| `diverged_per_battle` |  |
| `unexplained_per_battle` |  |
| `during_attack_per_battle` |  |
| `during_engage_per_battle` |  |
| `during_defend_per_battle` |  |

### `dev_rule_commander.csv` (csv, 16 rows)

Rule-based commander for OUR team (attack within A km, defend when threatened within D km), 3v3 sweep, plus shield variants.

Source: ORIG/06_결과_요약데이터/improve_summary.json:rule (report_v4/improve_summary.py)

| column / key | description |
|-|-|
| `key` | A/D or condition |
| `attack_within_km` |  |
| `defend_within_km` |  |
| `win` | win (%) |
| `draw` |  |
| `loss` |  |
| `own_crash` |  |
| `opp_crash` |  |
| `attack` | attack share (%) |
| `episodes` |  |

### `dev_shield_stage1.csv` (csv, 56 rows)

Stage 1 of the shield study (Nov 1; 4 commanders, 3v3 and 10v10, 500 battles): shield on own team / on both teams, attack gates, rule opponent.

Source: ORIG/06_결과_요약데이터/shield_summary.json:commanders

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `size` | battle size n of an n-vs-n battle (3, 5 or 10) |
| `condition` | condition code |
| `win` |  |
| `draw` |  |
| `loss` |  |
| `own_crash` |  |
| `opp_crash` |  |
| `shield_s_own` | seconds per battle the shield flew our aircraft |
| `attack` | attack share (%) |

### `dev_shield_trained.csv` (csv, 39 rows)

Commanders trained with the shield on (RLlib-style, 3 seeds): Table I with shield per 5M stage, without shield, vs rule opponent, hybrid.

Source: ORIG/06_결과_요약데이터/improve_summary.json:stage2

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `part` | table1_shield / noshield / condopp_shield / hybrid_shield |
| `key` | stage/size or size |
| `win` |  |
| `draw` |  |
| `loss` |  |
| `own_crash` |  |
| `opp_crash` |  |
| `attack` |  |
| `episodes` |  |

### `ens_ensemble.csv` (csv, 9 rows)

Commander ensemble of the 16 October commanders (JAX, same 500 battles): probability averaging vs majority vote, without devices, with all devices, vs the rule opponent; members' mean/max for comparison; one row on a new battle set (778).

Source: ORIG/06_결과_요약데이터/plan_summary.json:ensemble

| column / key | description |
|-|-|
| `key` |  |
| `rule` | prob (average option probabilities) / vote (majority) |
| `condition` | device / opponent condition |
| `battle_set` | 777 = standard set, 778 = new battles |
| `win` | ensemble win (%) |
| `members_mean` | mean win of the 16 members (%) |
| `members_max` | best member (%) |
| `kills` |  |
| `opp_crash` |  |
| `own_crash` |  |
| `source` | ORIG-relative source file (and key) of the row |
| `members_below` | members below the ensemble |
| `members` | members |

### `plan_per_commander.csv` (csv, 32 rows)

Model-based test-time rollout planner (H=10 commander steps = 15 s, K=8 rollouts per option, z=1; full state + JAX simulator as model) per October commander: same battles without ('off') and with ('plan') planning. JAX: 100 battles (set 777); JSBSim: the first 100 stored Table I battles (seeds 100000-100099).

Source: ORIG/06_결과_요약데이터/plan_summary.json:per_commander, jsbsim.per_commander

| column / key | description |
|-|-|
| `commander` |  |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `update` | commander update style: public (public HHMARL code: one shared minibatch and critic) / rllib (RLlib-style: per-policy minibatches and critics) / '' if not applicable |
| `seed` | training seed number |
| `sim` | evaluation simulator: jax (our JAX port, GPU) / jsbsim (JSBSim, CPU) |
| `battles` | number of evaluated battles (episodes) |
| `off_win` | win without planning (%) |
| `off_draw` |  |
| `off_loss` |  |
| `off_kills` | opponents destroyed per battle |
| `off_shot` | opponents shot down by us per battle (JSBSim) |
| `off_own_crash` | own self-crashes per battle |
| `off_own_shot` | own aircraft shot down per battle |
| `off_opp_crash` | opponent self-crashes per battle |
| `off_len` | battle length (commander steps) |
| `off_changed` |  |
| `off_wall_h` | wall time (h) |
| `plan_win` | win with planning (%) |
| `plan_draw` |  |
| `plan_loss` |  |
| `plan_kills` |  |
| `plan_shot` |  |
| `plan_own_crash` |  |
| `plan_own_shot` |  |
| `plan_opp_crash` |  |
| `plan_len` |  |
| `plan_changed` | decisions changed by the planner (%) |
| `plan_wall_h` |  |
| `source` | ORIG-relative source file (and key) of the row |
| `wins_gained` | battles won only with planning |
| `wins_lost` | battles won only without |
| `mcnemar_p` | exact McNemar p (paired battles) |
| `fisher_p` | Fisher exact p (battles read as independent) |
| `outcomes_json` | transition counts off->plan |
| `identical_to_stored` | off battles identical to the stored JSBSim Table I battles |

### `plan_pairs.csv` (csv, 32 rows)

Planner per commander and simulator (verbatim copy of the 06 summary table).

Source: ORIG/06_결과_요약데이터/planner_pairs.csv

| column / key | description |
|-|-|
| `commander` |  |
| `family` |  |
| `seed` |  |
| `sim` |  |
| `off_win_pct` |  |
| `on_win_pct` |  |
| `off_own_self_crash` |  |
| `on_own_self_crash` |  |
| `changed_pct` |  |
| `battles` |  |
| `wins_gained` |  |
| `wins_lost` |  |
| `mcnemar_p` |  |

### `plan_battles_jsbsim.csv` (csv, 3200 rows)

Per-battle aircraft accounting of the planner in JSBSim: 16 commanders x the same 100 battles, without and with planning (3,200 battles): opponents shot down vs self-crashed, own aircraft shot down vs self-crashed, decisions changed.

Source: ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4/plan_jsbsim/<tag>_{off,h10k8z1}_100_3v3.json:episodes; result derived (win = all opponents dead and >= 1 own alive; mutual counted as draw in the totals, as the summaries do)

| column / key | description |
|-|-|
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `commander` |  |
| `mode` | off / plan |
| `battle_seed` | HHMARL battle seed (same seed = same initial conditions) |
| `steps` | battle length (commander steps) |
| `result` | win / draw / loss / mutual |
| `opp_shot_by_us` | opponents shot down by us |
| `opp_self_crash` | opponents that crashed |
| `own_shot_down` | own aircraft shot down |
| `own_self_crash` | own aircraft that crashed |
| `decisions_changed` | commander decisions replaced by the planner |
| `decisions` | commander decisions taken |

### `plan_checks.csv` (csv, 14 rows)

Planner robustness and validity checks (JAX): unseen rule-based opponent, a new battle set, wrong model (hit probability, opponent skills), unlimited ammunition, with devices, an MA-PPO commander; failed critic-based short look-aheads.

Source: ORIG/06_결과_요약데이터/plan_summary.json:checks; critic rows from the Nov 20 verification report

| column / key | description |
|-|-|
| `check` | what was changed |
| `commander` |  |
| `off_win` | win without planning (%) |
| `plan_win` | win with planning (%) |
| `off_own_crash` |  |
| `plan_own_crash` |  |
| `plan_changed` | decisions changed (%) |
| `battles` | number of evaluated battles (episodes) |
| `source` | ORIG-relative source file (and key) of the row |

### `plan_summary.json` (json)

Planner summary: settings, JAX and JSBSim means (win, kills, crashes, length, changed %, wall time), sign test, wins gained/lost, validation of the JSBSim coupling, rule-opponent check; count of commanders with McNemar p <= 0.0042 and Fisher p <= 0.0052.

Source: ORIG/06_결과_요약데이터/plan_summary.json; numbers.json:F.settings

| column / key | description |
|-|-|
| `jsbsim_main` | see plan_summary.json:jsbsim.main keys |
| `jsbsim_validation` | observation and decision agreement of the JSBSim-JAX coupling |

## Beyond reproduction: training changes

### `train_arms.csv` (csv, 257 rows)

Training changes (beyond reproduction): mean results per arm and evaluation condition (T1_n = JAX Table I, JSB_n = JSBSim Table I, AMMO_n = unlimited ammunition, MIX_n = mixed opponents, FR_* = fresh conditions, HO_* = held-out mixes, IMP_* = 500-battle device protocol, XP_* = cross-play vs held-out / league / script, CURVE_M = 3v3 at M steps).

Source: ORIG/06_결과_요약데이터/ext_summary.json:arms

| column / key | description |
|-|-|
| `arm` | arm code |
| `arm_label` | description |
| `condition` | evaluation condition |
| `k` | commanders |
| `win` | mean win (%) (XP_*: score %) |
| `sd` | s.d. |
| `min` | min |
| `max` | max |
| `loss` | loss (%) |
| `draw` | draw (%) |
| `own_crash` | own crashes/battle |
| `shot` | opponents shot down by us/battle |
| `opp_crash` | opponent self-crashes/battle |
| `own_shot` | own aircraft shot down/battle |
| `d_vs_base` |  |
| `ci95` |  |
| `p` |  |
| `k_base` |  |

### `train_per_commander.csv` (csv, 1472 rows)

Training changes: every commander x evaluation condition.

Source: ORIG/06_결과_요약데이터/ext_summary.json:per_commander

| column / key | description |
|-|-|
| `arm` |  |
| `tag` | run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1 |
| `seed` | training seed number |
| `condition` | evaluation condition |
| `win` | win (%) |
| `draw` | draw (%) |
| `loss` | loss (%) |
| `own_crash` | own crashes/battle |
| `shot` | opponents shot down by us/battle |
| `opp_crash` | opponent self-crashes/battle |
| `own_shot` | own shot down/battle |

### `train_paired.csv` (csv, 453 rows)

Paired comparisons (same 30M starting commander, same +10M budget): B1 pool vs control, B1-long vs long, long-battle vs 150 s control; mean difference, seeds higher, exact sign-flip p.

Source: ORIG/06_결과_요약데이터/ext_summary.json:paired

| column / key | description |
|-|-|
| `arm` | tested arm |
| `reference` | paired control arm |
| `condition` | evaluation condition |
| `metric` | win / own_crash / shot / opp_crash / own_shot |
| `k` | seed pairs |
| `d` | mean difference arm - reference |
| `min` | smallest difference |
| `max` | largest |
| `up` | pairs where the arm is higher |
| `p` | exact two-sided sign-flip p |
| `mean` | arm mean |
| `mean_ref` | reference mean |

### `train_same_seed.csv` (csv, 210 rows)

Every training arm vs the baseline commander of the same seed number (for +10M arms: their starting point; for B2/B4: an independent run with the same seed number, not a paired control).

Source: ORIG/06_결과_요약데이터/ext_summary.json:same_seed

| column / key | description |
|-|-|
| `arm` |  |
| `condition` |  |
| `k` |  |
| `d` | mean difference (pp) |
| `min` |  |
| `max` |  |
| `up` | seeds higher |
| `down` | seeds lower |
| `p_sign` | exact sign-test p |
| `p_sign_min` | smallest possible p |
| `p` | sign-flip p |
| `mean` | arm mean |
| `mean_ref` | baseline mean |
| `seeds` | seed numbers (JSON) |
| `vals` | arm values (JSON) |
| `ref` | baseline values (JSON) |

### `train_scratch_pool.csv` (csv, 3 rows)

First form of B1 (opponent pool from scratch, stopped early): Table I 3v3 of its 5M/10M snapshots (they learned to avoid combat).

Source: ORIG/06_결과_요약데이터/ext_summary.json:scratch

| column / key | description |
|-|-|
| `run` | run and snapshot |
| `win` | win (%) |
| `draw` |  |
| `loss` |  |
| `own_crash` |  |
| `shot` | opponents shot down/battle |
| `opp_crash` |  |
| `own_shot` |  |

### `train_long_battle_seeds.csv` (csv, 16 rows)

Evaluation-length battle training per seed: 30M start -> +10M 150 s control vs +10M long battles (T1_3 = JAX 3v3, JSB_3 = JSBSim 3v3).

Source: ORIG/06_결과_요약데이터/thesis_data.json:ch6.long (= ext_summary same_seed ftctrl/ftctrlh)

| column / key | description |
|-|-|
| `eval` | T1_3 / JSB_3 |
| `seed` | training seed number |
| `start_30M_win` | win of the 30M start (%) |
| `control_150s_win` | win after +10M control (%) |
| `long_battle_win` | win after +10M long battles (%) |

## Audit

### `audit_n1_n13.csv` (csv, 13 rows)

Line-by-line audit of paper, public code and configuration: the 13 undocumented differences N1-N13 and their measured effect.

Source: TMLR main.tex tab:audit; AUDIT_paper_v4_20261022_ko.md

| column / key | description |
|-|-|
| `id` | N1-N13 |
| `difference_en` | difference (EN) |
| `difference_ko` | difference (KO) |
| `effect_en` | measured effect (EN) |
| `effect_ko` | measured effect (KO) |
| `status` | measured / structural / not varied |
| `data` | R/data files with the measurement |
| `source` | ORIG-relative source file (and key) of the row |

## Scale

### `scale.json` (json)

Scale of the study: evaluation files and battles, commander runs and steps (gross and net), JAX skill runs, CPU-years equivalent.

Source: ORIG/06_결과_요약데이터/final.json:scale; numbers.json:B.count.*, Z.points; net steps recomputed from ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/runs_hier_*/*/meta.json

| column / key | description |
|-|-|
| `eval_files` | result files counted |
| `eval_episodes` | evaluated battles |
| `commander_runs` | commander training runs (final.json definition) |
| `commander_steps_M` | sum of commander steps incl. inherited steps (M) |
| `commander_steps_net_1e9` | net commander steps (1e9) |
| `cpu_years_equivalent` | years on 32 CPU cores at 147 h per 30M steps |
| `jax_skill_runs` | JAX skill runs (final library) |
