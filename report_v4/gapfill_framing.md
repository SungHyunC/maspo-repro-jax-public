# Gap-filling experiments (2026-12-02..06): how to report them (shared by the explainer, the 5 manuscripts, the READMEs)

Numbers: read them from `report_v4/gapfill.json` (written by `report_v4/gapfill_summary.py`; never type them by hand).
PPO pilot: `sim2sim_jax/logs_v4/ppo_tune_choice.json`. `report_v4/final.json` is unchanged.

## What was done (user request of 12-02: fill the remaining weaknesses)
1. Unlimited ammunition (1000 bursts, both teams; JAX Table I, 1000 battles per size) for ALL 28 MA-SPO and 28 default
   MA-PPO baseline commanders (October covered 16 MA-SPO only) and for the 8 tuned MA-PPO.
2. Cross-play league of 10-27 extended with four more MA-PPO (public-code s1, s3; RLlib-style s1, s2): 24 participants,
   576 ordered pairs, 500 battles each; MA-SPO (HH1-5, RL1-5) vs the five default MA-PPO.
3. Planner (h10k8z1) with a wrong model on five commanders (was one): wrong hit probability (0.5 vs 0.8), opponents
   assumed to fly the CPU-trained skill library, unlimited ammunition; 100 Table I battles at 3v3 each.
4. Other skill library: MA-SPO commanders trained in JAX with the public-code trainer on the CPU-trained HHMARL skills
   (6 seeds: cspo, cspo_s2..s6) vs the JAX skills (public-code-style seeds 1-8); Table I in JAX and JSBSim.
5. PPO tuning: pilot of four PPO settings (1 seed, 10M steps, RLlib-style trainer), changed step by step towards MAPPO
   practice (Yu et al. 2022): t1 epochs 10; t2 + clip 0.2, GAE lambda 0.95; t3 + entropy floor 0.01; t4 + half learning
   rate. Pre-registered rule: best Table I 3v3 at 10M, ties within 2 pp -> fewer changes. Chosen t4 (87.5 % vs t1 81.1,
   t2 78.7, t3 80.8; default MA-PPO at 10M: mean 62.7 over 20 seeds). Then 8 FRESH seeds (2-9; the pilot seed is left
   out) to 30M, Table I in JAX and JSBSim, stage curves, unlimited ammunition.

## The message (keep it identical everywhere)
> **Corrected on 2026-12-31.** MA-SPO was tuned later with the same procedure (t1, 8 fresh seeds; `report_v4/tuned_spo.json`). Tuned MA-SPO minus
> tuned MA-PPO: JSBSim +6.2 (+3.3, +9.1) / +2.7 (−0.2, +5.6) / +0.4 (−1.6, +2.3) pp, JAX +5.6 (+2.8, +8.3) / +3.6 (+2.0, +5.2) / +2.2 (+0.6, +3.7) pp.
> So the second bullet holds for most of the lead, not for all of it, and the caveat "MA-SPO itself was not tuned" no longer applies. The READMEs follow this note.

- Under the paper's protocol, where MA-PPO uses the same hyperparameters as MA-SPO, MA-SPO beats MA-PPO by 11-14 pp
  (28 vs 28 seeds, p < 1e-4) and in head-to-head cross-play (MA-SPO ahead in 47 of 50 pairs against five MA-PPO,
  p = 0.0013).
- This advantage is a hyperparameter effect, not evidence that SPO itself is better: with PPO settings tuned modestly
  (above), MA-PPO (8 fresh seeds) is not worse than MA-SPO at any size in either simulator (gapfill.json tuned_ppo:
  JAX 84.4 / 89.8 / 94.5 vs 82.0 / 85.1 / 92.3; JSBSim 84.1 / 90.8 / 95.9 vs 81.4 / 85.8 / 92.4; differences +2 to +5 pp,
  individual p 0.02-0.35, none significant after Holm correction over the six comparisons) and 14-19 pp above the default
  MA-PPO.
- Caveats to state: MA-SPO itself was not tuned (it keeps the paper's settings), so "both at their best" is still open;
  the tuned MA-PPO took part in no cross-play; the PPO setting was chosen from a 1-seed pilot (hence fresh seeds).
- The default MA-PPO's wins often rely on the 10-burst rule: with unlimited ammunition 15 of 28 lose 3v3 win rate and 4
  collapse below 50 %, whereas at 3v3 all 28 MA-SPO and all 8 tuned MA-PPO gain (MA-SPO 89.7 / 92.3 / 96.2; tuned
  MA-PPO 92.1 / 94.4 / 96.8; the tuned MA-PPO gain at every size, while at 5v5 / 10v10 one / two MA-SPO already at
  95-99 % drop by at most 1.4 pp). This links the earlier "MA-PPO collapses with unlimited ammunition" finding to the untuned settings.
- Robustness checks that leave the other conclusions as they were: (a) the skill library does not matter (CPU-trained
  skills vs JAX skills: -1.6 to -5.4 pp, all n.s.; the rise of win rate with team size holds on both libraries);
  (b) the planner keeps its gain on five commanders with a wrong model (wrong hit probability 98.2 %, wrong opponent skills
  93.8 %, unlimited ammunition 96.6 % with vs 85.4 % without planning; no planning 79.6 %, planning 96.6 %; five commanders).

## Where it goes
- Explainer (Korean): section 12 (SPO vs PPO), head summary and tiles, section 20 table (MA-SPO > MA-PPO -> "same
  hyperparameters only"), a new section on these experiments, section 23 status.
- TMLR / arXiv / KU thesis: all five items (planner robustness inside the test-time part).
- IEEE / KIISE (reproduction-focused, short): items 1, 2, 4, 5 briefly; the corrected SPO vs PPO conclusion must be in the
  abstract and conclusion; planner robustness only if the version already discusses the planner.
- READMEs: corrected conclusion + one line per check.
