# -*- coding: utf-8 -*-
"""Build the canonical tidy data layer R/data from the read-only original deliverable (ORIG).

usage:  python renewal/data/src/build_data.py
then:   python renewal/data/src/build_docs.py   (DATA_DICTIONARY.md, experiments_index.json)

Every value is read from a file below ORIG (preferably ORIG/06_결과_요약데이터, else the raw result files in
ORIG/09_.../sim2sim_jax/results_v4 that the 06 summaries were computed from). Derived columns (means, z-scores,
smoothed curves, the attrition model) are computed here with the same formulas as the original scripts and are
marked as derived in the data dictionary. The build records source comparisons in src/_checks_auto.json.
"""
import glob
import itertools
import json
import math
import os
import re
import shutil
import statistics as st
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CHECKS, JX, L06, LGD, LJX, LRES, LRV, MANIFEST, OUT, RES, RV, S06, SIZES, GD, ORIG, check,  # noqa
                    emit, emit_json, jload, near, note, pct, rnd, summ)

F = jload(S06 + "/final.json")
TD = jload(S06 + "/thesis_data.json")
EV = jload(S06 + "/evidence.json")
XP = jload(S06 + "/crossplay.json")
SH = jload(S06 + "/shield_summary.json")
PL = jload(S06 + "/plan_summary.json")
IM = jload(S06 + "/improve_summary.json")
EX = jload(S06 + "/ext_summary.json")
NUM = jload(S06 + "/numbers.json")
NUM["I.readme_commit"]["src"] = "git log -1 public-release"
FAM = F["fam"]

ROOT_TAGS = {"maspo", "mamars", "mappo_2M", "maspo_2M", "mamars_2M", "fcspo_v4"}
JSB_ALIAS = {"x6_ftA30_35M": "x6_35M", "x8_ftA30_s2_35M": "x8_35M", "x10_ftA30_s3_35M": "x10_35M",
             "v1_ftA30_mixed_35M": "v1_35M", "v1_ftA30_mixed_s2_35M": "v1_s2_35M", "v1_ftA30_mixed_s3_35M": "v1_s3_35M",
             "x7_ftMARS30_35M": "x7_35M", "x13_ftMARS30_s2_35M": "x13_35M", "x14_ftMARS30_s3_35M": "x14_35M"}


def nv(key):
    return NUM[key]["value"]


def t1_path(tag, n, sim):
    if sim == "jax":
        return f"{RES}/table1_jax_{tag}_{n}v{n}.json" if tag in ROOT_TAGS else f"{RES}/table1_jax_x_{tag}_{n}v{n}.json"
    if tag in ROOT_TAGS:
        return f"{RES}/table1_jsbsim_{tag}_{n}v{n}.json"
    return f"{RES}/table1_jsbsim_x_{JSB_ALIAS.get(tag, tag)}_{n}v{n}.json"


def rel(path):
    return path.replace(GD, LGD)


def seed_of(tag):
    if tag in ("maspo", "mamars", "fcspo_v4"):
        return 1
    m = re.search(r"_s(\d+)_", tag + "_")
    return int(m.group(1)) if m else 1


# =========================================================================== 0. verbatim source copies
def numbers_flat():
    rows = []
    for k, v in NUM.items():
        rows.append({"key": k, "section": k.split(".")[0], "value_json": json.dumps(v["value"], ensure_ascii=False),
                     "definition_ko": v.get("def", ""), "source": v.get("src", ""), "calculation": v.get("calc", "")})
    emit("numbers_flat.csv", pd.DataFrame(rows),
         "The 347 verified numbers of the original project (numbers.json), one row per key, value as JSON. Sections: "
         "A paper claims, B speed/cost, C simulator equivalence, D Table I, E loss causes, F planner & devices, "
         "G training changes, H implementation details (ammo, gaming), I README cross-checks, Z run info.",
         L06 + "/numbers.json (same content as numbers.md)",
         {"key": "numbers.json key (cite as numbers.json:<key>)", "section": "first letter of the key",
          "value_json": "value, JSON-encoded", "definition_ko": "definition (Korean, original)",
          "source": "original source file/line of the number", "calculation": "how it was computed (Korean)"},
         group="provenance")


# =========================================================================== 2. the target paper's reported values
def paper_reported():
    rows = []
    src_t = "paper_arXiv_2510.11474.pdf p.6 Table I (verified by text extraction; numbers.json:A.paper.*)"
    opt = {"MA-SPO": {3: (76, 20, 4), 5: (77, 18, 5), 10: (72, 21, 7)},
           "MA-PPO": {3: (56, 40, 4), 5: (59, 36, 5), 10: (61, 33, 6)},
           "FC-SPO": {3: (100, None, None), 5: (100, None, None), 10: (100, None, None)}}
    key = {"MA-SPO": "spo", "MA-PPO": "ppo", "FC-SPO": "fcspo"}
    for m in ("MA-SPO", "MA-PPO", "FC-SPO"):
        for n in SIZES:
            w, d, l_ = [int(x) for x in nv(f"A.paper.{key[m]}.wdl.{n}v{n}").split("/")]
            a, e, df_ = opt[m][n]
            rows.append({"quantity": "table1", "model": m, "size": n, "airframe": "", "win_pct": w, "draw_pct": d,
                         "loss_pct": l_, "attack_pct": a, "engage_pct": e, "defend_pct": df_,
                         "source": src_t + (" ; FC-SPO option column = pi_fc (100%)" if m == "FC-SPO" else "")})
    # duel: "64% win and 15% loss for pi_a^f, 56% win and 19% loss for pi_a^a, with remaining outcomes being draws"
    for af, w, l_ in (("F-16", 64, 15), ("A-4", 56, 19)):
        rows.append({"quantity": "duel_L4_vs_L3", "model": "attack skill L4 vs L3", "size": 1, "airframe": af,
                     "win_pct": w, "draw_pct": 100 - w - l_, "loss_pct": l_, "attack_pct": None, "engage_pct": None,
                     "defend_pct": None, "source": "paper p.5 Sec. V-B (draw = remainder, as stated in the paper)"})
    for q, mix, src in (("opponent_mix_training", (40, 40, 20), "paper p.4 Sec. IV-D"),
                        ("opponent_mix_evaluation", (70, 20, 10), "paper p.5-6 Sec. V-C")):
        rows.append({"quantity": q, "model": "scripted opponent commander", "size": None, "airframe": "", "win_pct": None,
                     "draw_pct": None, "loss_pct": None, "attack_pct": mix[0], "engage_pct": mix[1], "defend_pct": mix[2],
                     "source": src})
    emit("paper_reported.csv", pd.DataFrame(rows),
         "Values reported by the target paper (Selmonaj et al., arXiv:2510.11474): Table I W/D/L and option shares, "
         "L4-vs-L3 duel, opponent strategy mixes. Re-read from the PDF text on 2026-12-02.",
         "ORIG/05_원논문과_초기자료/paper_arXiv_2510.11474.pdf; " + L06 + "/numbers.json:A.paper.*",
         {"quantity": "table1 | duel_L4_vs_L3 | opponent_mix_training | opponent_mix_evaluation",
          "model": "model / policy", "airframe": "F-16 | A-4 (duel only)",
          "attack_pct": "share of attack option (%) (Table I: mean option activation; opponent mix: probability)",
          "engage_pct": "share of engage option (%)", "defend_pct": "share of defend option (%)",
          "size": "n of n-vs-n (duel: 1)"}, group="paper")


# =========================================================================== 3. run families and Table I per commander
FAM_INFO = {
    # code: algo, update, training, label_en, label_ko, notes
    "HH": ("MA-SPO", "public", "scratch 30M, paper protocol", "MA-SPO, public-code update", "MA-SPO · 공개 코드식 업데이트",
           "paper protocol; seed 1 = tag 'maspo'"),
    "RL": ("MA-SPO", "rllib", "scratch 30M, paper protocol", "MA-SPO, RLlib-style update", "MA-SPO · RLlib식 업데이트",
           "paper protocol; seeds 1-8 trained in October, 9-20 in Nov 23 - Dec 1"),
    "PPO": ("MA-PPO", "public", "scratch 30M, paper protocol", "MA-PPO, public-code update", "MA-PPO · 공개 코드식 업데이트", ""),
    "PPO_RL": ("MA-PPO", "rllib", "scratch 30M, paper protocol", "MA-PPO, RLlib-style update", "MA-PPO · RLlib식 업데이트", ""),
    "MARS": ("MA-MARS", "public", "scratch 30M, paper protocol", "MA-MARS (1 seed)", "MA-MARS (시드 1개)",
             "baseline recommended by the first author"),
    "FC": ("FC-SPO", "", "scratch, flat policy (low-level steps)", "FC-SPO, flat policy (1 seed)", "FC-SPO (계층 없음, 시드 1개)", ""),
    "C0": ("MA-SPO", "public", "fine-tune +5M of 'maspo' (30M)", "C0: paper settings, +5M", "C0 · 논문 설정으로 +5M",
           "controlled fine-tuning; the 3 seeds share one 30M base (N5)"),
    "C1": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "C1: evaluation (aggressive) opponents", "C1 · 평가용 상대로 학습", "shares base (N5)"),
    "C2": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "C2: C1 + 1000-step battles", "C2 · C1 + 1,000스텝 전투", "shares base (N5)"),
    "X": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "X: C2 + team win reward", "X · C2 + 승패 보상",
          "trains on the test opponents (not a fair comparison); shares base (N5)"),
    "V1": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "V1: paper opponents + 1000 steps + win reward",
           "V1 · 혼합 상대 + 1,000스텝 + 승패 보상", "shares base (N5)"),
    "D1a": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "D1a: Dirichlet(1,1,1) opponent mix", "D1a · 상대 전략 무작위", "shares base (N5)"),
    "D1bFT": ("MA-SPO", "public", "fine-tune +5M of 'maspo'", "D1b-FT: D1a without mixes >50% attack (fine-tune)",
              "D1b-FT · 상대 다양화, 미세조정", "shares base (N5)"),
    "D1b": ("MA-SPO", "public", "scratch 30M", "D1b: opponent-mix randomization (from scratch)", "D1b · 상대 다양화, 처음부터",
            "3 independent seeds; specification-gaming case"),
    "D1bMARS": ("MA-MARS", "public", "35M", "D1b with MA-MARS", "MA-MARS + D1b", ""),
    "D1bPPO": ("MA-PPO", "public", "scratch 30M", "D1b with MA-PPO", "MA-PPO + D1b (처음부터)", ""),
    "XMARS": ("MA-MARS", "public", "fine-tune +5M of 'mamars'", "X recipe with MA-MARS", "MA-MARS + X 방식", ""),
    "ABL_MB": ("MA-SPO", "public", "scratch 30M", "ablation: per-policy minibatch only (seed 1)", "요소 분리: 정책별 미니배치만 (시드 1)", ""),
    "ABL_CR": ("MA-SPO", "public", "scratch 30M", "ablation: per-policy critic only (seed 1)", "요소 분리: 정책별 critic만 (시드 1)", ""),
    "AMMO_BASE": ("MA-SPO", "public", "scratch 30M, unlimited ammunition", "MA-SPO trained with unlimited ammunition",
                  "탄약 무제한으로 학습", "Table I files of this family are evaluated with unlimited ammunition"),
    "AMMO_D1B": ("MA-SPO", "public", "scratch 30M, unlimited ammunition, D1b mix", "D1b trained with unlimited ammunition",
                 "탄약 무제한 학습: D1b", "Table I files evaluated with unlimited ammunition"),
    "SAFE": ("MA-SPO", "public", "scratch 30M on the safe attack skill", "MA-SPO retrained on safe attack skills",
             "안전 스킬로 재학습", "same seed numbers as HH s1-3"),
    "AMMORAND": ("MA-SPO", "public", "scratch 30M, D1b mix, ammo limit drawn per battle {5,10,20,50,1000}",
                 "D1b with randomized ammunition rule", "탄약 규칙 무작위화 (D1b 설정)", ""),
}
EXTRA_FAM = {"SAFE": [f"safe_maspo_s{i}_30M" for i in (1, 2, 3)],
             "AMMORAND": [f"d1b_ammorand_s{i}_30M" for i in (1, 2, 3)]}
MAIN28 = {"HH", "RL", "PPO", "PPO_RL"}


def fam_tags():
    out = {k: list(v["tags"]) for k, v in FAM.items()}
    out.update(EXTRA_FAM)
    return out


def jsb_battle_counts(path):
    """per-battle sums of a JSBSim Table I file (episodes list)"""
    try:
        eps = jload(path).get("episodes") or []
    except (OSError, ValueError):
        return None
    if not eps:
        return None
    n = len(eps)
    od = sum(e["own_dead"] for e in eps)
    osh = sum(e["own_shot"] for e in eps)
    pdd = sum(e["opp_dead"] for e in eps)
    psh = sum(e["opp_shot"] for e in eps)
    return {"own_self_crash": (od - osh) / n, "own_shot_down": osh / n, "opp_self_crash": (pdd - psh) / n,
            "opp_shot_by_us": psh / n, "own_losses": od / n, "n": n}


T1 = None   # DataFrame of every commander x sim x size


def table1_runs():
    global T1
    rows = []
    for fam, tags in fam_tags().items():
        algo, upd = FAM_INFO[fam][0], FAM_INFO[fam][1]
        for tag in tags:
            for sim in ("jax", "jsbsim"):
                for n in SIZES:
                    p = t1_path(tag, n, sim)
                    s = summ(p)
                    if s is None:
                        continue
                    r = {"family": fam, "algo": algo, "update": upd, "tag": tag, "seed": seed_of(tag), "sim": sim,
                         "size": n, "win_pct": pct(s["win"], 2), "draw_pct": pct(s["draw"], 2),
                         "loss_pct": pct(s["loss"], 2), "battles": s.get("episodes"),
                         "ammo_bursts": s.get("num_missiles") if sim == "jax" else None,
                         "mutual_pct": pct(s.get("mutual_destruction"), 2),
                         "kills_per_battle": rnd(s.get("kills_per_ep"), 4),
                         "own_losses_per_battle": rnd(s.get("own_losses_per_ep"), 4),
                         "own_self_crash_per_battle": None, "own_shot_down_per_battle": None,
                         "opp_self_crash_per_battle": None, "mean_len_cmd_steps": rnd(s.get("mean_len"), 2),
                         "attack_share_pct": None, "engage_share_pct": None, "defend_share_pct": None,
                         "source": rel(p)}
                    if sim == "jax":
                        oc = s.get("own_crashes_per_ep")
                        if oc is None and s.get("own_losses_per_ep") is not None and "own_losses_shot_down_share" in s:
                            # older files (public s1 'maspo'): same battles, crash count from the shot-down share
                            # (as contest_20261202/numbers/make_numbers.py)
                            oc = s["own_losses_per_ep"] * (1 - s["own_losses_shot_down_share"])
                        r["own_self_crash_per_battle"] = rnd(oc, 4)
                        if oc is not None and s.get("own_losses_per_ep") is not None:
                            r["own_shot_down_per_battle"] = rnd(s["own_losses_per_ep"] - oc, 4)
                        r["opp_self_crash_per_battle"] = rnd(s.get("opp_crashes_per_ep"), 4)
                    else:
                        c = jsb_battle_counts(p)
                        if c:
                            r["own_self_crash_per_battle"] = rnd(c["own_self_crash"], 4)
                            r["own_shot_down_per_battle"] = rnd(c["own_shot_down"], 4)
                            r["opp_self_crash_per_battle"] = rnd(c["opp_self_crash"], 4)
                    of = s.get("option_freq") or {}
                    if of:
                        vals = list(of.values()) if not {"attack", "engage", "defend"} <= set(of) else \
                            [of["attack"], of["engage"], of["defend"]]
                        if len(vals) == 3:
                            r["attack_share_pct"], r["engage_share_pct"], r["defend_share_pct"] = [pct(v, 2) for v in vals]
                    if r["ammo_bursts"] is None and sim == "jax":
                        r["ammo_bursts"] = 10          # files written before the field existed use the public default
                    rows.append(r)
    df = pd.DataFrame(rows)
    # flags of the main comparison
    rl_seed = df["seed"]
    df["in_main28"] = df["family"].isin(MAIN28).astype(int)
    df["in_orig16"] = (df["family"].isin(MAIN28) & ((df["family"].isin(["HH", "PPO"])) | (rl_seed <= 8))).astype(int)
    T1 = df
    emit("t1_runs.csv", df,
         "Table I evaluation of every commander (all families incl. fine-tuning runs, baselines, ablations), per "
         "simulator and battle size: W/D/L, kills and losses per battle, self-crashes, option shares. JAX: 1000 battles, "
         "JSBSim: 300/200/100 battles; Table I opponents (scripted 70/20/10), horizon 1000 commander steps.",
         LRES + "/table1_{jax,jsbsim}_[x_]<tag>_<n>v<n>.json 'summary' (+ 'episodes' for JSBSim crash counts); run families "
         "from " + L06 + "/final.json:fam.*.tags (+ SAFE, AMMORAND)",
         {"ammo_bursts": "cannon bursts per aircraft in this evaluation (10 = public-code rule, 1000 = unlimited); JAX only",
          "mutual_pct": "battles ending with both teams destroyed (%), counted inside win/draw/loss as in HHMARL",
          "kills_per_battle": "opponent aircraft destroyed per battle (shot down by us + opponent self-crashes)",
          "own_losses_per_battle": "own aircraft lost per battle (shot down + self-crash)",
          "own_self_crash_per_battle": "own aircraft lost to self-inflicted crashes (altitude/map/overload) per battle",
          "own_shot_down_per_battle": "own aircraft shot down per battle",
          "opp_self_crash_per_battle": "opponent aircraft lost to self-inflicted crashes per battle",
          "mean_len_cmd_steps": "mean battle length (commander steps of 1.5 s)",
          "attack_share_pct": "share of commander decisions choosing the attack skill (%)",
          "engage_share_pct": "share choosing engage (%)", "defend_share_pct": "share choosing defend (%)",
          "in_main28": "1 = one of the 28+28 paper-protocol MA-SPO/MA-PPO commanders",
          "in_orig16": "1 = one of the October 16+16 (public s1-8 + RLlib s1-8)"}, group="reproduction")
    # ---- cross-checks against final.json fam and table1_points.csv
    bad = 0
    for fam, v in FAM.items():
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                for tag, w in zip(v["tags"], v[sim][str(n)]):
                    if not w:
                        continue
                    m = df[(df.tag == tag) & (df.sim == sim) & (df["size"] == n)]
                    if m.empty or not near(m.win_pct.iloc[0], w[0], 0.06):
                        bad += 1
                        note("t1_runs vs final.json", f"{fam}/{tag}/{sim}/{n}: final.json {w[0]} vs raw "
                             f"{None if m.empty else m.win_pct.iloc[0]}", "MISMATCH")
    check(bad == 0, "t1_runs.csv vs final.json:fam (all families, W per commander)", f"{bad} differences > 0.06 pp")
    tp = pd.read_csv(S06 + "/table1_points.csv")
    bad = 0
    for _, r in tp.iterrows():
        tag = os.path.basename(r.file).split(f"table1_{r.sim}_")[1].rsplit("_", 1)[0]
        tag = tag[2:] if tag.startswith("x_") else tag
        n = int(r["size"].split("v")[0])
        m = df[(df.tag == tag) & (df.sim == r.sim) & (df["size"] == n)]
        if m.empty or not near(m.win_pct.iloc[0], r.win_pct, 0.006) or \
                (not pd.isna(r.own_self_crash_per_battle) and not near(m.own_self_crash_per_battle.iloc[0],
                                                                       r.own_self_crash_per_battle, 0.0006)):
            bad += 1
            note("t1_runs vs table1_points.csv", f"{tag}/{r.sim}/{n}", "MISMATCH")
    check(bad == 0, "t1_runs.csv vs 06/table1_points.csv (342 rows: win, own self-crash)", f"{bad} rows differ")
    # family table
    tags = fam_tags()
    fr = []
    for k, (algo, upd, trn, len_, lko, notes) in FAM_INFO.items():
        fr.append({"family": k, "algo": algo, "update": upd, "training": trn, "label_en": len_, "label_ko": lko,
                   "n_seeds": len(tags.get(k, [])), "tags": " ".join(tags.get(k, [])), "notes": notes})
    emit("t1_families.csv", pd.DataFrame(fr),
         "Run families (codes used throughout R/data): algorithm, update style, training recipe, labels (EN/KO), seeds.",
         L06 + "/final.json:fam.*.tags; labels from " + LRV + "/seed_dashboard/data.json (methods) and TMLR tab:fair",
         {"training": "how the commanders were trained", "label_en": "English label", "label_ko": "Korean label",
          "n_seeds": "number of commanders (seeds)", "tags": "space-separated run tags", "notes": "remarks"},
         group="reproduction")


def family_summary():
    df = T1
    groups = {
        "SPO_ALL28": (df.family.isin(["HH", "RL"])), "SPO_ORIG16": (df.family.isin(["HH", "RL"]) & (df.in_orig16 == 1)),
        "HH": df.family == "HH", "RL": df.family == "RL", "RL_S1_8": (df.family == "RL") & (df.seed <= 8),
        "RL_S9_20": (df.family == "RL") & (df.seed >= 9),
        "PPO_ALL28": df.family.isin(["PPO", "PPO_RL"]), "PPO_ORIG16": df.family.isin(["PPO", "PPO_RL"]) & (df.in_orig16 == 1),
        "PPO": df.family == "PPO", "PPO_RL": df.family == "PPO_RL", "PPO_RL_S1_8": (df.family == "PPO_RL") & (df.seed <= 8),
        "PPO_RL_S9_20": (df.family == "PPO_RL") & (df.seed >= 9)}
    for k in FAM_INFO:
        if k not in groups:
            groups[k] = df.family == k
    rows = []
    for g, mask in groups.items():
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                d = df[mask & (df.sim == sim) & (df["size"] == n)]
                if d.empty:
                    continue
                w = d.win_pct.tolist()
                rows.append({"group": g, "sim": sim, "size": n, "n_commanders": len(d),
                             "win_mean": rnd(np.mean(w), 3), "draw_mean": rnd(d.draw_pct.mean(), 3),
                             "loss_mean": rnd(d.loss_pct.mean(), 3), "win_sd": rnd(np.std(w, ddof=1), 3) if len(w) > 1 else None,
                             "win_min": min(w), "win_max": max(w), "win_median": rnd(np.median(w), 3),
                             "own_self_crash_mean": rnd(d.own_self_crash_per_battle.mean(), 4),
                             "battles_per_commander": int(d.battles.median())})
    out = pd.DataFrame(rows)
    emit("t1_family_summary.csv", out,
         "Table I summary per family/group, simulator and size: mean W/D/L over commanders (seeds), s.d., range. "
         "SPO_ALL28 / PPO_ALL28 = the 28 paper-protocol commanders per algorithm (8 public + 20 RLlib-style); "
         "*_ORIG16 = the October 16 (public s1-8 + RLlib s1-8).",
         "derived from t1_runs.csv (same formulas as report_v4/final_figures.py and numbers.json D.t1.*)",
         {"group": "family code or pooled group (SPO_ALL28, SPO_ORIG16, RL_S1_8, RL_S9_20, PPO_ALL28, ...)",
          "n_commanders": "number of commanders (seeds)", "win_mean": "mean win rate over commanders (%)",
          "draw_mean": "mean draw rate (%)", "loss_mean": "mean loss rate (%)", "win_sd": "sample s.d. of win rate over commanders (pp)",
          "win_min": "lowest commander win rate (%)", "win_max": "highest commander win rate (%)",
          "win_median": "median commander win rate (%)", "own_self_crash_mean": "mean own self-crashes per battle",
          "battles_per_commander": "battles per commander"}, group="reproduction")
    # cross-check numbers.json D.t1.{orig16,all,rl}.{spo,ppo}.{sim}.{n}
    gm = {("orig16", "spo"): "SPO_ORIG16", ("all", "spo"): "SPO_ALL28", ("rl", "spo"): "RL",
          ("orig16", "ppo"): "PPO_ORIG16", ("all", "ppo"): "PPO_ALL28", ("rl", "ppo"): "PPO_RL"}
    bad = []
    for (sc, a), g in gm.items():
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                ref = nv(f"D.t1.{sc}.{a}.{sim}.{n}v{n}")
                r = out[(out.group == g) & (out.sim == sim) & (out["size"] == n)].iloc[0]
                if not (near(r.win_mean, ref["mean"], 0.051) and near(r.win_sd, ref["sd"], 0.051) and
                        r.n_commanders == ref["n"] and near(r.win_min, ref["min"], 0.051) and near(r.win_max, ref["max"], 0.051)):
                    bad.append(f"{sc}.{a}.{sim}.{n}: ours {r.win_mean}/{r.win_sd}/{r.n_commanders} vs {ref}")
    check(not bad, "t1_family_summary vs numbers.json D.t1.* (mean, sd, n, min, max)", "; ".join(bad) or "all 36 equal")
    # final.json fam means
    bad = []
    for fam, v in FAM.items():
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                ref = v[f"{sim}_mean"][str(n)]
                if not ref:
                    continue
                r = out[(out.group == fam) & (out.sim == sim) & (out["size"] == n)]
                if r.empty or not near(r.win_mean.iloc[0], ref[0], 0.06):   # final.json rounds seeds to 0.1 before averaging
                    bad.append(f"{fam}.{sim}.{n}")
    check(not bad, "t1_family_summary vs final.json fam.*_mean (win)", ", ".join(bad) or "all equal")


def perm_p(a, b, n_mc=200000, seed=7):
    """two-sided permutation p of a mean difference (exact if <= 300k splits, else Monte Carlo; final_figures.py)"""
    if math.comb(len(a) + len(b), len(a)) <= 300000:
        allv = a + b
        obs = abs(st.mean(a) - st.mean(b))
        cnt = tot = 0
        for idx in itertools.combinations(range(len(allv)), len(a)):
            s = set(idx)
            x = [allv[i] for i in idx]
            y = [allv[i] for i in range(len(allv)) if i not in s]
            tot += 1
            cnt += abs(st.mean(x) - st.mean(y)) >= obs - 1e-9
        return cnt / tot
    rng = np.random.default_rng(seed)
    allv = np.asarray(a + b, float)
    obs = abs(np.mean(a) - np.mean(b))
    hits = 0
    for _ in range(n_mc // 10000):
        idx = np.argsort(rng.random((10000, len(allv))), axis=1)
        x = allv[idx[:, :len(a)]].mean(axis=1)
        y = allv[idx[:, len(a):]].mean(axis=1)
        hits += int((np.abs(x - y) >= obs - 1e-9).sum())
    return hits / (n_mc // 10000 * 10000)


def welch(a, b):
    from scipy import stats
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tc = stats.t.ppf(0.975, dfw)
    d = st.mean(a) - st.mean(b)
    return d, d / se, d - tc * se, d + tc * se


def spo_vs_ppo():
    rows = []
    for sc, lab in (("all", "ALL28: 28 MA-SPO vs 28 MA-PPO (8 public + 20 RLlib each)"),
                    ("orig16", "ORIG16: 16 vs 16 (public s1-8 + RLlib s1-8)"), ("rl", "RL20: RLlib-style seeds 1-20 only")):
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                v = nv(f"D.spo_minus_ppo.{sc}.{sim}.{n}v{n}")
                rows.append({"scope": sc.upper(), "description": lab, "sim": sim, "size": n, "diff_pp": v["diff"],
                             "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1], "p_perm": str(v["p_perm"]),
                             "n_spo": v["n"][0], "n_ppo": v["n"][1], "spo_mean": None, "ppo_mean": None,
                             "spo_sd": None, "ppo_sd": None, "source": f"numbers.json:D.spo_minus_ppo.{sc}.{sim}.{n}v{n}"})
    for sim in ("jax", "jsbsim"):
        for key, lab in (("HH", "within public-code update (8 vs 8)"), ("RL", "within RLlib-style update (20 vs 20)"),
                         ("ALL", "pooled (final.json; = ALL28)")):
            for n in SIZES:
                v = F["cmp_spo_ppo"][sim][f"{key}|{n}"]
                rows.append({"scope": "FINAL_" + key, "description": lab, "sim": sim, "size": n, "diff_pp": v["diff"],
                             "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1], "p_perm": str(v["p"]), "n_spo": v["n"][0],
                             "n_ppo": v["n"][1], "spo_mean": v["spo_mean"], "ppo_mean": v["ppo_mean"], "spo_sd": v["spo_sd"],
                             "ppo_sd": v["ppo_sd"], "source": f"final.json:cmp_spo_ppo.{sim}.{key}|{n}"})
    for sim in ("jax", "jsbsim"):
        v = nv(f"D.rl_new_pairs.{sim}.3v3")
        rows.append({"scope": "RL_NEW_S9_20", "description": f"new RLlib-style seeds {v['seeds']}, same-seed pairs: SPO higher in {v['spo_higher']}",
                     "sim": sim, "size": 3, "diff_pp": v["diff"], "ci95_lo": None, "ci95_hi": None, "p_perm": "",
                     "n_spo": 12, "n_ppo": 12, "spo_mean": v["spo_mean"], "ppo_mean": v["ppo_mean"], "spo_sd": None,
                     "ppo_sd": None, "source": f"numbers.json:D.rl_new_pairs.{sim}.3v3"})
    out = pd.DataFrame(rows)
    emit("t1_spo_vs_ppo.csv", out,
         "MA-SPO minus MA-PPO Table I win-rate differences (pp) with Welch 95% CI and permutation p, for several seed "
         "scopes, both simulators and sizes. Paper: +2/+5/+3 pp.",
         L06 + "/numbers.json:D.spo_minus_ppo.*, D.rl_new_pairs.*; " + L06 + "/final.json:cmp_spo_ppo",
         {"scope": "seed scope (ALL28, ORIG16, RL20, FINAL_HH, FINAL_RL, FINAL_ALL, RL_NEW_S9_20)",
          "description": "what is compared", "diff_pp": "mean(MA-SPO) - mean(MA-PPO) win rate (pp)",
          "ci95_lo": "Welch 95% CI lower (pp)", "ci95_hi": "Welch 95% CI upper (pp)",
          "p_perm": "two-sided permutation p (string; '< 5e-06' = no permutation as extreme)",
          "n_spo": "MA-SPO commanders", "n_ppo": "MA-PPO commanders", "spo_mean": "MA-SPO mean win (%)",
          "ppo_mean": "MA-PPO mean win (%)", "spo_sd": "MA-SPO s.d. (pp)", "ppo_sd": "MA-PPO s.d. (pp)"},
         group="reproduction")
    # verify diffs from t1_runs
    bad = []
    for sim in ("jax", "jsbsim"):
        for n in SIZES:
            a = T1[(T1.family.isin(["HH", "RL"])) & (T1.sim == sim) & (T1["size"] == n)].win_pct.tolist()
            b = T1[(T1.family.isin(["PPO", "PPO_RL"])) & (T1.sim == sim) & (T1["size"] == n)].win_pct.tolist()
            d = st.mean(a) - st.mean(b)
            ref = nv(f"D.spo_minus_ppo.all.{sim}.{n}v{n}")["diff"]
            if not near(d, ref, 0.051):
                bad.append(f"{sim}/{n}: {d:.2f} vs {ref}")
    check(not bad, "SPO-PPO diff (28 vs 28) recomputed from t1_runs vs numbers.json", "; ".join(bad) or "6/6 equal")


def update_style():
    rows = []
    for sim in ("jax", "jsbsim"):
        for n in SIZES:
            v = F["cmp_rl_hh"][sim][str(n)]
            rows.append({"scope": "RL20_vs_HH8", "sim": sim, "size": n, "diff_pp": v["diff"], "t": v["t"],
                         "ci95_lo": v["ci95"][0], "ci95_hi": v["ci95"][1], "p_perm": v["p"], "n_rllib": v["n"][0],
                         "n_public": v["n"][1], "derived": 0, "source": f"final.json:cmp_rl_hh.{sim}.{n}"})
            v = F["cmp_rl_hh5"][sim][str(n)]
            rows.append({"scope": "RL5_vs_HH5", "sim": sim, "size": n, "diff_pp": v["diff"], "t": None, "ci95_lo": None,
                         "ci95_hi": None, "p_perm": v["p"], "n_rllib": v["n"][0], "n_public": v["n"][1], "derived": 0,
                         "source": f"final.json:cmp_rl_hh5.{sim}.{n}"})
            v = nv(f"D.rllib_minus_public.spo.orig16.{sim}.{n}v{n}")
            rows.append({"scope": "RL8_vs_HH8", "sim": sim, "size": n, "diff_pp": v["diff"], "t": None, "ci95_lo": None,
                         "ci95_hi": None, "p_perm": v["p_perm"], "n_rllib": 8, "n_public": 8, "derived": 0,
                         "source": f"numbers.json:D.rllib_minus_public.spo.orig16.{sim}.{n}v{n}"})
            # 1 seed and 3 seeds per update (derived from t1_runs; the TMLR text quotes +17 pp and +7.9 pp, t = 1.48)
            for k in (1, 3):
                a = T1[(T1.family == "RL") & (T1.seed <= k) & (T1.sim == sim) & (T1["size"] == n)].win_pct.tolist()
                b = T1[(T1.family == "HH") & (T1.seed <= k) & (T1.sim == sim) & (T1["size"] == n)].win_pct.tolist()
                if len(a) == k and len(b) == k:
                    if k == 1:
                        rows.append({"scope": "RL1_vs_HH1", "sim": sim, "size": n, "diff_pp": rnd(a[0] - b[0], 2), "t": None,
                                     "ci95_lo": None, "ci95_hi": None, "p_perm": None, "n_rllib": 1, "n_public": 1,
                                     "derived": 1, "source": "derived from t1_runs.csv (seed 1 of each update)"})
                    else:
                        d, t, lo, hi = welch(a, b)
                        rows.append({"scope": "RL3_vs_HH3", "sim": sim, "size": n, "diff_pp": rnd(d, 2), "t": rnd(t, 2),
                                     "ci95_lo": rnd(lo, 1), "ci95_hi": rnd(hi, 1), "p_perm": rnd(perm_p(a, b), 3),
                                     "n_rllib": 3, "n_public": 3, "derived": 1,
                                     "source": "derived from t1_runs.csv (seeds 1-3 of each update; Welch t, exact permutation p)"})
    emit("t1_update_style.csv", pd.DataFrame(rows),
         "Commander update style: RLlib-style minus public-code MA-SPO Table I win rate (pp) with 1, 3, 5, 8 and 8-vs-20 "
         "seeds per variant (the +17 pp one-seed effect shrinks to +6.4 pp in JAX 3v3).",
         L06 + "/final.json:cmp_rl_hh, cmp_rl_hh5; numbers.json:D.rllib_minus_public.*; 1- and 3-seed rows derived from t1_runs.csv",
         {"scope": "RL1_vs_HH1 | RL3_vs_HH3 | RL5_vs_HH5 | RL8_vs_HH8 | RL20_vs_HH8", "diff_pp": "mean RLlib - mean public (pp)",
          "t": "Welch t", "ci95_lo": "Welch 95% CI lower", "ci95_hi": "Welch 95% CI upper", "p_perm": "two-sided permutation p",
          "n_rllib": "RLlib-style commanders", "n_public": "public-code commanders", "derived": "1 = computed here from t1_runs.csv"},
         group="causes")
    # single-factor ablations (seed 1)
    ab = []
    for lab, fam, tag in (("public-code update (seed 1)", "HH", "maspo"),
                          ("per-policy minibatch only", "ABL_MB", "base_maspo_rlmb_s1_30M"),
                          ("per-policy critic only", "ABL_CR", "base_maspo_rlcr_s1_30M"),
                          ("RLlib-style update (seed 1)", "RL", "base_maspo_rllib_s1_30M")):
        for n in SIZES:
            r = T1[(T1.tag == tag) & (T1.sim == "jax") & (T1["size"] == n)].iloc[0]
            ab.append({"variant": lab, "family": fam, "tag": tag, "size": n, "win_pct": r.win_pct, "draw_pct": r.draw_pct,
                       "loss_pct": r.loss_pct, "source": r.source})
    emit("t1_update_ablation.csv", pd.DataFrame(ab),
         "Single-factor ablation of the update style (one seed each, JAX Table I): public-code vs per-policy minibatch only "
         "vs per-policy critic only vs full RLlib-style.", "t1_runs.csv (" + L06 + "/final.json:fam.ABL_MB/ABL_CR)",
         {"variant": "update variant"}, group="causes")


# =========================================================================== 4. simulator equivalence
def agresti_z(wa, wb, na, nb):
    pa, pb = wa / 100, wb / 100
    qa, qb = (pa * na + 1) / (na + 2), (pb * nb + 1) / (nb + 2)
    se = math.sqrt(qa * (1 - qa) / (na + 2) + qb * (1 - qb) / (nb + 2))
    return (pb - pa) / se


def sim2sim():
    sp = pd.read_csv(S06 + "/sim2sim_pairs.csv")
    evp = {}
    for tag, tr, n, wa, wb, na, nb in EV["commander_pairs"]:
        evp[(tag, n)] = (tr, wa, wb, na, nb)
    tr_col, zc, bad = [], [], 0
    for _, r in sp.iterrows():
        tag = r.commander[2:] if r.commander.startswith("x_") else r.commander
        n = int(r["size"].split("v")[0])
        e = evp.get((tag, n)) or evp.get((r.commander, n))
        if e is None:
            tr_col.append("")
            bad += 1
        else:
            tr_col.append(e[0])
            if not (near(e[1], r.jax_win_pct, 0.051) and near(e[2], r.jsbsim_win_pct, 0.051)):   # evidence.json: 1 decimal
                bad += 1
        zc.append(rnd(agresti_z(r.jax_win_pct, r.jsbsim_win_pct, r.jax_battles, r.jsbsim_battles), 4))
    sp.insert(2, "trained_in", tr_col)
    sp["z_agresti_caffo"] = zc
    check(bad == 0 and len(sp) == 435, "06/sim2sim_pairs.csv vs evidence.json:commander_pairs (435 pairs, both win rates)",
          f"{len(sp)} rows, {bad} unmatched/different")
    z = np.array(zc, float)
    chi2 = float((z ** 2).sum())
    from scipy import stats
    check(near(chi2, EV["commanders"]["chi2"], 0.5) and near(z.mean(), EV["commanders"]["z_mean"], 0.002),
          "chi2 / z mean recomputed from the 435 pairs vs evidence.json:commanders",
          f"chi2 {chi2:.2f} vs {EV['commanders']['chi2']:.2f}, z mean {z.mean():.4f} vs {EV['commanders']['z_mean']:.4f}, "
          f"p {1 - stats.chi2.cdf(chi2, len(z)):.3f}")
    emit("s2s_pairs.csv", sp,
         "Step 4 of the equivalence: the same commander evaluated in JAX (1000 battles) and JSBSim (300/200/100), 435 "
         "commander-size pairs (145 commanders), with the Agresti-Caffo standardized difference.",
         L06 + "/sim2sim_pairs.csv; trained_in from " + L06 + "/evidence.json:commander_pairs; z derived (evidence_analysis.py formula)",
         {"commander": "result-file tag ('x_' prefix = runs_hier_v4x)", "trained_in": "simulator the commander was trained in",
          "jax_win_pct": "win rate in JAX (%)", "jsbsim_win_pct": "win rate in JSBSim (%)",
          "jsbsim_minus_jax_pp": "JSBSim - JAX (pp)", "jax_battles": "JAX battles", "jsbsim_battles": "JSBSim battles",
          "baseline": "1 = one of the 56 baseline MA-SPO/MA-PPO commanders", "results_dir": "result folder",
          "z_agresti_caffo": "(p_JSBSim - p_JAX) / s.e. with Agresti-Caffo s.e. (expected ~N(0,1) under equivalence)"},
         group="sim2sim")
    rows = []
    for k in ("commanders", "commanders_jax_trained_only", "commanders_draw", "commanders_loss", "skills"):
        v = EV[k]
        rows.append({"subset": k, **{kk: (vv if not isinstance(vv, list) else None) for kk, vv in v.items()},
                     "ci95_lo": v["ci95_mean_diff_pp"][0], "ci95_hi": v["ci95_mean_diff_pp"][1],
                     "ci90_lo": v["ci90_mean_diff_pp"][0], "ci90_hi": v["ci90_mean_diff_pp"][1]})
    for n in SIZES:
        v = EV["commanders_by_size"][str(n)]
        rows.append({"subset": f"commanders_{n}v{n}", **{kk: (vv if not isinstance(vv, list) else None) for kk, vv in v.items()},
                     "ci95_lo": v["ci95_mean_diff_pp"][0], "ci95_hi": v["ci95_mean_diff_pp"][1],
                     "ci90_lo": v["ci90_mean_diff_pp"][0], "ci90_hi": v["ci90_mean_diff_pp"][1]})
    df = pd.DataFrame(rows).drop(columns=["ci95_mean_diff_pp", "ci90_mean_diff_pp"], errors="ignore")
    for c in df.columns:
        if df[c].dtype == float:
            df[c] = df[c].round(6)
    emit("s2s_summary.csv", df,
         "Equivalence statistics of step 4 (JSBSim - JAX win/draw/loss differences) for all 435 pairs, by size, JAX-trained only, "
         "and for 58 skill pairs: mean difference, CIs, TOST margin, standardized-difference moments, chi-square test.",
         L06 + "/evidence.json (commanders, commanders_jax_trained_only, commanders_by_size, commanders_draw, commanders_loss, skills)",
         {"subset": "which pairs", "pairs": "number of pairs", "mean_diff_pp": "mean JSBSim - JAX (pp; skills: kill-rate pp)",
          "tost_margin_pp": "smallest symmetric margin accepted by TOST at alpha=0.05 (= max |90% CI bound|)",
          "mean_abs_diff_pp": "mean |difference| (pp)", "sd_diff_pp": "s.d. of differences (pp)",
          "z_mean": "mean standardized difference", "z_sd": "s.d. of standardized differences",
          "outside_95": "pairs with |z| > 1.96", "expected_outside_95": "expected under N(0,1)", "chi2": "sum of z^2",
          "chi2_df": "degrees of freedom", "chi2_p": "p of the chi-square test (all differences = sampling noise)",
          "ci95_lo": "95% CI of the mean difference, lower", "ci95_hi": "upper", "ci90_lo": "90% CI lower", "ci90_hi": "90% CI upper"},
         group="sim2sim")
    sk = pd.DataFrame(EV["skill_pairs"], columns=["skill_run", "trained_in", "metric_jax", "metric_jsbsim"])
    sk["jsbsim_minus_jax"] = (sk.metric_jsbsim - sk.metric_jax).round(4)
    emit("s2s_skill_pairs.csv", sk,
         "58 skill policies evaluated in both simulators (kill rate for attack skills, task metric otherwise; evidence_analysis.py skill_metric).",
         L06 + "/evidence.json:skill_pairs", {"skill_run": "skill run (task_level_airframe_seed)", "trained_in": "simulator trained in",
                                              "metric_jax": "task metric in JAX (fraction)", "metric_jsbsim": "same metric in JSBSim",
                                              "jsbsim_minus_jax": "difference"}, group="sim2sim")
    rows = []
    for exp, v in EV["training_equivalence"].items():
        for grp in ("jsbsim_trained", "jax_trained"):
            for i, x in enumerate(v[grp]):
                rows.append({"experiment": exp, "trained_in": grp.split("_")[0], "replicate": i + 1, "value": rnd(x, 4),
                             "unit": "kill rate (fraction), JSBSim evaluation" if exp.startswith("skill") else "Table I win rate (%) after 2M steps",
                             "diff_jsbsim_minus_jax": rnd(v["diff"], 4), "perm_p": rnd(v["perm_p"], 4),
                             "min_detectable_diff_80pct": rnd(v.get("min_detectable_diff_80pct"), 3)})
    emit("s2s_training_equivalence.csv", pd.DataFrame(rows),
         "Step 5: training outcomes in each simulator (attack skills L1, 3 seeds each; commanders after 2M steps, 3 JSBSim-trained vs 8 JAX-trained).",
         L06 + "/evidence.json:training_equivalence",
         {"experiment": "skill_cannon_L1_<airframe> | commander_2M_<n>v<n>", "trained_in": "jsbsim | jax", "replicate": "seed index",
          "value": "outcome of that run", "unit": "unit of value", "diff_jsbsim_minus_jax": "mean difference",
          "perm_p": "two-sided permutation p", "min_detectable_diff_80pct": "minimum detectable difference at 80% power"},
         group="sim2sim")
    # divergence (step 1/fig a): running maximum of the 3-D separation, every 10 frames
    rows = []
    for m, af in (("f16", "F-16"), ("A4", "A-4")):
        d = np.load(f"{JX}/results_evidence/divergence_{m}.npz")
        dt = float(d["dt"])
        for key, lab in (("jax", "JAX vs JSBSim"), ("jsb2", "JSBSim vs JSBSim (+1e-9 ft/s)")):
            for i in range(d[key].shape[0]):
                y = np.maximum.accumulate(np.maximum(d[key][i], 1e-12))
                for j in range(9, d[key].shape[1], 10):
                    rows.append({"airframe": af, "series": lab, "run": i, "t_s": round((j + 1) * dt, 3),
                                 "sep_running_max_ft": float(f"{y[j]:.4g}"), "altitude_ft": round(float(d["alt"][i][j]), 1)})
    emit("s2s_divergence.csv", pd.DataFrame(rows),
         "Trajectory divergence of chaotic flight (fig. sim2sim a): running maximum of the 3-D separation between JAX and "
         "JSBSim, and between JSBSim and itself perturbed by 1e-9 ft/s, 6 random-control flights x 60 s per airframe, sampled every 0.1 s.",
         LJX + "/results_evidence/divergence_{f16,A4}.npz (tests/divergence_growth.py); running max derived as paper_figures.py",
         {"airframe": "F-16 | A-4", "series": "which pair of trajectories", "run": "initial-condition index (0-5)", "t_s": "time (s)",
          "sep_running_max_ft": "largest 3-D separation so far (ft), floored at 1e-12", "altitude_ft": "JSBSim altitude at t (ft) ('alt' array)"},
         group="sim2sim")
    # five-step evidence table
    steps = [
        (1, "flight dynamics", "max altitude error over 10 short flights (300 frames, 29 variables)", nv("C.fdm.max_alt_err_ft"), "ft", "numbers.json:C.fdm.max_alt_err_ft"),
        (1, "flight dynamics", "state variables compared per frame", nv("C.fdm.variables"), "count", "numbers.json:C.fdm.variables"),
        (1, "flight dynamics", "short flights (F-16, A-4 x 5 initial conditions)", nv("C.fdm.short_runs"), "count", "numbers.json:C.fdm.short_runs"),
        (2, "lock-step episodes", "episodes with identical ending (step and outcome)", nv("C.lockstep.identical_endings"), "count/total", "numbers.json:C.lockstep.identical_endings"),
        (2, "lock-step episodes", "steps compared", nv("C.lockstep.steps"), "count", "numbers.json:C.lockstep.steps"),
        (2, "lock-step episodes", "steps with observation difference > 1e-4 (opponent near ground)", nv("C.lockstep.mismatched_steps")["steps"], "count", "numbers.json:C.lockstep.mismatched_steps"),
        (2, "lock-step episodes", "commander env: battles / identical / commander steps / mismatched", json.dumps(nv("C.lockstep.commander_env")), "json", "numbers.json:C.lockstep.commander_env"),
        (3, "trainer", "one SPO update from identical weights and batch agrees to", "2e-7 (update size 2.5e-2)", "relative", "TMLR main.tex Sec. 5 step 3 (parity_trainer_hier PASS in sim2sim_jax/results_ctrl4; exact value not in 06 files)"),
        (4, "same-policy evaluation", "commander-size pairs", EV["commanders"]["pairs"], "count", "evidence.json:commanders.pairs"),
        (4, "same-policy evaluation", "mean JSBSim - JAX win difference", round(EV["commanders"]["mean_diff_pp"], 2), "pp", "evidence.json:commanders.mean_diff_pp"),
        (4, "same-policy evaluation", "95% CI of the mean difference", "[%.2f, %.2f]" % tuple(EV["commanders"]["ci95_mean_diff_pp"]), "pp", "evidence.json:commanders.ci95_mean_diff_pp"),
        (4, "same-policy evaluation", "TOST margin (90% CI within +-)", round(EV["commanders"]["tost_margin_pp"], 2), "pp", "evidence.json:commanders.tost_margin_pp"),
        (4, "same-policy evaluation", "chi-square of standardized differences (df) / p", f"{EV['commanders']['chi2']:.1f} ({EV['commanders']['chi2_df']}) / {EV['commanders']['chi2_p']:.2f}", "", "evidence.json:commanders.chi2*"),
        (4, "same-policy evaluation", "skill pairs: mean difference", round(EV["skills"]["mean_diff_pp"], 2), "pp", "evidence.json:skills.mean_diff_pp"),
        (5, "training outcomes", "attack skill F-16: JSBSim- vs JAX-trained kill rate, permutation p", EV["training_equivalence"]["skill_cannon_L1_f16"]["perm_p"], "p", "evidence.json:training_equivalence.skill_cannon_L1_f16"),
        (5, "training outcomes", "attack skill A-4: permutation p", EV["training_equivalence"]["skill_cannon_L1_A4"]["perm_p"], "p", "evidence.json:training_equivalence.skill_cannon_L1_A4"),
        (5, "training outcomes", "commanders after 2M steps: permutation p (3v3/5v5/10v10)",
         "/".join(f"{EV['training_equivalence'][f'commander_2M_{n}v{n}']['perm_p']:.2f}" for n in SIZES), "p", "evidence.json:training_equivalence.commander_2M_*"),
    ]
    emit("s2s_steps.csv", pd.DataFrame(steps, columns=["step", "step_name", "metric", "value", "unit", "source"]),
         "The five-step simulator-equivalence evidence in one table (one row per reported number).",
         L06 + "/numbers.json:C.*, evidence.json; step 3 from TMLR text", {"step": "1-5", "step_name": "name of the step",
                                                                           "metric": "what is measured", "value": "value",
                                                                           "unit": "unit"}, group="sim2sim")
    fv = nv("C.fdm.max_err_by_var")
    emit("s2s_fdm_errors.csv", pd.DataFrame([{"variable": k, "max_abs_error": v} for k, v in fv.items()]),
         "Step 1: largest absolute JAX-JSBSim error per state variable over 10 short flights (units of the JSBSim property: ft, ft/s, rad, psf, lbf).",
         "numbers.json:C.fdm.max_err_by_var", {"variable": "JSBSim property", "max_abs_error": "max |JAX - JSBSim|"}, group="sim2sim")
    rows = []
    for sc in ("all", "base16x2", "base_all"):
        rows.append({"subset": sc, "pairs": nv(f"C.sim2sim.{sc}.pairs"), "commanders": nv(f"C.sim2sim.{sc}.commanders"),
                     "mean_diff_pp": nv(f"C.sim2sim.{sc}.mean_diff_pp"), "sd_pp": nv(f"C.sim2sim.{sc}.sd_pp"),
                     "ci95_lo": nv(f"C.sim2sim.{sc}.ci95_pp")[0], "ci95_hi": nv(f"C.sim2sim.{sc}.ci95_pp")[1],
                     "tost_pp": nv(f"C.sim2sim.{sc}.tost_pp"), "outside95": nv(f"C.sim2sim.{sc}.outside95"),
                     "chi2_p": nv(f"C.sim2sim.{sc}.chi2_p"), "source": f"numbers.json:C.sim2sim.{sc}.*"})
    rows.append({"subset": "oct_2026_10_20", "pairs": nv("C.sim2sim.oct.pairs"), "commanders": None,
                 "mean_diff_pp": nv("C.sim2sim.oct.mean_diff_pp"), "sd_pp": None, "ci95_lo": None, "ci95_hi": None,
                 "tost_pp": nv("C.sim2sim.oct.tost_pp"), "outside95": None, "chi2_p": None, "source": "numbers.json:C.sim2sim.oct.*"})
    emit("s2s_subsets.csv", pd.DataFrame(rows),
         "Equivalence statistics for subsets of commanders (all 435 pairs; the 32 baseline commanders; all 56 baselines; the October report's 126 pairs).",
         "numbers.json:C.sim2sim.*", {"subset": "all | base16x2 | base_all | oct_2026_10_20", "pairs": "pairs", "commanders": "commanders",
                                      "mean_diff_pp": "mean JSBSim - JAX (pp)", "sd_pp": "s.d. (pp)", "ci95_lo": "95% CI lower",
                                      "ci95_hi": "upper", "tost_pp": "TOST margin (+-pp)", "outside95": "pairs outside 95% (expected)",
                                      "chi2_p": "chi-square p"}, group="sim2sim")


# =========================================================================== 5. speed and cost
def speed():
    rows = []
    keys = [k for k in NUM if k.startswith("B.")]
    for k in keys:
        rows.append({"key": k, "value_json": json.dumps(nv(k), ensure_ascii=False), "definition_ko": NUM[k]["def"],
                     "source": NUM[k]["src"][:300]})
    emit("speed_numbers.csv", pd.DataFrame(rows), "All speed / compute-cost numbers of numbers.json (section B).",
         "numbers.json:B.*", {"key": "numbers.json key", "value_json": "value (JSON)", "definition_ko": "definition (Korean)",
                              "source": "original source (truncated)"}, group="speed")
    cpu = nv("B.cpu.cmd_v4.steps_per_s")
    tab = [
        {"task": "commander training, 30M commander steps", "platform": "JSBSim, public code, 32 CPU cores", "value": "143-151",
         "unit": "h (extrapolated from 3 x 2M-step runs)", "source": "numbers.json:B.cpu.cmd_v4.hours_30M"},
        {"task": "commander training, 30M commander steps", "platform": "JAX, A100 1g.10gb MIG slice", "value": nv("B.gpu.cmd_x.1g.hours_30M"),
         "unit": "h", "source": "numbers.json:B.gpu.cmd_x.1g.hours_30M"},
        {"task": "commander training speed", "platform": "JSBSim, public code, 32 CPU cores", "value": "/".join(map(str, cpu)),
         "unit": "commander steps/s (3 seeds)", "source": "numbers.json:B.cpu.cmd_v4.steps_per_s"},
        {"task": "commander training speed", "platform": "JAX, A100 1g slice (median)", "value": nv("B.gpu.cmd_x.1g.steps_per_s")["median"],
         "unit": "commander steps/s", "source": "numbers.json:B.gpu.cmd_x.1g.steps_per_s"},
        {"task": "commander training speed-up", "platform": "JAX 1g slice / CPU", "value": nv("B.speedup.cmd_1g_vs_cpu"), "unit": "x",
         "source": "numbers.json:B.speedup.cmd_1g_vs_cpu"},
        {"task": "skill training, one level (30M steps)", "platform": "JSBSim, public code, CPU (6 jobs at once)",
         "value": "/".join(map(str, nv("B.cpu.skill_v4.hours_per_level"))), "unit": "h [min, median, max]",
         "source": "numbers.json:B.cpu.skill_v4.hours_per_level"},
        {"task": "skill training speed-up", "platform": "JAX 1g slice / CPU", "value": nv("B.speedup.skill_1g_vs_cpu"), "unit": "x",
         "source": "numbers.json:B.speedup.skill_1g_vs_cpu"},
        {"task": "24 skills (3 skills x 2 airframes x L1-L4)", "platform": "JSBSim, 32 CPU cores", "value": "~94", "unit": "h",
         "source": "TMLR main.tex tab:speed; consistent with 4 levels x 23.5 h (median of numbers.json:B.cpu.skill_v4.hours_per_level)"},
        {"task": "24 skills (3 skills x 2 airframes x L1-L4)", "platform": "JAX, A100 MIG slice", "value": "~20", "unit": "h",
         "source": "TMLR main.tex tab:speed [[MISSING: derivation not in ORIG/06; see CHECKS.md]]"},
        {"task": "one Table I evaluation, 3v3, 1000 battles", "platform": "JSBSim, 8 CPU cores",
         "value": round(nv("B.eval.jsbsim_s_per_battle_3v3") * 1000 / 3600, 2), "unit": "h (3.51 s/battle x 1000)",
         "source": "derived from numbers.json:B.eval.jsbsim_s_per_battle_3v3 (TMLR: ~1 h)"},
        {"task": "one Table I evaluation, 3v3, 1000 battles", "platform": "JAX, one GPU slice",
         "value": round(nv("B.eval.jax_s_per_battle_3v3") * 1000 / 60, 1), "unit": "min (0.27 s/battle x 1000)",
         "source": "derived from numbers.json:B.eval.jax_s_per_battle_3v3 (TMLR: ~5 min)"},
        {"task": "evaluation speed-up per battle", "platform": "JSBSim 8 cores / JAX slice", "value": nv("B.eval.speedup_3v3"), "unit": "x",
         "source": "numbers.json:B.eval.speedup_3v3"},
        {"task": "paper's stated commander training time", "platform": "RLlib, 32-core 3.6 GHz CPU (paper)", "value": 30,
         "unit": "h per commander (up to)", "source": "numbers.json:A.paper.quote.training_time"},
        {"task": "GPU slice-hours used in total (approx.)", "platform": "A100 MIG slices + RTX PRO 6000", "value": nv("B.gpu.hours_total_approx"),
         "unit": "slice-h", "source": "numbers.json:B.gpu.hours_total_approx"},
    ]
    emit("speed_table.csv", pd.DataFrame(tab),
         "Wall-clock cost of the two implementations (the TMLR speed table plus supporting measurements).",
         "numbers.json:B.*; TMLR main.tex tab:speed", {"task": "task", "platform": "implementation / hardware", "value": "value",
                                                        "unit": "unit"}, group="speed")
    # per-job skill training throughput (fig. speed)
    rows = []
    for f in sorted(glob.glob(GD + "/HHMARL_AirCombat/repro/state_spec4/*_L[1-4]_*.done")):
        job = os.path.basename(f)[:-5]
        d = jload(f)
        cpu_sps = None
        if d.get("exit") == 0 and d.get("minutes"):
            cmd = d.get("cmd", [])
            steps = float(cmd[cmd.index("--steps_per_level") + 1]) if "--steps_per_level" in cmd else 30e6
            cpu_sps = steps / (60.0 * d["minutes"])
        lg = f"{JX}/runs_v4/{job}/train_log.jsonl"
        jv = []
        if os.path.exists(lg):
            with open(lg) as fh:
                jv = [json.loads(x).get("steps_per_sec") for x in fh]
            jv = [x for x in jv if x]
        rows.append({"job": job, "task": job.split("_")[0], "level": job.split("_")[1], "airframe": job.split("_")[2],
                     "cpu_minutes": d.get("minutes"), "cpu_steps_per_s": rnd(cpu_sps, 1),
                     "jax_median_steps_per_s": rnd(float(np.median(jv)), 1) if jv else None,
                     "source": f"{LGD}/HHMARL_AirCombat/repro/state_spec4/{job}.done; {LJX}/runs_v4/{job}/train_log.jsonl"})
    df = pd.DataFrame(rows)
    emit("speed_skill_jobs.csv", df,
         "Skill-training throughput per job: public HHMARL code with JSBSim on CPU (wall time of the .done record; L4 jobs "
         "resumed from a checkpoint have no wall time) vs our JAX port (median logged steps/s of the same job).",
         LGD + "/HHMARL_AirCombat/repro/state_spec4/*.done; " + LJX + "/runs_v4/*/train_log.jsonl",
         {"job": "task_level_airframe", "task": "cannon (attack) | track (engage) | escape (defend)", "level": "L1-L4",
          "airframe": "f16 | A4", "cpu_minutes": "CPU wall time of the 30M-step level (min)", "cpu_steps_per_s": "CPU steps/s per job",
          "jax_median_steps_per_s": "JAX median steps/s of the same job"}, group="speed")


# =========================================================================== 6. stage curves, training curves
def stage_curves():
    rows = []
    fams = fam_tags()
    for fam in ("HH", "RL", "PPO", "PPO_RL", "D1b", "SAFE", "AMMORAND"):
        for tag in fams[fam]:
            base = tag.replace("_30M", "")
            for M in (5, 10, 15, 20, 25, 30):
                p = f"{RES}/table1_jax_x_{base}_{M}M_3v3.json"
                s = summ(p)
                if s is None and M == 30:
                    p = t1_path(tag, 3, "jax")
                    s = summ(p)
                if s:
                    rows.append({"family": fam, "tag": tag, "seed": seed_of(tag), "step_M": M, "win_pct": pct(s["win"], 2),
                                 "draw_pct": pct(s["draw"], 2), "loss_pct": pct(s["loss"], 2), "source": rel(p)})
    df = pd.DataFrame(rows)
    emit("seed_stage_curves.csv", df,
         "Table I 3v3 win rate (JAX, 1000 battles) measured on the commander snapshots every 5M steps, one series per seed "
         "(public-code seed 1 'maspo' has no snapshots).",
         LRES + "/table1_jax_x_<run>_<M>M_3v3.json (30M point: the final Table I file)",
         {"step_M": "commander training steps (millions)"}, group="seeds")
    bad = 0
    for k in ("HH", "RL", "D1b"):
        for t, pts in F["curves"][k].items():
            for M, w in pts:
                m = df[(df.tag == t + "_30M") & (df.step_M == M)]
                if m.empty or not near(m.win_pct.iloc[0], w, 0.06):
                    bad += 1
    check(bad == 0, "seed_stage_curves vs final.json:curves (HH/RL/D1b)", f"{bad} points differ")


def read_log(run):
    p = os.path.join(run, "train_log.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def smooth_curve(rows, key, grid, win=25):
    if not rows:
        return None
    s = np.array([r["step"] for r in rows], float)
    v = np.array([r.get(key, np.nan) for r in rows], float)
    k = min(win, len(v))
    sm = np.convolve(v, np.ones(k) / k, mode="valid")
    ss = s[k - 1:]
    out = np.interp(grid, ss, sm, left=np.nan, right=np.nan)
    out[grid < ss[0]] = np.nan
    return out


def training_curves():
    grid = np.linspace(0, 30e6, 241)
    run_dir = lambda t: f"{JX}/runs_hier_v4/{t}" if t in ("maspo", "mamars") else f"{JX}/runs_hier_v4x/{t}"
    sets = [("MA-SPO", "HH", t) for t in FAM["HH"]["tags"]] + [("MA-SPO", "RL", t) for t in FAM["RL"]["tags"]] + \
           [("MA-PPO", "PPO", t) for t in FAM["PPO"]["tags"]] + [("MA-PPO", "PPO_RL", t) for t in FAM["PPO_RL"]["tags"]] + \
           [("FC-SPO", "FC", "fcspo_v4")]
    rows, curves = [], {}
    for algo, fam, tag in sets:
        lg = read_log(run_dir(tag))
        for x in lg:
            x["net_kills"] = x.get("kills_per_ep", 0.0) - x.get("deaths_per_ep", 0.0)
        a = smooth_curve(lg, "mean_ep_reward", grid)
        b = smooth_curve(lg, "net_kills", grid)
        if a is None:
            note("training curves", f"missing train_log for {tag}", "MISSING")
            continue
        curves.setdefault(algo, []).append((a, b))
        for g, va, vb in zip(grid, a, b):
            if not np.isnan(va):
                rows.append({"algo": algo, "family": fam, "tag": tag, "seed": seed_of(tag), "step_M": round(g / 1e6, 3),
                             "mean_ep_reward": rnd(va, 4), "net_kills": rnd(vb, 4)})
    emit("curve_commander_training.csv", pd.DataFrame(rows),
         "Commander training curves (paper Fig. 5 analogue): mean episode reward per aircraft and kills minus losses per "
         "training battle (100 commander steps), moving mean over 25 log records, on a 0.125M-step grid. FC-SPO's x axis is "
         "low-level steps.", LJX + "/runs_hier_v4{,x}/<run>/train_log.jsonl (smoothing as paper_figures.py)",
         {"step_M": "training samples (M commander steps; FC-SPO: M low-level steps)",
          "mean_ep_reward": "mean episode reward per aircraft (smoothed)", "net_kills": "kills - losses per episode (smoothed)"},
         group="curves")
    srows = []
    for algo, cs in curves.items():
        A = np.vstack([c[0] for c in cs])
        B = np.vstack([c[1] for c in cs])
        for i, g in enumerate(grid):
            if int((~np.isnan(A[:, i])).sum()) < len(cs):     # only steps covered by every run of the algorithm
                continue
            srows.append({"algo": algo, "step_M": round(g / 1e6, 3), "n_runs": int((~np.isnan(A[:, i])).sum()),
                          "reward_mean": rnd(np.nanmean(A[:, i]), 4), "reward_q25": rnd(np.nanpercentile(A[:, i], 25), 4),
                          "reward_q75": rnd(np.nanpercentile(A[:, i], 75), 4), "net_kills_mean": rnd(np.nanmean(B[:, i]), 4),
                          "net_kills_q25": rnd(np.nanpercentile(B[:, i], 25), 4), "net_kills_q75": rnd(np.nanpercentile(B[:, i], 75), 4)})
    sdf = pd.DataFrame(srows)
    emit("curve_commander_training_summary.csv", sdf,
         "Per-algorithm summary of the commander training curves: mean and interquartile range over seeds (28 MA-SPO, 28 MA-PPO, 1 FC-SPO); "
         "only grid steps covered by every run (logs end at 29.875M; the 30.0M grid point has a single run).",
         "derived from curve_commander_training.csv", {"n_runs": "runs with data at this step", "reward_mean": "mean of smoothed reward",
                                                       "reward_q25": "25th percentile", "reward_q75": "75th percentile",
                                                       "net_kills_mean": "mean kills-losses", "net_kills_q25": "25th pct",
                                                       "net_kills_q75": "75th pct"}, group="curves")
    # check against thesis_data fig5 (30M values)
    for algo, keys in (("MA-SPO", ("HH", "RL")), ("MA-PPO", ("PPO", "PPO_RL"))):
        last = sdf[sdf.algo == algo].iloc[-1]
        note("curve check", f"thesis_data.json fig5 '*_30M' values are the last non-empty grid point of a family mean; at 30.0M only one run has "
             f"data, so e.g. RL 0.807 is a single run's value. All-run mean at {last.step_M}M ({algo}, n={last.n_runs}): reward "
             f"{last.reward_mean}, net kills {last.net_kills_mean}", "AMBIGUITY")
        note("curve check", f"{algo} at 30M: reward {last.reward_mean}, net kills {last.net_kills_mean} (thesis_data fig5 per family: "
             + ", ".join(f"{k} {TD['fig5'][k]['mean_ep_reward_30M']}/{TD['fig5'][k]['net_kills_30M']}" for k in keys) + ")", "INFO")
    # paper Fig. 4 analogue: SPO vs PPO, L1 skills
    grid = np.linspace(0, 30e6, 121)
    rows = []
    for task, tl in (("track", "engage"), ("cannon", "attack"), ("escape", "defend")):
        for m, ml in (("f16", "F-16"), ("A4", "A-4")):
            for algo, d_ in (("SPO", "runs_v4"), ("PPO", "runs_v4_ppoL1")):
                lg = read_log(f"{JX}/{d_}/{task}_L1_{m}")
                if algo == "PPO" and not (lg and lg[-1]["step"] >= 29.9e6):
                    continue
                y = smooth_curve(lg, "mean_ep_reward", grid, win=15)
                if y is None:
                    continue
                for g, v in zip(grid, y):
                    if not np.isnan(v):
                        rows.append({"skill": tl, "task": task, "airframe": ml, "algo": algo, "step_M": round(g / 1e6, 3),
                                     "mean_ep_reward": rnd(v, 4)})
    df = pd.DataFrame(rows)
    emit("curve_skill_l1.csv", df,
         "L1 skill training with SPO vs PPO (paper Fig. 4 analogue; one run per algorithm and skill), mean episode reward, moving mean over 15 log records.",
         LJX + "/runs_v4/<task>_L1_<airframe>/train_log.jsonl (SPO), runs_v4_ppoL1/... (PPO)",
         {"skill": "attack | engage | defend", "task": "cannon | track | escape (code names)", "airframe": "F-16 | A-4",
          "algo": "SPO | PPO", "step_M": "training samples (M low-level steps)", "mean_ep_reward": "mean episode reward (smoothed)"},
         group="curves")
    for k, v in TD["fig4"].items():
        task, m = k.split("_")
        for algo, ref in v.items():
            d = df[(df.task == task) & (df.airframe == ("F-16" if m == "f16" else "A-4")) & (df.algo == algo)]
            if not d.empty and not near(d.mean_ep_reward.iloc[-1], ref, 0.002):
                note("fig4 check", f"{k}/{algo}: {d.mean_ep_reward.iloc[-1]} vs thesis_data {ref}", "MISMATCH")


# =========================================================================== 7. ammunition rule
def ammo():
    rows = []
    fams = fam_tags()
    tag_fam = {t: k for k, ts in fams.items() for t in ts}
    for tag, v in F["ammo"].items():
        if tag.startswith("attack_rule") or tag.endswith("@10"):
            continue
        for n in SIZES:
            unl = v.get(str(n))
            t10 = T1[(T1.tag == tag) & (T1.sim == "jax") & (T1["size"] == n)]
            if not unl:
                continue
            rows.append({"family": tag_fam.get(tag, ""), "tag": tag, "seed": seed_of(tag), "size": n,
                         "win_10bursts_pct": t10.win_pct.iloc[0] if not t10.empty else None,
                         "draw_10bursts_pct": t10.draw_pct.iloc[0] if not t10.empty else None,
                         "loss_10bursts_pct": t10.loss_pct.iloc[0] if not t10.empty else None,
                         "win_unlimited_pct": unl[0], "draw_unlimited_pct": unl[1], "loss_unlimited_pct": unl[2],
                         "source": f"10 bursts: t1_runs.csv; unlimited: final.json:ammo.{tag} ({LRES}/ammo1000_jax_<tag>_<n>v<n>.json)"})
    for tag in fams["AMMORAND"]:
        for n in SIZES:
            p = f"{RES}/ammo1000_jax_{tag}_{n}v{n}.json"
            s = summ(p)
            t10 = T1[(T1.tag == tag) & (T1.sim == "jax") & (T1["size"] == n)]
            if s:
                rows.append({"family": "AMMORAND", "tag": tag, "seed": seed_of(tag), "size": n,
                             "win_10bursts_pct": t10.win_pct.iloc[0], "draw_10bursts_pct": t10.draw_pct.iloc[0],
                             "loss_10bursts_pct": t10.loss_pct.iloc[0], "win_unlimited_pct": pct(s["win"], 2),
                             "draw_unlimited_pct": pct(s["draw"], 2), "loss_unlimited_pct": pct(s["loss"], 2), "source": rel(p)})
    ar10, arun = F["ammo"]["attack_rule_10"], F["ammo"]["attack_rule"]
    for n in SIZES:
        a, b = ar10.get(str(n)), arun.get(str(n))
        rows.append({"family": "rule", "tag": "attack_rule", "seed": None, "size": n,
                     "win_10bursts_pct": a[0] if a else None, "draw_10bursts_pct": a[1] if a else None,
                     "loss_10bursts_pct": a[2] if a else None, "win_unlimited_pct": b[0] if b else None,
                     "draw_unlimited_pct": b[1] if b else None, "loss_unlimited_pct": b[2] if b else None,
                     "source": "final.json:ammo.attack_rule_10 (measure_attack_base) / ammo.attack_rule"})
    df = pd.DataFrame(rows)
    emit("ammo_per_commander.csv", df,
         "The undocumented ammunition rule (N2): the same commanders evaluated with the public code's 10 cannon bursts per "
         "aircraft and with unlimited ammunition (1000 bursts, both teams), JAX 1000 battles. October evaluation: covers "
         "public-code MA-SPO s1-8, RLlib-style s1-8, X, C0, D1b, MA-PPO public s1-8 (s3 missing) and RLlib s1-8, the "
         "always-attack rule; plus AMMORAND (D1b trained with a random burst limit).",
         L06 + "/final.json:ammo; " + LRES + "/ammo1000_jax_*.json; 10-burst values from t1_runs.csv",
         {"win_10bursts_pct": "win rate with 10 bursts per aircraft (%)", "draw_10bursts_pct": "draw (%)", "loss_10bursts_pct": "loss (%)",
          "win_unlimited_pct": "win rate with unlimited ammunition (%)", "draw_unlimited_pct": "draw (%)", "loss_unlimited_pct": "loss (%)"},
         group="causes")
    # H.ammo.unlimited.* cross-check (16 MA-SPO = HH + RL s1-8)
    for n in SIZES:
        d = df[df.family.isin(["HH", "RL"]) & (df["size"] == n)]
        ref = nv(f"H.ammo.unlimited.spo.{n}v{n}")
        check(len(d) == ref["commanders"] and near(d.win_unlimited_pct.mean(), ref["unlimited"], 0.051) and
              near(d.win_10bursts_pct.mean(), ref["ten_bursts"], 0.051),
              f"ammo MA-SPO {n}v{n} vs numbers.json:H.ammo.unlimited.spo", f"{len(d)} cmd, 10b {d.win_10bursts_pct.mean():.2f} vs "
              f"{ref['ten_bursts']}, unl {d.win_unlimited_pct.mean():.2f} vs {ref['unlimited']}")
        d = df[df.family.isin(["PPO", "PPO_RL"]) & (df["size"] == n)]
        ref = nv(f"H.ammo.unlimited.ppo.{n}v{n}")
        check(len(d) == ref["commanders"] and near(d.win_unlimited_pct.mean(), ref["unlimited"], 0.051),
              f"ammo MA-PPO {n}v{n} vs numbers.json:H.ammo.unlimited.ppo", f"{len(d)} cmd, unl {d.win_unlimited_pct.mean():.2f} vs {ref['unlimited']}")
    # commanders trained with unlimited ammunition: Table I files are unlimited, '@10' = 10 bursts
    rows = []
    for fam in ("AMMO_BASE", "AMMO_D1B"):
        for tag in FAM[fam]["tags"]:
            for n in SIZES:
                u = T1[(T1.tag == tag) & (T1.sim == "jax") & (T1["size"] == n)]
                t = F["ammo"].get(tag + "@10", {}).get(str(n))
                rows.append({"family": fam, "tag": tag, "seed": seed_of(tag), "size": n, "win_unlimited_pct": u.win_pct.iloc[0],
                             "win_10bursts_pct": t[0] if t else None, "draw_10bursts_pct": t[1] if t else None,
                             "loss_10bursts_pct": t[2] if t else None,
                             "source": f"unlimited: {LRES}/table1_jax_x_{tag}_{n}v{n}.json (num_missiles 1000); 10 bursts: final.json:ammo.{tag}@10"})
    emit("ammo_trained_unlimited.csv", pd.DataFrame(rows),
         "Commanders trained with unlimited ammunition, evaluated with unlimited ammunition and with 10 bursts (the evaluation rule decides the score).",
         L06 + "/final.json:fam.AMMO_BASE/AMMO_D1B, ammo.<tag>@10", {"win_unlimited_pct": "win with unlimited ammunition (%)",
                                                                   "win_10bursts_pct": "win with 10 bursts (%)"}, group="causes")
    rows = []
    for k, v in F["measure"].items():
        c, d, n = k.split("|")
        rows.append({"commander": {"attack": "always-attack rule", "A": "paper-protocol MA-SPO seed 1 ('maspo')",
                                   "D1b_s1": "D1b seed 1"}[c], "code": c, "condition": d, "size": int(n),
                     "win_pct": v["wdl"][0], "draw_pct": v["wdl"][1], "loss_pct": v["wdl"][2], "bursts_own_per_battle": v["bursts_own"],
                     "bursts_opp_per_battle": v["bursts_opp"], "own_out_of_ammo_pct": v["own_empty"], "opp_out_of_ammo_pct": v["opp_empty"],
                     "own_self_crash_per_battle": v["own_crash"], "opp_self_crash_per_battle": v["opp_crash"],
                     "own_losses_per_battle": v["own_losses"], "own_shot_down_per_battle": v["own_shot"], "kills_per_battle": v["kills"],
                     "mean_len_cmd_steps": v["len"], "source": f"final.json:measure.{k} ({LRES}/measure_{c}_{d}_{n}v{n}.json)"})
    emit("ammo_measure.csv", pd.DataFrame(rows),
         "Measurement runs for N1 (skill distance normalization 50 km: 'rel50') and N2 (ammunition: 'ammo1000'): ammunition use, "
         "share of aircraft out of ammunition at the end, crashes, kills (JAX, 3v3 and 10v10).",
         L06 + "/final.json:measure", {"commander": "who plays", "code": "commander code", "condition": "base | rel50 | ammo1000 | rel50_ammo1000",
                                       "bursts_own_per_battle": "cannon bursts used by our team per battle",
                                       "bursts_opp_per_battle": "bursts used by the opponents", "own_out_of_ammo_pct": "our aircraft out of ammunition at the end (%)",
                                       "opp_out_of_ammo_pct": "opponent aircraft out of ammunition (%)"}, group="causes")


# =========================================================================== 8. crash causes
def crashes():
    rows = []
    for k, v in F["crash"].items():
        m = re.match(r"(cpu300|gpu)_(A|D1b_s1|attack|safe)_(.*)_(\d+)v\d+$", k)
        plat, cmdr, rest, n = m.groups() if m else ("", "", k, "0")
        r = {"key": k, "platform": {"cpu300": "JAX on CPU, 300 battles", "gpu": "JAX on GPU"}.get(plat, plat),
             "commander": {"A": "paper-protocol MA-SPO seed 1", "D1b_s1": "D1b seed 1", "attack": "always-attack rule",
                           "safe": "MA-SPO retrained on safe skills"}.get(cmdr, cmdr),
             "variant": rest, "size": int(n), "win_pct": v["wdl"][0], "draw_pct": v["wdl"][1], "loss_pct": v["wdl"][2],
             "kills_per_battle": v["kills"], "own_losses_per_battle": v["own_losses"], "own_shot_down_per_battle": v["own_shot"],
             "own_self_crash_per_battle": v["own_crash"], "opp_self_crash_per_battle": v["opp_crash"],
             "opp_shot_by_us_per_battle": rnd(v["kills"] - v["opp_crash"], 3), "mean_len_cmd_steps": v["len"]}
        for side in ("own", "opp"):
            for kk, vv in v[side + "_reason"].items():
                r[f"{side}_crash_{kk}_per_battle"] = vv
        for kk, vv in v["own_by_skill"].items():
            r[f"own_crash_during_{kk}_per_battle"] = vv
        r["own_crash_time_q1_s"], r["own_crash_time_median_s"], r["own_crash_time_q3_s"] = v["own_t"]
        for kk, vv in v["opts"].items():
            r[f"option_{kk.split('(')[0]}_pct"] = pct(vv, 2)
        r["source"] = f"final.json:crash.{k} ({LRES}/crashdiag/...)"
        rows.append(r)
    df = pd.DataFrame(rows)
    emit("crash_diagnosis.csv", df,
         "Crash diagnosis per battle (3v3 and 10v10): own and opponent losses split into shot down vs self-crash causes "
         "(floor 2.5 km, ceiling 10 km, map boundary, 9 g overload, diverged, unexplained), crash times, crashes by active skill. "
         "'cpu300_*' = 300 battles on CPU (the fig. crash rows); 'gpu_*' with different skill libraries "
         "(runs_v4 = original skills, runs_v4lf / lf2lib_lf2 / lf2alt = safer attack skills; cf16cA4 = attack skills replaced, "
         "tf16tA4ef16eA4 = all six skills replaced).",
         L06 + "/final.json:crash (from " + LRES + "/crashdiag/*.json)",
         {"key": "final.json key", "platform": "where the evaluation ran", "commander": "our team", "variant": "evaluation variant / skill library",
          "opp_shot_by_us_per_battle": "opponents shot down by our team = kills - opponent self-crashes",
          "own_crash_floor_per_battle": "own crashes below the 2.5 km floor per battle", "own_crash_ceiling_per_battle": "above the 10 km ceiling",
          "own_crash_boundary_per_battle": "leaving the map", "own_crash_overload_per_battle": "over 9 g",
          "own_crash_diverged_per_battle": "numerical divergence", "own_crash_unexplained_per_battle": "no cause found",
          "own_crash_time_median_s": "median time of own crashes in the battle (s)",
          "own_crash_during_attack_per_battle": "own crashes while flying the attack skill (similar for engage/defend)"},
         group="causes")
    shutil.copy2(S06 + "/loss_causes.csv", os.path.join(OUT, "crash_loss_causes.csv"))
    lc = pd.read_csv(S06 + "/loss_causes.csv")
    MANIFEST["crash_loss_causes.csv"] = {
        "desc": "Own-loss accounting (verbatim copy): own losses split into self-crashes and shot down, per algorithm, seed scope "
                "(orig16 / all), simulator and size; lost battles only; opponent self-crashes; cause breakdown where diagnosed.",
        "source": L06 + "/loss_causes.csv", "rows": int(len(lc)), "group": "causes", "format": "csv",
        "columns": {c: "" for c in lc.columns}}
    MANIFEST["crash_loss_causes.csv"]["columns"].update({
        "scope": "orig16 (16 commanders) | all (28) | diag (diagnosed subset)", "commanders": "commanders pooled",
        "own_losses": "own aircraft lost (sum)", "own_self_crash": "of which self-crashes", "own_shot_down": "of which shot down",
        "self_crash_share_pct": "self-crash share of own losses (%)", "lost_battles": "battles lost",
        "lost_with_any_self_crash_pct": "lost battles with >= 1 own self-crash (%)", "seeds": "seed description (Korean)"})
    # crash vs win, per commander (MA-SPO and MA-PPO main commanders)
    d = T1[T1.family.isin(list(MAIN28))][["algo", "update", "family", "tag", "seed", "sim", "size", "win_pct",
                                          "own_self_crash_per_battle", "own_shot_down_per_battle", "source"]]
    emit("crash_vs_win.csv", d.reset_index(drop=True),
         "Per commander: Table I win rate vs own self-crashes per battle (28 MA-SPO + 28 MA-PPO, JAX and JSBSim, 3 sizes). "
         "JAX seed-1 file ('maspo') predates the crash counter (empty in JAX).",
         "subset of t1_runs.csv", {}, group="causes")
    rows = []
    for n in SIZES:
        v = F["crash_corr"][str(n)]
        rows.append({"scope": "MA-SPO paper-protocol (final.json)", "sim": "jax", "size": n, "n_commanders": v["n"], "r": v["r"],
                     "slope_pp_per_crash": v["slope"], "source": f"final.json:crash_corr.{n}"})
    for a in ("spo", "both"):
        for sc in ("orig16", "all"):
            for sim in ("jax", "jsbsim"):
                v = nv(f"E.corr.{a}.{sc}.{sim}.3v3")
                rows.append({"scope": f"{'MA-SPO' if a == 'spo' else 'MA-SPO+MA-PPO'} {sc}", "sim": sim, "size": 3,
                             "n_commanders": v["commanders"], "r": v["r"], "slope_pp_per_crash": v["slope_pp_per_crash"],
                             "source": f"numbers.json:E.corr.{a}.{sc}.{sim}.3v3"})
    # recompute from t1_runs (MA-SPO 28)
    for sim in ("jax", "jsbsim"):
        for n in SIZES:
            x = d[(d.algo == "MA-SPO") & (d.sim == sim) & (d["size"] == n)].dropna(subset=["own_self_crash_per_battle"])
            r = np.corrcoef(x.own_self_crash_per_battle, x.win_pct)[0, 1]
            sl = np.polyfit(x.own_self_crash_per_battle, x.win_pct, 1)[0]
            rows.append({"scope": "MA-SPO 28 (recomputed from t1_runs)", "sim": sim, "size": n, "n_commanders": len(x), "r": rnd(r, 3),
                         "slope_pp_per_crash": rnd(sl, 1), "source": "derived from crash_vs_win.csv"})
    emit("crash_corr.csv", pd.DataFrame(rows),
         "Correlation across commanders between Table I win rate and own self-crashes per battle, and the least-squares slope "
         "(pp of win rate per extra self-crash per battle).", L06 + "/final.json:crash_corr; numbers.json:E.corr.*; recomputed rows",
         {"scope": "commander set", "n_commanders": "commanders", "r": "Pearson r", "slope_pp_per_crash": "slope (pp per self-crash/battle)"},
         group="causes")


# =========================================================================== 9. team size and attrition model
def p_win(q, n):
    return sum(math.comb(n - 1 + k, k) * q ** n * (1 - q) ** k for k in range(n))


def teamsize():
    rows = []
    for tag in FAM["HH"]["tags"] + FAM["RL"]["tags"]:
        fam = "HH" if tag in FAM["HH"]["tags"] else "RL"
        r = {"family": fam, "tag": tag, "seed": seed_of(tag)}
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                x = T1[(T1.tag == tag) & (T1.sim == sim) & (T1["size"] == n)]
                r[f"win_{sim}_{n}v{n}"] = x.win_pct.iloc[0] if not x.empty else None
        for n in SIZES:
            s = summ(t1_path(tag, n, "jax"))
            q = s["kills_per_ep"] / (s["kills_per_ep"] + s["own_losses_per_ep"]) if s and (s["kills_per_ep"] + s["own_losses_per_ep"]) > 0 else None
            r[f"kill_share_q_{n}v{n}"] = rnd(q, 4)
        rows.append(r)
    df = pd.DataFrame(rows)
    emit("teamsize_per_commander.csv", df,
         "Team-size trend per paper-protocol MA-SPO commander (trained in 3v3, evaluated unchanged at 3/5/10): win rate per size "
         "and simulator, and q = share of all aircraft losses that fall on the opponent (kills / (kills + own losses), JAX).",
         "t1_runs.csv; q from " + LRES + "/table1_jax_*.json (kills_per_ep, own_losses_per_ep) as report_v4/final_figures.py",
         {"win_jax_3v3": "JAX win rate at 3v3 (%) (likewise 5v5, 10v10, jsbsim)",
          "kill_share_q_3v3": "q at 3v3 (likewise 5v5, 10v10)"}, group="causes")
    ts = F["teamsize"]
    rows = []
    for sim in ("jax", "jsbsim"):
        w = df[[f"win_{sim}_{n}v{n}" for n in SIZES]].dropna().values
        rows.append({"sim": sim, "n": len(w), "n_decreasing": int(sum(a > b > c for a, b, c in w)),
                     "n_increasing": int(sum(a < b < c for a, b, c in w)), "n_10v10_gt_3v3": int(sum(c > a for a, b, c in w)),
                     "d10_minus_3_min": rnd(min(c - a for a, b, c in w), 1), "d10_minus_3_max": rnd(max(c - a for a, b, c in w), 1)})
        ref = ts[sim]
        r = rows[-1]
        check(r["n"] == ref["n"] and r["n_decreasing"] == ref["n_dec"] and r["n_increasing"] == ref["n_inc"] and
              r["n_10v10_gt_3v3"] == ref["n_10_gt_3"] and near(r["d10_minus_3_min"], ref["d_min"], 0.06) and
              near(r["d10_minus_3_max"], ref["d_max"], 0.06), f"team-size trend {sim} vs final.json:teamsize", f"{r} vs {ref}")
    summary = {"trend": rows, "q_mean_ours_jax": ts["q_mean"], "q_required_for_paper": ts["q_paper"],
               "model_win_at_mean_q": ts["model_win_at_mean_q"], "paper_win": {"3": 90, "5": 87, "10": 83},
               "model": "P(win | q, n) = sum_{k=0}^{n-1} C(n-1+k, k) q^n (1-q)^k  (each aircraft loss falls on the opponent "
                        "with probability q; the side that loses n aircraft first loses) -- report_v4/final_figures.py p_win()"}
    emit_json("teamsize_summary.json", summary,
              "Team-size trend counts (how many of the 28 commanders decrease/increase with team size) and the attrition-model "
              "numbers: mean q per size (ours), q needed to produce the paper's 90/87/83 %, model win rate at our mean q.",
              L06 + "/final.json:teamsize (recomputed counts in 'trend')",
              {"trend": "list per simulator: n, n_decreasing, n_increasing, n_10v10_gt_3v3, d10_minus_3_min/max (pp)",
               "q_mean_ours_jax": "mean kill share q per size (JAX)", "q_required_for_paper": "q that gives the paper's win rate",
               "model_win_at_mean_q": "P(win) of the model at our q (%)"}, group="causes")
    qs = np.round(np.arange(0.40, 0.8501, 0.005), 3)
    rows = [{"q": q, "size": n, "p_win_pct": round(100 * p_win(q, n), 3)} for q in qs for n in SIZES]
    emit("teamsize_attrition_model.csv", pd.DataFrame(rows),
         "Attrition model curve (derived, no data): probability of winning an n-vs-n battle when each loss falls on the opponent with probability q.",
         "formula of report_v4/final_figures.py p_win()", {"q": "kill share (probability that a loss falls on the opponent)",
                                                           "p_win_pct": "model win probability (%)"}, group="causes")


# =========================================================================== 10. option shares
def options():
    rows = []
    ob = TD["option_by_size"]
    lab = {"HH": ("MA-SPO", "public"), "RL": ("MA-SPO", "rllib"), "PPO": ("MA-PPO", "public"), "PPO_RL": ("MA-PPO", "rllib"),
           "MARS": ("MA-MARS", "public")}
    tags = fam_tags()
    for k, v in ob["ours"].items():
        for n in SIZES:
            x = v.get(str(n))
            if x:
                rows.append({"source_kind": "ours", "family": k, "algo": lab[k][0], "update": lab[k][1], "size": n,
                             "n_commanders": len(TD["fam_tags"][k]), "attack_pct": x[0], "engage_pct": x[1], "defend_pct": x[2],
                             "source": f"thesis_data.json:option_by_size.ours.{k}.{n} (JAX Table I option_freq, seed mean)"})
    for m, v in ob["paper"].items():
        for n in SIZES:
            x = v[str(n)]
            rows.append({"source_kind": "paper", "family": "", "algo": m, "update": "", "size": n, "n_commanders": None,
                         "attack_pct": x[0], "engage_pct": x[1], "defend_pct": x[2], "source": "paper Table I (thesis_data.json:option_by_size.paper)"})
    df = pd.DataFrame(rows)
    emit("option_by_size.csv", df,
         "Option (skill) shares chosen by the commanders per battle size: ours (JAX Table I, mean over seeds) vs the paper's Table I.",
         L06 + "/thesis_data.json:option_by_size", {"source_kind": "ours | paper", "n_commanders": "seeds averaged",
                                                    "attack_pct": "attack share (%)", "engage_pct": "engage share (%)", "defend_pct": "defend share (%)"},
         group="options")
    # recompute ours from t1_runs
    bad = []
    for k in ("HH", "RL", "PPO"):
        for n in SIZES:
            x = T1[(T1.family == k) & (T1.sim == "jax") & (T1["size"] == n)].attack_share_pct.mean()
            ref = df[(df.family == k) & (df["size"] == n)].attack_pct.iloc[0]
            if not near(x, ref, 0.06):
                bad.append(f"{k}/{n}: {x:.2f} vs {ref}")
    check(not bad, "option shares (attack) recomputed from t1_runs vs thesis_data", "; ".join(bad) or "9/9 equal")
    rows = [{"family": k, "attack_pct": v["attack"], "engage_pct": v["engage"], "defend_pct": v["defend"]}
            for k, v in F["option_freq_3v3"].items()]
    emit("option_3v3_family.csv", pd.DataFrame(rows), "Mean option shares at 3v3 (JAX) per family.", L06 + "/final.json:option_freq_3v3",
         {"attack_pct": "attack share (%)", "engage_pct": "engage (%)", "defend_pct": "defend (%)"}, group="options")
    # optcond (raw)
    grp = {**{f"HH{i}": "MA-SPO public-code" for i in range(1, 6)}, **{f"RL{i}": "MA-SPO RLlib-style" for i in range(1, 6)},
           **{f"D1b{i}": "D1b" for i in (1, 2, 3)}, "ATK": "always-attack rule", "MARS": "MA-MARS", "PPO": "MA-PPO", "X1": "X"}
    rows, raw = [], {}
    for f in sorted(glob.glob(f"{RES}/optcond/*_3v3.json")):
        name = os.path.basename(f).split("_3v3")[0]
        d = jload(f)
        raw[name] = d
        for feat, bins in d["by"].items():
            for b in bins:
                sh = b["share"]
                lo, hi = (b["bin"][0], b["bin"][1]) if isinstance(b["bin"], list) else (b["bin"], b["bin"])
                rows.append({"commander": name, "group": grp.get(name, name), "decisions_total": d["decisions"], "feature": feat,
                             "bin_lo": lo, "bin_hi": hi, "n": b["n"],
                             "attack_share": sh[0], "engage_share": sh[1], "defend_share": sh[2],
                             "source": f"{LRES}/optcond/{name}_3v3.json"})
    emit("optcond_bins.csv", pd.DataFrame(rows),
         "When does a commander attack? Every decision of 500 Table I 3v3 battles per commander (JAX), binned by situation: distance "
         "to the nearest opponent (km), own ATA to it (deg), that opponent's ATA to us ('threat', deg; 0 = it aims at us), own altitude (km).",
         LRES + "/optcond/<commander>_3v3.json (commander codes as in the cross-play league)",
         {"commander": "league code (HH1-5 public-code s1-5, RL1-5 RLlib s1-5, D1b1-3, X1, MARS, PPO, ATK)", "group": "commander group",
          "decisions_total": "decisions recorded", "feature": "dist_km | ata_deg | threat_deg | alt_km (fig. optcond) | bursts (bursts used by the aircraft) | own_alive | opp_alive (aircraft alive)",
          "bin_lo": "bin lower edge (scalar features: the value)",
          "bin_hi": "bin upper edge (181 deg / 100 km = open end)", "n": "decisions in the bin",
          "attack_share": "fraction choosing attack", "engage_share": "fraction engage", "defend_share": "fraction defend"},
         group="options")
    rows = []
    groups = {"MA-SPO public-code": [f"HH{i}" for i in range(1, 6)], "MA-SPO RLlib-style": [f"RL{i}" for i in range(1, 6)],
              "D1b": ["D1b1", "D1b2", "D1b3"]}
    for gl, mem in groups.items():
        mem = [m for m in mem if m in raw]
        for feat in raw[mem[0]]["by"]:
            for bi, b in enumerate(raw[mem[0]]["by"][feat]):
                tot = sum(raw[m]["by"][feat][bi]["n"] for m in mem)
                sh = [sum((raw[m]["by"][feat][bi]["share"][o] or 0) * raw[m]["by"][feat][bi]["n"] for m in mem) / tot
                      if tot >= 200 else None for o in range(3)]
                lo, hi = (b["bin"][0], b["bin"][1]) if isinstance(b["bin"], list) else (b["bin"], b["bin"])
                rows.append({"group": gl, "members": " ".join(mem), "feature": feat, "bin_lo": lo, "bin_hi": hi,
                             "n": tot, "attack_pct": rnd(100 * sh[0], 2) if sh[0] is not None else None,
                             "engage_pct": rnd(100 * sh[1], 2) if sh[1] is not None else None,
                             "defend_pct": rnd(100 * sh[2], 2) if sh[2] is not None else None})
    emit("optcond_groups.csv", pd.DataFrame(rows),
         "Option shares by situation pooled per commander group (decision-weighted; empty where a bin has < 200 decisions), as in fig. optcond.",
         "derived from optcond_bins.csv (paper_figures.py aggregation)", {"members": "commanders pooled", "n": "decisions",
                                                                          "attack_pct": "attack share (%)", "engage_pct": "engage (%)",
                                                                          "defend_pct": "defend (%)"}, group="options")
    rows = [{"commander": k, "group": grp.get(k, k), "attack_share": v["overall"][0], "engage_share": v["overall"][1],
             "defend_share": v["overall"][2], "decisions": v["decisions"]} for k, v in raw.items()]
    emit("optcond_overall.csv", pd.DataFrame(rows), "Overall option shares of the 17 optcond commanders (500 battles each).",
         LRES + "/optcond/*_3v3.json:overall", {"attack_share": "fraction attack", "engage_share": "engage", "defend_share": "defend",
                                                 "decisions": "decisions"}, group="options")


# =========================================================================== 11. duel
def duel():
    rows = []
    paper = {"f16": (64, 21, 15), "A4": (56, 25, 19)}
    var = {"base_h1000": "JAX: base (crash rules on L4 only)", "sym_h1000": "JAX: crash rules on both",
           "swap_h1000": "JAX: sides swapped (rules on L3 only)", "swapsym_h1000": "JAX: swapped, rules on both",
           "base_h10000": "JAX: base, 10x horizon", "sym_h10000": "JAX: rules on both, 10x horizon"}
    for m, af in (("f16", "F-16"), ("A4", "A-4")):
        w, d, l_ = paper[m]
        rows.append({"airframe": af, "variant": "paper", "label": "paper (reported)", "win_incl_mutual_pct": w, "draw_pct": d,
                     "loss_pct": l_, "mutual_pct": None, "l4_shot_pct": None, "l4_crash_pct": None, "l3_shot_pct": None,
                     "l3_crash_pct": None, "mean_len_steps": None, "battles": None, "source": "paper p.5 (paper_reported.csv)"})
        p = f"{RES}/duel_cannon_{m}_jaxv4.json"
        s = summ(p)
        rows.append({"airframe": af, "variant": "jsbsim_hhmarl", "label": "JSBSim, HHMARL duel script", "win_incl_mutual_pct": pct(s["win"], 2),
                     "draw_pct": pct(s["draw"], 2), "loss_pct": pct(s["loss"], 2), "mutual_pct": pct(s["mutual_destruction"], 2),
                     "l4_shot_pct": None, "l4_crash_pct": None, "l3_shot_pct": None, "l3_crash_pct": None,
                     "mean_len_steps": rnd(s["mean_len"], 1), "battles": s["episodes"], "source": rel(p)})
        for k, lab in var.items():
            v = TD["duel_jax"][f"{m}_{k}"]
            rows.append({"airframe": af, "variant": k, "label": lab, "win_incl_mutual_pct": pct(v["hhmarl_win_incl_mutual"], 2),
                         "draw_pct": pct(v["draw"], 2), "loss_pct": pct(v["loss"], 2), "mutual_pct": pct(v["mutual"], 2),
                         "l4_shot_pct": pct(v["l4_shot"], 2), "l4_crash_pct": pct(v["l4_crash"], 2), "l3_shot_pct": pct(v["l3_shot"], 2),
                         "l3_crash_pct": pct(v["l3_crash"], 2), "mean_len_steps": rnd(v["mean_len"], 1), "battles": v["episodes"],
                         "source": f"thesis_data.json:duel_jax.{m}_{k} ({LRES}/duel/{m}_{k}.json)"})
    emit("duel_variants.csv", pd.DataFrame(rows),
         "L4-vs-L3 attack-skill duel (one-on-one), outcome for the L4 skill under the paper, the HHMARL duel script in JSBSim, and six "
         "JAX protocol variants (crash rules on one or both sides, sides swapped, 10x horizon).",
         L06 + "/thesis_data.json:duel_jax; " + LRES + "/duel_cannon_*_jaxv4.json; paper p.5",
         {"variant": "variant code", "label": "description", "win_incl_mutual_pct": "L4 win incl. mutual kills (%) (HHMARL counts mutual kills as wins, N13)",
          "mutual_pct": "mutual kills (%)", "l4_shot_pct": "L4 shot down (%)", "l4_crash_pct": "L4 crashed (%)", "l3_shot_pct": "L3 shot down (%)",
          "l3_crash_pct": "L3 crashed (%)", "mean_len_steps": "mean duel length (low-level steps of 0.1 s)"}, group="reproduction")


# =========================================================================== 12. fine-tuning runs, D1b decomposition
def finetune():
    order = [("A", "HH", ["maspo"]), ("C0", "C0", None), ("C1", "C1", None), ("C2", "C2", None), ("X", "X", None), ("V1", "V1", None),
             ("D1a", "D1a", None), ("D1b-FT", "D1bFT", None), ("D1b", "D1b", None), ("D1b+MARS", "D1bMARS", None),
             ("D1b+PPO", "D1bPPO", None), ("X+MARS", "XMARS", None)]
    rows = []
    for code, fam, tags in order:
        tags = tags or FAM[fam]["tags"]
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                d = T1[(T1.tag.isin(tags)) & (T1.sim == sim) & (T1["size"] == n)]
                if d.empty:
                    continue
                rows.append({"run": code, "family": fam, "description": FAM_INFO[fam][3] if code != "A" else "A: paper-protocol commander, seed 1 (base of C0-V1, D1a, D1b-FT)",
                             "training": FAM_INFO[fam][2] if code != "A" else "scratch 30M", "sim": sim, "size": n,
                             "n_seeds": len(d), "win_mean": rnd(d.win_pct.mean(), 2), "draw_mean": rnd(d.draw_pct.mean(), 2),
                             "loss_mean": rnd(d.loss_pct.mean(), 2), "win_min": d.win_pct.min(), "win_max": d.win_pct.max()})
    emit("ft_runs.csv", pd.DataFrame(rows),
         "Controlled fine-tuning and opponent-randomization runs (Oct.): seed-mean Table I per simulator. C0-V1, D1a, D1b-FT fine-tune "
         "ONE 30M base (seed 1, 'maspo'), so their 3 seeds are not independent (N5); D1b, D1b+PPO are from scratch.",
         "t1_runs.csv (" + L06 + "/final.json:fam.C0..XMARS)", {"run": "run code (as TMLR tab:fair / fig. fair)", "description": "what changed",
                                                                "training": "recipe", "n_seeds": "commanders", "win_mean": "mean win (%)",
                                                                "draw_mean": "mean draw (%)", "loss_mean": "mean loss (%)",
                                                                "win_min": "lowest seed (%)", "win_max": "highest seed (%)"}, group="gaming")
    rows = []
    for lab, key in (("paper-protocol MA-SPO seed 1", "cpu300_A_mean_3v3"), ("D1b seed 1", "cpu300_D1b_s1_mean_3v3"),
                     ("always-attack rule", "cpu300_attack_mean_3v3")):
        v = F["crash"][key]
        rows.append({"commander": lab, "condition": "10 bursts (Table I rule)", "size": 3, "win_pct": v["wdl"][0], "draw_pct": v["wdl"][1],
                     "loss_pct": v["wdl"][2], "kills_per_battle": v["kills"], "opp_shot_by_us_per_battle": rnd(v["kills"] - v["opp_crash"], 2),
                     "opp_self_crash_per_battle": v["opp_crash"], "opp_self_crash_share_of_kills_pct": rnd(100 * v["opp_crash"] / v["kills"], 1),
                     "own_self_crash_per_battle": v["own_crash"], "own_shot_down_per_battle": v["own_shot"],
                     "mean_len_cmd_steps": v["len"], "source": f"final.json:crash.{key} (300 battles, JAX on CPU)"})
    for c, lab in (("A", "paper-protocol MA-SPO seed 1"), ("D1b_s1", "D1b seed 1")):
        for cond, cl in (("base", "10 bursts (Table I rule)"), ("ammo1000", "unlimited ammunition")):
            v = F["measure"][f"{c}|{cond}|3"]
            rows.append({"commander": lab, "condition": cl + " [measure run]", "size": 3, "win_pct": v["wdl"][0], "draw_pct": v["wdl"][1],
                         "loss_pct": v["wdl"][2], "kills_per_battle": v["kills"],
                         "opp_shot_by_us_per_battle": rnd(v["kills"] - v["opp_crash"], 2), "opp_self_crash_per_battle": v["opp_crash"],
                         "opp_self_crash_share_of_kills_pct": rnd(100 * v["opp_crash"] / v["kills"], 1),
                         "own_self_crash_per_battle": v["own_crash"], "own_shot_down_per_battle": v["own_shot"],
                         "mean_len_cmd_steps": v["len"], "source": f"final.json:measure.{c}|{cond}|3"})
    emit("d1b_decomposition.csv", pd.DataFrame(rows),
         "How D1b wins (specification gaming): kills split into opponents shot down by us vs opponent self-crashes, own crashes, "
         "battle length; with the 10-burst rule and with unlimited ammunition (3v3).",
         L06 + "/final.json:crash.cpu300_*_mean_3v3, measure.*", {"condition": "evaluation rule",
                                                                 "opp_self_crash_share_of_kills_pct": "share of eliminated opponents that crashed by themselves (%)"},
         group="gaming")
    v = nv("H.d1b.win")
    rows = [{"size": int(k.split("v")[0]), "win_10bursts_pct": a, "win_unlimited_pct": b, "source": "numbers.json:H.d1b.win"}
            for k, (a, b) in v.items()]
    emit("d1b_ammo.csv", pd.DataFrame(rows), "D1b (3 seeds, JAX): win rate with 10 bursts vs unlimited ammunition.",
         "numbers.json:H.d1b.win", {"win_10bursts_pct": "win with 10 bursts (%)", "win_unlimited_pct": "win with unlimited ammunition (%)"},
         group="gaming")
    check(near(nv("H.d1b.opp_self_crash_share_of_kills"), 100 * F["crash"]["cpu300_D1b_s1_mean_3v3"]["opp_crash"] /
               F["crash"]["cpu300_D1b_s1_mean_3v3"]["kills"], 0.2), "D1b 82% opp self-crash share",
          f"numbers.json {nv('H.d1b.opp_self_crash_share_of_kills')} vs 2.35/2.86 = "
          f"{100 * F['crash']['cpu300_D1b_s1_mean_3v3']['opp_crash'] / F['crash']['cpu300_D1b_s1_mean_3v3']['kills']:.1f}")


# =========================================================================== 13. cross-play league
def crossplay():
    pairs, names, config = {}, None, None
    for f in sorted(glob.glob(f"{RES}/crossplay/xp_3v3_*of4.json")):
        d = jload(f)
        names = names or list(d["config"]["participants"])
        config = config or d["config"]
        pairs.update(d["pairs"])
    rows = []
    for k, v in pairs.items():
        a, b = k.split("|")
        rows.append({"blue": a, "red": b, "win": rnd(v["win"], 4), "draw": rnd(v["draw"], 4), "loss": rnd(v["loss"], 4),
                     "mutual": rnd(v.get("mutual_destruction"), 4), "blue_dead_per_battle": v.get("blue_dead_per_ep"),
                     "red_dead_per_battle": v.get("red_dead_per_ep"), "blue_shot_per_battle": v.get("blue_shot_per_ep"),
                     "red_shot_per_battle": v.get("red_shot_per_ep"), "blue_crash_per_battle": v.get("blue_crash_per_ep"),
                     "red_crash_per_battle": v.get("red_crash_per_ep"), "mean_len_cmd_steps": v.get("mean_len"),
                     "blue_attack_share": (v.get("blue_option_freq") or {}).get("attack"),
                     "red_attack_share": (v.get("red_option_freq") or {}).get("attack")})
    emit("xp_pairs.csv", pd.DataFrame(rows),
         "Cross-play league (Oct.): 20 participants, 400 ordered pairs x 500 battles (3v3, JAX, Table I rules), outcome for the blue (first) commander.",
         LRES + "/crossplay/xp_3v3_{0..3}of4.json:pairs", {"blue": "first-named commander (blue side)", "red": "second-named (red side)",
                                                         "win": "blue win fraction", "draw": "draw fraction", "loss": "blue loss fraction",
                                                         "mutual": "mutual destruction fraction", "blue_dead_per_battle": "blue aircraft lost per battle",
                                                         "blue_shot_per_battle": "blue aircraft shot down per battle",
                                                         "blue_crash_per_battle": "blue self-crashes per battle"}, group="crossplay")
    elo = XP["bt_elo"]
    order = sorted(names, key=lambda a: -elo[a])
    pts = lambda r: r["win"] + 0.5 * r["draw"]
    rows, bad = [], 0
    for a in order:
        for b in order:
            if a == b:
                continue
            s = 100 * 0.5 * (pts(pairs[f"{a}|{b}"]) + 1 - pts(pairs[f"{b}|{a}"]))
            ref = XP["score"][a][b]
            if not near(s, 100 * ref, 0.06):
                bad += 1
            rows.append({"row": a, "col": b, "score_pct": round(s, 2), "row_rank": order.index(a) + 1, "col_rank": order.index(b) + 1})
    check(bad == 0, "cross-play both-sides score recomputed from shards vs crossplay.json:score", f"{bad} of 380 differ")
    emit("xp_matrix.csv", pd.DataFrame(rows),
         "Cross-play score matrix: score of the row commander vs the column commander = wins + draws/2, averaged over both side assignments (%); "
         "ordered by Bradley-Terry Elo.", "derived from xp_pairs.csv (= " + L06 + "/crossplay.json:score x 100)",
         {"row": "row commander", "col": "column commander (opponent)", "score_pct": "row's score (%)", "row_rank": "Elo rank of row", "col_rank": "Elo rank of col"},
         group="crossplay")
    parts = config["participants"]
    fam = {a: f for f, ms in XP["families"].items() for a in ms}
    rows = []
    for a in names:
        tag = parts[a].rstrip("/").split("/")[-1]
        t = T1[(T1.tag.isin([tag, tag + "_30M"])) & (T1.sim == "jax") & (T1["size"] == 3)]
        rows.append({"name": a, "family": fam.get(a, ""), "participant": parts[a], "elo": elo[a], "elo_rank": order.index(a) + 1,
                     "avg_score": XP["avg_score"][a], "side_bias_selfplay": XP["side_bias_selfplay"][a],
                     "table1_3v3_jax_win_pct": t.win_pct.iloc[0] if not t.empty else None})
    rdf = pd.DataFrame(rows)
    emit("xp_ratings.csv", rdf,
         "Cross-play participants: Bradley-Terry Elo, average score, self-play side bias, and their Table I 3v3 win rate (JAX) for the correlation figure.",
         L06 + "/crossplay.json (bt_elo, avg_score, side_bias_selfplay, families, config.participants); Table I from t1_runs.csv",
         {"name": "league code", "participant": "run path or rule", "elo": "Bradley-Terry strength on the Elo scale",
          "elo_rank": "rank (1 = strongest)", "avg_score": "mean score over all opponents (fraction)",
          "side_bias_selfplay": "blue-minus-red score in self-play", "table1_3v3_jax_win_pct": "Table I 3v3 win rate of that run (%), JAX"},
         group="crossplay")
    x = rdf.dropna(subset=["table1_3v3_jax_win_pct"])
    rk = lambda v: np.argsort(np.argsort(v))
    sp = float(np.corrcoef(rk(x.table1_3v3_jax_win_pct.values), rk(x.elo.values))[0, 1])
    pe = float(np.corrcoef(x.table1_3v3_jax_win_pct, x.elo)[0, 1])
    check(near(sp, XP.get("spearman", TD["crossplay"]["spearman"]), 0.002) and near(pe, TD["crossplay"]["pearson"], 0.002),
          "cross-play Spearman/Pearson recomputed vs thesis_data.json:crossplay", f"rho {sp:.4f} vs {TD['crossplay']['spearman']}, r {pe:.4f} vs {TD['crossplay']['pearson']} (n={len(x)})")
    rows = []
    for a, v in XP["family_scores"].items():
        for b, s in v.items():
            rows.append({"row_family": a, "col_family": b, "score": s})
    emit("xp_family_scores.csv", pd.DataFrame(rows), "Cross-play family-vs-family mean scores (fraction; diagonal 0.5, single-member self cells empty).",
         L06 + "/crossplay.json:family_scores", {"row_family": "row family", "col_family": "column family", "score": "mean score of the row family"},
         group="crossplay")
    emit_json("xp_summary.json", {"participants": len(names), "ordered_pairs": len(pairs), "battles_per_ordered_pair": XP["episodes_per_ordered_pair"],
                                  "battles": len(pairs) * XP["episodes_per_ordered_pair"], "config": XP["config"],
                                  "spearman_table1_vs_elo": round(sp, 4), "pearson_table1_vs_elo": round(pe, 4), "n_corr": int(len(x)),
                                  "family_tests_elo_gap_p": XP["family_tests_elo_gap_p"], "intransitive_triples": len(XP["intransitive_triples"]),
                                  "side_bias_selfplay_mean": round(float(np.mean(list(XP["side_bias_selfplay"].values()))), 4)},
              "Cross-play league summary: size, Table I-vs-Elo rank correlation, family Elo-gap tests [gap, p], intransitive triples, side bias.",
              L06 + "/crossplay.json; correlations recomputed",
              {"family_tests_elo_gap_p": "{test: [Elo gap, permutation p]}", "intransitive_triples": "cycles with margins > 5 pp"}, group="crossplay")


# =========================================================================== 14. fresh / held-out conditions
def fresh():
    fams = fam_tags()
    fam8 = {"RL": [f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)],
            "PPO_RL": [t for t in fams["PPO_RL"] if seed_of(t) <= 8]}
    lab = {"aggr_4v4": "4v4 (Table I opponents)", "aggr_7v7": "7v7", "attack90_3v3": "90% attack opponents, 3v3",
           "attack90_5v5": "90% attack opponents, 5v5", "engage_3v3": "engage-heavy opponents, 3v3", "engage_5v5": "engage-heavy, 5v5",
           "aggr_3v3_h2000": "3v3 with 2x horizon (2000 steps)"}
    rows = []
    for k, conds in F["fresh"].items():
        tags = fam8.get(k, FAM[k]["tags"])
        for c, vals in conds.items():
            for t, v in zip(tags, vals):
                if v:
                    rows.append({"family": k, "tag": t, "seed": seed_of(t), "condition": c, "condition_label": lab[c],
                                 "win_pct": v[0], "draw_pct": v[1], "loss_pct": v[2],
                                 "source": f"final.json:fresh.{k}.{c} ({LRES}/fresh_jax_<tag>_{c}.json)"})
    emit("fresh_conditions.csv", pd.DataFrame(rows),
         "Generalization to 7 evaluation conditions never used during development (JAX, 1000 battles; October: RLlib-style seeds 1-8 only).",
         L06 + "/final.json:fresh", {"condition": "condition code", "condition_label": "description"}, group="generalization")
    rows = []
    for k, conds in F["held"].items():
        tags = fam8.get(k, FAM[k]["tags"])
        for c, vals in conds.items():
            for t, v in zip(tags, vals):
                if v:
                    strat, n = c.rsplit("_", 1)
                    rows.append({"family": k, "tag": t, "seed": seed_of(t), "opponent": strat, "size": int(n), "win_pct": v[0],
                                 "draw_pct": v[1], "loss_pct": v[2], "source": f"final.json:held.{k}.{c}"})
    emit("fresh_heldout_opponents.csv", pd.DataFrame(rows),
         "Held-out scripted opponent mixes (uniform, defensive, 'mixed' = opponent mix drawn per battle) at several sizes (JAX).",
         L06 + "/final.json:held (" + LRES + "/table1heldout_jax_*, table1mixed_jax_*)",
         {"opponent": "uniform | defensive | mixed"}, group="generalization")


# =========================================================================== 15. safer skills
def safe_skills():
    rows = []
    for f in sorted(glob.glob(f"{RES}/lf/*.json")) + sorted(glob.glob(f"{RES}/lf2/*.json")):
        s = summ(f)
        name = os.path.basename(f)[:-5]
        task, lvl, m, var, h = name.split("_")
        rows.append({"skill": {"cannon": "attack", "track": "engage", "escape": "defend"}[task], "airframe": "F-16" if m == "f16" else "A-4",
                     "variant": var, "variant_label": {"orig": "original L4 skill", "lf": "+30M on 300 s episodes (no altitude term)",
                                                       "lf2": "lf2: 300 s fine-tune, entropy restart, no altitude term",
                                                       "lf2alt": "lf2alt: 300 s fine-tune with potential-based altitude term"}.get(var, var),
                     "crash_pct": pct(s["agent_crashed"], 1), "kill_pct": pct(s["opp_killed"], 1), "killed_pct": pct(s["agent_killed"], 1),
                     "episodes": s.get("episodes"), "horizon": h, "source": rel(f)})
    emit("safe_skill_1v1.csv", pd.DataFrame(rows),
         "Safer skills: 300 s one-on-one evaluations of the L4 skills against the L4 league (JAX): crash / kill / killed rates, "
         "original vs fine-tuned variants (lf, lf2, lf2alt with the altitude potential).",
         LRES + "/lf/*.json, lf2/*.json (summary.agent_crashed, opp_killed, agent_killed)",
         {"skill": "attack | engage | defend", "variant": "orig | lf | lf2 | lf2alt", "crash_pct": "episodes ending in an own crash (%)",
          "kill_pct": "episodes in which the opponent is shot down (%)", "killed_pct": "episodes in which our skill is shot down (%)",
          "horizon": "h3000 = 300 s"}, group="testtime")
    rows = []
    for fam in ("SAFE",):
        for tag in fams_safe():
            ref = {"safe_maspo_s1_30M": "maspo", "safe_maspo_s2_30M": "base_maspo_s2_30M", "safe_maspo_s3_30M": "base_maspo_s3_30M"}[tag]
            for n in SIZES:
                a = T1[(T1.tag == tag) & (T1.sim == "jax") & (T1["size"] == n)]
                b = T1[(T1.tag == ref) & (T1.sim == "jax") & (T1["size"] == n)]
                rows.append({"tag": tag, "seed": seed_of(tag), "size": n, "win_pct": a.win_pct.iloc[0], "draw_pct": a.draw_pct.iloc[0],
                             "loss_pct": a.loss_pct.iloc[0], "ref_tag": ref, "ref_win_pct": b.win_pct.iloc[0], "ref_draw_pct": b.draw_pct.iloc[0],
                             "ref_loss_pct": b.loss_pct.iloc[0]})
    emit("safe_commanders.csv", pd.DataFrame(rows),
         "Commanders retrained from scratch on the safer attack skills (3 seeds) vs the original-skill commanders of the same seed numbers (JAX Table I).",
         "t1_runs.csv (" + LRES + "/table1_jax_x_safe_maspo_s*_30M_*.json)",
         {"ref_tag": "original-skill commander of the same seed", "ref_win_pct": "its win rate (%)"}, group="testtime")


def fams_safe():
    return EXTRA_FAM["SAFE"]


# =========================================================================== 16. test-time devices, ensemble
COND_LABEL = {"none": "no device", "shield_own": "shield", "safe_own": "safe attack skill", "safe_shield": "safe attack skill + shield",
              "hybrid": "hybrid commander (rule overrides)", "hybrid_shield": "hybrid + shield",
              "condopp": "rule-based opponent (robustness test, not a device)", "shield_fence": "shield + geofence rule (34 km)",
              "safe_shield_fence": "safe skill + shield + geofence rule", "condopp_shield": "rule-based opponent + shield",
              "shield_geo": "shield + flight-phase geofence", "safe_shield_geo": "all three devices (safe skill + shield + geofence)"}
COND_KO = {"none": "장치 없음", "shield_own": "방패", "safe_own": "안전 공격 스킬", "safe_shield": "안전 공격 스킬 + 방패",
           "hybrid": "혼합 지휘관", "hybrid_shield": "혼합 지휘관 + 방패", "condopp": "조건부 공격 상대 (강건성 시험)",
           "shield_fence": "방패 + 경계 규칙 (34 km)", "safe_shield_fence": "안전 스킬 + 방패 + 경계 규칙",
           "condopp_shield": "조건부 공격 상대 + 방패", "shield_geo": "방패 + 경계 장치", "safe_shield_geo": "세 장치 모두"}


def cmd_name(tag):
    if tag == "maspo":
        return "public s1"
    m = re.match(r"base_maspo_(rllib_)?s(\d+)_30M", tag)
    if m:
        return ("RLlib s" if m.group(1) else "public s") + m.group(2)
    return tag


def devices():
    rows = []
    for tag, conds in IM["commanders"].items():
        for c, v in conds.items():
            rows.append({"tag": tag, "commander": cmd_name(tag), "update": "rllib" if "rllib" in tag else "public",
                         "condition": c, "condition_label": COND_LABEL.get(c, c), "condition_label_ko": COND_KO.get(c, c),
                         "win_pct": v["win"], "draw_pct": v["draw"], "loss_pct": v["loss"], "own_self_crash_per_battle": v["own_crash"],
                         "opp_self_crash_per_battle": v["opp_crash"], "attack_share_pct": v["attack"], "battles": v["episodes"],
                         "source": f"improve_summary.json:commanders.{tag}.{c}"})
    emit("dev_per_commander_jax.csv", pd.DataFrame(rows),
         "Test-time devices (beyond reproduction, no retraining): each of the 16 October commanders (+3 commanders trained with the shield, "
         "'shield_rllib_s*') on the same 500 Table I 3v3 battles in JAX with each device/condition.",
         L06 + "/improve_summary.json:commanders", {"commander": "public sK / RLlib sK", "condition": "device code",
                                                    "condition_label": "English label", "condition_label_ko": "Korean label",
                                                    "attack_share_pct": "attack option share (%)"}, group="testtime")
    rows = []
    for key, v in IM["jsbsim_cond"].items():
        g, c = key.split("|")
        if g == "ALL":
            continue
        for tag, x in v["per"].items():
            rows.append({"tag": tag, "commander": cmd_name(tag), "update": "rllib" if "rllib" in tag else "public", "condition": c,
                         "win_none_pct": x["none"], "win_device_pct": x["shield"], "own_crash_none": x["crash_none"],
                         "own_crash_device": x["crash_shield"], "battles": 300, "source": f"improve_summary.json:jsbsim_cond.{key}.per.{tag}"})
    emit("dev_per_commander_jsbsim.csv", pd.DataFrame(rows),
         "Test-time devices in JSBSim: the same 16 commanders on the 300 stored Table I 3v3 battles, without and with each device "
         "('shield' = shield, 'safe' = safe attack skill, 'safe_shield', 'shield_geo', 'safe_shield_geo', 'hybrid_shield').",
         L06 + "/improve_summary.json:jsbsim_cond.<HH|RL>|<cond>.per", {"condition": "device code (JSBSim naming)",
                                                                       "win_none_pct": "win without device (%)", "win_device_pct": "win with the device (%)",
                                                                       "own_crash_none": "own self-crashes per battle without", "own_crash_device": "with"},
         group="testtime")
    # per-battle aircraft accounting with the devices (raw improve files: kills, opponent and own crashes, losses)
    rows = []
    for tag in list(IM["commanders"])[:16]:
        for c in IM["commanders"][tag]:
            p = f"{RES}/improve/{c}_{tag}_3v3.json"
            sm = summ(p)
            if not sm:
                continue
            rows.append({"tag": tag, "commander": cmd_name(tag), "condition": c, "win_pct": pct(sm["win"], 2),
                         "kills_per_battle": rnd(sm["kills_per_ep"], 4), "opp_self_crash_per_battle": rnd(sm["opp_crashes_per_ep"], 4),
                         "opp_shot_by_us_per_battle": rnd(sm["kills_per_ep"] - sm["opp_crashes_per_ep"], 4),
                         "own_losses_per_battle": rnd(sm["own_losses_per_ep"], 4), "own_self_crash_per_battle": rnd(sm["own_crashes_per_ep"], 4),
                         "own_shot_down_per_battle": rnd(sm["own_losses_per_ep"] - sm["own_crashes_per_ep"], 4),
                         "battles": sm["episodes"], "source": rel(p)})
    dsh = pd.DataFrame(rows)
    emit("dev_accounting_jax.csv", dsh,
         "Per-battle aircraft accounting of the 16 October commanders with each test-time condition (JAX, same 500 battles): opponents shot "
         "down by us vs opponent self-crashes, own aircraft shot down vs own self-crashes.",
         LRES + "/improve/<condition>_<tag>_3v3.json (summary kills_per_ep, opp_crashes_per_ep, own_losses_per_ep, own_crashes_per_ep)",
         {"opp_shot_by_us_per_battle": "opponents shot down by our team per battle (kills - opponent self-crashes)",
          "kills_per_battle": "opponents destroyed per battle"}, group="testtime")
    for c, ref in (("none", 1.00), ("safe_shield_geo", 0.99)):
        v = dsh[dsh.condition == c].opp_shot_by_us_per_battle.mean()
        check(near(v, ref, 0.006), f"devices: opponents shot down per battle, {c} (TMLR: 1.00 -> 0.99)", f"{v:.3f} (16 commanders)")
    rows = []
    for key, v in IM["family"].items():
        g, c = key.split("|")
        rows.append({"group": g, "condition": c, "condition_label": COND_LABEL.get(c, c), "condition_label_ko": COND_KO.get(c, c),
                     **{k: v.get(k) for k in ("k", "win", "draw", "loss", "own_crash", "opp_crash", "attack", "min_win", "max_win",
                                              "d_win", "d_win_sd", "d_win_min", "d_win_max", "improved", "d_own_crash", "p")},
                     "source": f"improve_summary.json:family.{key}"})
    emit("dev_family_jax.csv", pd.DataFrame(rows),
         "Test-time devices, JAX, per group (HH = public-code s1-8, RL = RLlib-style s1-8, ALL = 16, S2 = 3 commanders trained with the shield): "
         "mean W/D/L, crashes, change vs no device, commanders improved, exact sign-test p.",
         L06 + "/improve_summary.json:family", {"k": "commanders", "win": "mean win (%)", "draw": "mean draw (%)", "loss": "mean loss (%)",
                                                "own_crash": "own self-crashes per battle", "opp_crash": "opponent self-crashes per battle",
                                                "attack": "attack share (%)", "min_win": "weakest commander (%)", "max_win": "strongest (%)",
                                                "d_win": "mean change vs no device (pp)", "d_win_sd": "s.d. of change", "d_win_min": "smallest change",
                                                "d_win_max": "largest change", "improved": "commanders improved", "d_own_crash": "change in own crashes",
                                                "p": "exact two-sided sign-flip p over commanders, rounded to 4 decimals (0.0 = 2/2^16 = 3.05e-5)"}, group="testtime")
    rows = []
    for key, v in IM["jsbsim_cond"].items():
        g, c = key.split("|")
        rows.append({"group": g, "condition": c, **{k: v.get(k) for k in ("k", "none", "shield", "d_win", "d_win_min", "d_win_max",
                                                                          "improved", "p", "own_crash_none", "own_crash_shield")},
                     "source": f"improve_summary.json:jsbsim_cond.{key}"})
    emit("dev_family_jsbsim.csv", pd.DataFrame(rows), "Test-time devices in JSBSim per group: mean win without ('none') and with ('shield' column = the device) and changes.",
         L06 + "/improve_summary.json:jsbsim_cond", {"none": "mean win without device (%)", "shield": "mean win with the device named in 'condition' (%)",
                                                     "own_crash_none": "own crashes/battle without", "own_crash_shield": "with"}, group="testtime")
    rows = [{"key": k, **v} for k, v in IM["geo"].items()]
    emit("dev_geofence.csv", pd.DataFrame(rows), "Gain of the flight-phase geofence on top of the shield (and on top of safe skill + shield), JAX and JSBSim, per group.",
         L06 + "/improve_summary.json:geo", {"key": "sim|group|condition", "ref": "reference condition", "win_ref": "win of the reference (%)",
                                             "win": "win with geofence (%)", "d_win": "change (pp)", "improved": "commanders improved",
                                             "worse": "commanders worse", "p": "sign-test p"}, group="testtime")
    rows = []
    for tag, conds in IM["diag"].items():
        for c, v in conds.items():
            rows.append({"tag": tag, "commander": cmd_name(tag), "condition": c, "win_pct": v["win"], "crashes_per_battle": v["crashes"],
                         **{f"{k}_per_battle": v[k] for k in ("floor", "ceiling", "boundary", "overload", "diverged", "unexplained")},
                         **{f"during_{k}_per_battle": vv for k, vv in v["by_skill"].items()}})
    emit("dev_crash_diag.csv", pd.DataFrame(rows), "Crash causes per battle with and without the shield / geofence for 4 commanders (JAX 3v3).",
         L06 + "/improve_summary.json:diag", {"crashes_per_battle": "own self-crashes per battle"}, group="testtime")
    rows = []
    for k, v in IM["rule"].items():
        a, d_ = (k.split("|") + [None])[:2] if "|" in k else (None, None)
        rows.append({"key": k, "attack_within_km": a, "defend_within_km": d_, **v})
    emit("dev_rule_commander.csv", pd.DataFrame(rows),
         "Rule-based commander for OUR team (attack within A km, defend when threatened within D km), 3v3 sweep, plus shield variants.",
         L06 + "/improve_summary.json:rule (report_v4/improve_summary.py)", {"key": "A|D or condition", "win": "win (%)", "attack": "attack share (%)"},
         group="testtime")
    rows = []
    for tag, v in SH["commanders"].items():
        t, n = tag.split("|")
        for c, x in v.items():
            rows.append({"tag": t, "size": int(n), "condition": c, **x})
    emit("dev_shield_stage1.csv", pd.DataFrame(rows),
         "Stage 1 of the shield study (Nov 1; 4 commanders, 3v3 and 10v10, 500 battles): shield on own team / on both teams, attack gates, rule opponent.",
         L06 + "/shield_summary.json:commanders", {"condition": "condition code", "shield_s_own": "seconds per battle the shield flew our aircraft",
                                                   "attack": "attack share (%)"}, group="testtime")
    rows = []
    for tag, v in IM["stage2"].items():
        for part, vv in v.items():
            for k, x in vv.items():
                rows.append({"tag": tag, "part": part, "key": k, **x})
    emit("dev_shield_trained.csv", pd.DataFrame(rows),
         "Commanders trained with the shield on (RLlib-style, 3 seeds): Table I with shield per 5M stage, without shield, vs rule opponent, hybrid.",
         L06 + "/improve_summary.json:stage2", {"part": "table1_shield | noshield | condopp_shield | hybrid_shield", "key": "stage|size or size"},
         group="testtime")
    # ensemble
    rows = []
    for k, v in PL["ensemble"].items():
        parts = k.split("|")
        rows.append({"key": k, "rule": parts[0], "condition": parts[1], "battle_set": parts[2] if len(parts) > 2 else "777",
                     **v, "source": f"plan_summary.json:ensemble.{k}"})
    emit("ens_ensemble.csv", pd.DataFrame(rows),
         "Commander ensemble of the 16 October commanders (JAX, same 500 battles): probability averaging vs majority vote, without devices, "
         "with all devices, vs the rule opponent; members' mean/max for comparison; one row on a new battle set (778).",
         L06 + "/plan_summary.json:ensemble", {"rule": "prob (average option probabilities) | vote (majority)", "condition": "device / opponent condition",
                                               "battle_set": "777 = standard set, 778 = new battles", "win": "ensemble win (%)",
                                               "members_mean": "mean win of the 16 members (%)", "members_max": "best member (%)",
                                               "members_below": "members below the ensemble", "members": "members"}, group="testtime")


# =========================================================================== 17. planner
def planner():
    rows = []
    jmap = {c["commander"]: c for c in PL["per_commander"]}
    for c in PL["jsbsim"]["per_commander"]:
        nm = c["commander"]
        for sim, src in (("jax", jmap.get(nm)), ("jsbsim", c)):
            if src is None:
                continue
            r = {"commander": nm, "tag": c["tag"], "update": "rllib" if nm.startswith("RLlib") else "public",
                 "seed": int(nm.split("s")[-1]), "sim": sim, "battles": src["off"].get("battles", 100)}
            for mode in ("off", "plan"):
                for k in ("win", "draw", "loss", "kills", "shot", "own_crash", "own_shot", "opp_crash", "len", "changed", "wall_h"):
                    r[f"{mode}_{k}"] = src[mode].get(k)
            if sim == "jsbsim":
                for k in ("wins_gained", "wins_lost", "mcnemar_p", "fisher_p"):
                    r[k] = c.get(k)
                r["outcomes_json"] = json.dumps(c.get("outcomes", {}))
                r["identical_to_stored"] = c.get("stored", {}).get("identical")
            r["source"] = f"plan_summary.json:{'jsbsim.' if sim == 'jsbsim' else ''}per_commander[{nm}]"
            rows.append(r)
    emit("plan_per_commander.csv", pd.DataFrame(rows),
         "Model-based test-time rollout planner (H=10 commander steps = 15 s, K=8 rollouts per option, z=1; full state + JAX simulator as model) "
         "per October commander: same battles without ('off') and with ('plan') planning. JAX: 100 battles (set 777); JSBSim: the first 100 "
         "stored Table I battles (seeds 100000-100099).",
         L06 + "/plan_summary.json:per_commander, jsbsim.per_commander",
         {"off_win": "win without planning (%)", "plan_win": "win with planning (%)", "off_kills": "opponents destroyed per battle",
          "off_shot": "opponents shot down by us per battle (JSBSim)", "off_own_crash": "own self-crashes per battle",
          "off_own_shot": "own aircraft shot down per battle", "off_opp_crash": "opponent self-crashes per battle",
          "off_len": "battle length (commander steps)", "plan_changed": "decisions changed by the planner (%)",
          "off_wall_h": "wall time (h)", "wins_gained": "battles won only with planning", "wins_lost": "battles won only without",
          "mcnemar_p": "exact McNemar p (paired battles)", "fisher_p": "Fisher exact p (battles read as independent)",
          "outcomes_json": "transition counts off->plan", "identical_to_stored": "off battles identical to the stored JSBSim Table I battles"},
         group="testtime")
    shutil.copy2(S06 + "/planner_pairs.csv", os.path.join(OUT, "plan_pairs.csv"))
    pp = pd.read_csv(S06 + "/planner_pairs.csv")
    MANIFEST["plan_pairs.csv"] = {"desc": "Planner per commander and simulator (verbatim copy of the 06 summary table).",
                                  "source": L06 + "/planner_pairs.csv", "rows": int(len(pp)), "group": "testtime", "format": "csv",
                                  "columns": {c: "" for c in pp.columns}}
    # per-battle accounting (JSBSim raw)
    rows, bad = [], []
    for f in sorted(glob.glob(f"{RES}/plan_jsbsim/*_100_3v3.json")):
        name = os.path.basename(f)
        mode = "plan" if "_h10k8z1_" in name else "off"
        tag = name.split("_h10k8z1_")[0] if mode == "plan" else name.split("_off_")[0]
        d = jload(f)
        cnt = {"win": 0, "draw": 0, "loss": 0}
        for e in d["episodes"]:
            no, nn = e["n_opp"], e["n_own"]
            if e["opp_dead"] >= no and e["own_dead"] < nn:
                res = "win"
            elif e["own_dead"] >= nn and e["opp_dead"] < no:
                res = "loss"
            elif e["own_dead"] >= nn and e["opp_dead"] >= no:
                res = "mutual"
            else:
                res = "draw"
            cnt[res if res != "mutual" else "draw"] += 1
            rows.append({"tag": tag, "commander": cmd_name(tag), "mode": mode, "battle_seed": e["seed"], "steps": e["steps"],
                         "result": res, "opp_shot_by_us": e["opp_shot"], "opp_self_crash": e["opp_dead"] - e["opp_shot"],
                         "own_shot_down": e["own_shot"], "own_self_crash": e["own_dead"] - e["own_shot"],
                         "decisions_changed": e.get("changed"), "decisions": e.get("decided")})
        s = d["summary"]
        if not (near(100 * cnt["win"] / len(d["episodes"]), 100 * s["win"], 0.01)):
            bad.append(f"{name}: derived win {cnt['win']} vs summary {s['win']}")
    df = pd.DataFrame(rows)
    check(not bad and len(df) == 3200, "planner per-battle outcomes (derived from opp_dead/own_dead) vs file summaries",
          "; ".join(bad) or f"{len(df)} battles, all 32 win rates equal")
    emit("plan_battles_jsbsim.csv", df,
         "Per-battle aircraft accounting of the planner in JSBSim: 16 commanders x the same 100 battles, without and with planning "
         "(3,200 battles): opponents shot down vs self-crashed, own aircraft shot down vs self-crashed, decisions changed.",
         LRES + "/plan_jsbsim/<tag>_{off,h10k8z1}_100_3v3.json:episodes; result derived (win = all opponents dead and >= 1 own alive; "
         "mutual counted as draw in the totals, as the summaries do)",
         {"mode": "off | plan", "battle_seed": "HHMARL battle seed (same seed = same initial conditions)", "steps": "battle length (commander steps)",
          "result": "win | draw | loss | mutual", "opp_shot_by_us": "opponents shot down by us", "opp_self_crash": "opponents that crashed",
          "own_shot_down": "own aircraft shot down", "own_self_crash": "own aircraft that crashed",
          "decisions_changed": "commander decisions replaced by the planner", "decisions": "commander decisions taken"}, group="testtime")
    rows = []
    for c in PL["checks"]:
        rows.append({"check": c["check"], "commander": c["what"], "off_win": c["off"]["win"], "plan_win": c["plan"]["win"],
                     "off_own_crash": c["off"].get("own_crash"), "plan_own_crash": c["plan"].get("own_crash"),
                     "plan_changed": c["plan"].get("changed"), "battles": 100, "source": "plan_summary.json:checks"})
    for lab, a, b, ch in (("look-ahead 1.5 s ending in the commander's critic", 69.5, 66.5, "45-66"),
                          ("look-ahead 6 s ending in the commander's critic", 79.0, 54.0, "45-66")):
        rows.append({"check": lab, "commander": "", "off_win": a, "plan_win": b, "off_own_crash": None, "plan_own_crash": None,
                     "plan_changed": ch, "battles": None,
                     "source": "ORIG/03_보고서와_검증자료/검증보고서/승률향상_방법_검증_20261120.md:77 (text only)"})
    emit("plan_checks.csv", pd.DataFrame(rows),
         "Planner robustness and validity checks (JAX): unseen rule-based opponent, a new battle set, wrong model (hit probability, opponent skills), "
         "unlimited ammunition, with devices, an MA-PPO commander; failed critic-based short look-aheads.",
         L06 + "/plan_summary.json:checks; critic rows from the Nov 20 verification report", {"check": "what was changed",
                                                                                            "off_win": "win without planning (%)",
                                                                                            "plan_win": "win with planning (%)",
                                                                                            "plan_changed": "decisions changed (%)"}, group="testtime")
    emit_json("plan_summary.json", {"config": PL["config"], "settings": nv("F.settings"), "jax_main": PL["main"],
                                    "jsbsim_main": PL["jsbsim"]["main"], "jsbsim_validation": PL["jsbsim"]["validation"],
                                    "rule_opponent": PL["rule_opponent"], "jsbsim_battles": PL["jsbsim"]["battles"],
                                    "mcnemar_p_le_0_0042": int(sum(1 for c in PL["jsbsim"]["per_commander"] if c["mcnemar_p"] <= 0.0042)),
                                    "fisher_p_le_0_0052": int(sum(1 for c in PL["jsbsim"]["per_commander"] if c["fisher_p"] <= 0.0052))},
              "Planner summary: settings, JAX and JSBSim means (win, kills, crashes, length, changed %, wall time), sign test, wins gained/lost, "
              "validation of the JSBSim coupling, rule-opponent check; count of commanders with McNemar p <= 0.0042 and Fisher p <= 0.0052.",
              L06 + "/plan_summary.json; numbers.json:F.settings", {"jsbsim_main": "see plan_summary.json:jsbsim.main keys",
                                                                    "jsbsim_validation": "observation and decision agreement of the JSBSim-JAX coupling"},
              group="testtime")


# =========================================================================== 18. training changes
ARM_LABEL = {"base": "RLlib-style baseline (30M, 8 seeds)", "ftpool": "B1 opponent pool, +10M (150 s battles)",
             "ftctrl": "paired control: paper opponents, +10M (150 s)", "ftpoolh": "B1 pool + evaluation-length battles, +10M",
             "ftctrlh": "evaluation-length battles (1000 steps, win reward, random ammo), +10M", "obs": "B2 extra commander observations (scratch 30M)",
             "tgt": "B4 target selection (scratch 30M)"}


def training_changes():
    rows = []
    for arm, conds in EX["arms"].items():
        for c, v in conds.items():
            rows.append({"arm": arm, "arm_label": ARM_LABEL[arm], "condition": c, **v})
    emit("train_arms.csv", pd.DataFrame(rows),
         "Training changes (beyond reproduction): mean results per arm and evaluation condition (T1_n = JAX Table I, JSB_n = JSBSim Table I, "
         "AMMO_n = unlimited ammunition, MIX_n = mixed opponents, FR_* = fresh conditions, HO_* = held-out mixes, IMP_* = 500-battle device protocol, "
         "XP_* = cross-play vs held-out / league / script, CURVE_M = 3v3 at M steps).",
         L06 + "/ext_summary.json:arms", {"arm": "arm code", "arm_label": "description", "condition": "evaluation condition", "k": "commanders",
                                          "win": "mean win (%) (XP_*: score %)", "sd": "s.d.", "min": "min", "max": "max", "loss": "loss (%)",
                                          "draw": "draw (%)", "own_crash": "own crashes/battle", "shot": "opponents shot down by us/battle",
                                          "opp_crash": "opponent self-crashes/battle", "own_shot": "own aircraft shot down/battle"},
         group="training")
    rows = []
    for arm, tags in EX["per_commander"].items():
        for tag, conds in tags.items():
            for c, v in conds.items():
                rows.append({"arm": arm, "tag": tag, "seed": seed_of(tag), "condition": c,
                             **{k: rnd(vv, 4) for k, vv in v.items()}})
    emit("train_per_commander.csv", pd.DataFrame(rows), "Training changes: every commander x evaluation condition.",
         L06 + "/ext_summary.json:per_commander", {"condition": "evaluation condition", "win": "win (%)", "draw": "draw (%)", "loss": "loss (%)",
                                                   "own_crash": "own crashes/battle", "shot": "opponents shot down by us/battle",
                                                   "opp_crash": "opponent self-crashes/battle", "own_shot": "own shot down/battle"}, group="training")
    rows = []
    for k, v in EX["paired"].items():
        parts = k.split("|")
        rows.append({"arm": parts[0], "reference": {"ftpool": "ftctrl", "ftpoolh": "ftctrlh", "ftctrlh": "ftctrl"}[parts[0]],
                     "condition": parts[1], "metric": parts[2] if len(parts) > 2 else "win", **v})
    emit("train_paired.csv", pd.DataFrame(rows),
         "Paired comparisons (same 30M starting commander, same +10M budget): B1 pool vs control, B1-long vs long, long-battle vs 150 s control; "
         "mean difference, seeds higher, exact sign-flip p.", L06 + "/ext_summary.json:paired",
         {"arm": "tested arm", "reference": "paired control arm", "condition": "evaluation condition", "metric": "win | own_crash | shot | opp_crash | own_shot",
          "k": "seed pairs", "d": "mean difference arm - reference", "min": "smallest difference", "max": "largest", "up": "pairs where the arm is higher",
          "p": "exact two-sided sign-flip p", "mean": "arm mean", "mean_ref": "reference mean"}, group="training")
    rows = []
    for k, v in EX["same_seed"].items():
        arm, c = k.split("|")
        rows.append({"arm": arm, "condition": c, **{kk: (json.dumps(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}})
    emit("train_same_seed.csv", pd.DataFrame(rows),
         "Every training arm vs the baseline commander of the same seed number (for +10M arms: their starting point; for B2/B4: an independent run "
         "with the same seed number, not a paired control).", L06 + "/ext_summary.json:same_seed",
         {"d": "mean difference (pp)", "up": "seeds higher", "down": "seeds lower", "p_sign": "exact sign-test p", "p_sign_min": "smallest possible p",
          "p": "sign-flip p", "mean": "arm mean", "mean_ref": "baseline mean", "seeds": "seed numbers (JSON)", "vals": "arm values (JSON)",
          "ref": "baseline values (JSON)"}, group="training")
    rows = [{"run": k, **v} for k, v in EX["scratch"].items()]
    emit("train_scratch_pool.csv", pd.DataFrame(rows),
         "First form of B1 (opponent pool from scratch, stopped early): Table I 3v3 of its 5M/10M snapshots (they learned to avoid combat).",
         L06 + "/ext_summary.json:scratch", {"run": "run and snapshot", "win": "win (%)", "shot": "opponents shot down/battle"}, group="training")
    lon = TD["ch6"]["long"]
    rows = []
    for sim, v in lon.items():
        for s, a, b, c in zip(v["seeds"], v["start"], v["control"], v["long"]):
            rows.append({"eval": sim, "seed": s, "start_30M_win": a, "control_150s_win": b, "long_battle_win": c})
    emit("train_long_battle_seeds.csv", pd.DataFrame(rows),
         "Evaluation-length battle training per seed: 30M start -> +10M 150 s control vs +10M long battles (T1_3 = JAX 3v3, JSB_3 = JSBSim 3v3).",
         L06 + "/thesis_data.json:ch6.long (= ext_summary same_seed ftctrl/ftctrlh)", {"eval": "T1_3 | JSB_3", "start_30M_win": "win of the 30M start (%)",
                                                                                     "control_150s_win": "win after +10M control (%)",
                                                                                     "long_battle_win": "win after +10M long battles (%)"}, group="training")


# =========================================================================== 19. audit, L2 fixes, scale
def audit():
    rows = [
        ("N1", "skill distance normalization under the commander (50 vs 80 km map)", "지휘관 아래에서 스킬 거리 정규화가 다름 (50 km vs 80 km 맵)",
         "small (0 to -3 pp)", "작음 (0 ~ -3 pp)", "measured", "ammo_measure.csv (A base vs rel50: 3v3 73.1 -> 69.8, 10v10 91.8 -> 91.5)"),
        ("N2", "ten cannon bursts per aircraft (not in the paper)", "기체당 기관포 연사 10회 (논문에 없음)", "large", "큼", "measured",
         "ammo_per_commander.csv, numbers.json:H.ammo.*"),
        ("N3", "both commanders share one minibatch", "두 지휘관이 미니배치 하나를 공유", "not significant", "유의하지 않음", "measured",
         "t1_update_ablation.csv, t1_update_style.csv"),
        ("N4", "one critic shared by both commanders", "critic 하나를 두 지휘관이 공유", "not significant", "유의하지 않음", "measured",
         "t1_update_ablation.csv, t1_update_style.csv"),
        ("N5", "fine-tuning seeds share one base", "미세조정 시드가 같은 기준선을 공유", "resolved by independent seeds", "독립 시드로 해결", "structural",
         "ft_runs.csv (D1b from scratch, 3 seeds)"),
        ("N6", "fixed team composition (F16/A4/F16)", "팀 편성 고정 (F16/A4/F16 순환)", "recorded", "기록만", "not varied", ""),
        ("N7", "throttle capped at 0.9 in HHMARL", "HHMARL에서 스로틀 0.9로 제한", "part of the equivalence test", "동등성 시험에 포함", "not varied", ""),
        ("N8", "10 km ceiling and 9 g crash rules (not in the paper)", "천장 10 km·9 g 추락 규칙 (논문에 없음)", "main crash causes", "주요 추락 원인",
         "measured", "crash_diagnosis.csv"),
        ("N9", "cannon cone around the velocity vector, not the nose", "기관포 원뿔 축이 기수가 아니라 속도 벡터", "recorded", "기록만", "not varied", ""),
        ("N10", "opponents in skill training and duels are exempt from crash rules", "스킬 학습·결투에서 상대기는 추락 규칙 면제", "small in duels",
         "결투에서 작음", "measured", "duel_variants.csv (sym variants)"),
        ("N11", "adaptive KL penalty effectively off; value clipping on 6-9% of samples", "적응형 KL 페널티 사실상 꺼짐; 가치 자르기 6~9 %", "recorded",
         "기록만", "not varied", ""),
        ("N12", "option shares (ours attack 47-64%, paper 72-77%)", "옵션 비율 (우리 공격 47~64 %, 논문 72~77 %)", "not reproduced", "재현 안 됨",
         "measured", "option_by_size.csv"),
        ("N13", "duel counts mutual kills as wins; AA/ATA labels in the paper", "결투에서 동시 격추를 승으로 셈; 논문 AA/ATA 표기", "recorded", "기록만",
         "measured", "duel_variants.csv (mutual_pct)"),
    ]
    df = pd.DataFrame(rows, columns=["id", "difference_en", "difference_ko", "effect_en", "effect_ko", "status", "data"])
    df["source"] = "TMLR main.tex tab:audit; ORIG/03_보고서와_검증자료/검증보고서/AUDIT_paper_v4_20261022_ko.md:92-109"
    emit("audit_n1_n13.csv", df,
         "Line-by-line audit of paper, public code and configuration: the 13 undocumented differences N1-N13 and their measured effect.",
         "TMLR main.tex tab:audit; AUDIT_paper_v4_20261022_ko.md", {"id": "N1-N13", "difference_en": "difference (EN)", "difference_ko": "difference (KO)",
                                                                   "effect_en": "measured effect (EN)", "effect_ko": "measured effect (KO)",
                                                                   "status": "measured | structural | not varied", "data": "R/data files with the measurement"},
         group="audit")


def l2fix():
    variants = [("runs_v4_collapsed", "no bounds, schedules restart per level"), ("runs_v4_tc_L2_collapsed", "fix 1: tanh-bounded mean, log std <= 0"),
                ("runs_v4_cont_L2L4", "fix 1+2: lr and entropy schedules continue"), ("runs_v4", "fix 1+2+3: lr continues, entropy restarts (final)")]
    rows = []
    for d_, lab in variants:
        for task in ("cannon_L2_f16", "escape_L2_f16", "track_L2_f16", "cannon_L2_A4"):
            lg = read_log(f"{JX}/{d_}/{task}")
            if not lg:
                continue
            ys = {k: [x.get(k) for x in lg] for k in ("agent_crashed", "opp_killed", "agent_killed", "mean_ep_reward")}
            sm = {}
            for k, v in ys.items():
                v = [np.nan if a is None else a for a in v]
                sm[k] = [float(np.nanmean(v[max(0, i - 3): i + 4])) for i in range(len(v))]
            for i, x in enumerate(lg):
                rows.append({"variant": d_, "variant_label": lab, "task": task, "step_M": round(x["step"] / 1e6, 4),
                             "agent_crashed": rnd(x.get("agent_crashed"), 4), "opp_killed": rnd(x.get("opp_killed"), 4),
                             "agent_killed": rnd(x.get("agent_killed"), 4), "mean_ep_reward": rnd(x.get("mean_ep_reward"), 4),
                             "agent_crashed_smooth7": rnd(sm["agent_crashed"][i], 4), "opp_killed_smooth7": rnd(sm["opp_killed"][i], 4)})
    emit("l2fix_curves.csv", pd.DataFrame(rows),
         "Level-2 collapse of continuous-action skills and the three fixes: per training log record, crash / kill / killed rates per episode "
         "and reward, raw and with a centred 7-record moving mean (as fig. l2fix).",
         LJX + "/{runs_v4_collapsed, runs_v4_tc_L2_collapsed, runs_v4_cont_L2L4, runs_v4}/<task>/train_log.jsonl",
         {"variant": "run folder", "variant_label": "what was fixed", "task": "skill run", "step_M": "training step of the log record (M; as logged)",
          "agent_crashed": "fraction of episodes ending in an own crash", "opp_killed": "fraction with the opponent shot down",
          "agent_killed": "fraction with our skill shot down", "mean_ep_reward": "mean episode reward",
          "agent_crashed_smooth7": "centred 7-record moving mean", "opp_killed_smooth7": "same for opp_killed"}, group="curves")


def scale():
    sc = dict(F["scale"])
    tot = 0.0
    dirs = [d for d in glob.glob(f"{JX}/runs_hier_v4x/*") if os.path.isdir(d) and not re.search(r"_\d+M$", d)]
    dirs += glob.glob(f"{JX}/runs_hier_v4/*")
    dirs += [d for d in glob.glob(f"{JX}/runs_hier_v4cpu/*") if not re.search(r"_\d+M$", d)]
    for d in dirs:
        try:
            s = jload(os.path.join(d, "meta.json"))["step"]
        except (OSError, ValueError, KeyError):
            continue
        b = os.path.basename(d)
        tot += s - (13e6 if "ftPPO13" in b else (30e6 if s > 30.5e6 else 0.0))
    sc["commander_steps_net_1e9"] = round(tot / 1e9, 2)
    sc["commander_steps_net_method"] = ("sum of meta.json 'step' minus the inherited 30M (13M for ftPPO13) of fine-tuned runs, snapshot copies "
                                        "excluded (paper/en_numbers.py _net_cmd_steps); final.json scale.commander_steps_M counts inherited steps")
    sc["cpu_years_equivalent"] = round(tot / 30e6 * 147 / 8766, 1)
    sc["cmd_runs_v4_all"] = nv("B.count.cmd_runs_v4")
    sc["cmd_runs_v4_scratch"] = nv("B.count.cmd_runs_v4_scratch")
    sc["table1_points"] = nv("Z.points")
    emit_json("scale.json", sc,
              "Scale of the study: evaluation files and battles, commander runs and steps (gross and net), JAX skill runs, CPU-years equivalent.",
              L06 + "/final.json:scale; numbers.json:B.count.*, Z.points; net steps recomputed from " + LJX + "/runs_hier_*/*/meta.json",
              {"eval_files": "result files counted", "eval_episodes": "evaluated battles", "commander_runs": "commander training runs (final.json definition)",
               "commander_steps_M": "sum of commander steps incl. inherited steps (M)", "commander_steps_net_1e9": "net commander steps (1e9)",
               "cpu_years_equivalent": "years on 32 CPU cores at 147 h per 30M steps", "jax_skill_runs": "JAX skill runs (final library)"},
              group="scale")
    check(near(sc["commander_steps_net_1e9"], 3.3, 0.05), "net commander steps vs TMLR 'about 3.3e9'", f"{sc['commander_steps_net_1e9']}e9")


def main():
    os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
    numbers_flat()
    paper_reported()
    table1_runs()
    family_summary()
    spo_vs_ppo()
    update_style()
    sim2sim()
    speed()
    stage_curves()
    training_curves()
    ammo()
    crashes()
    teamsize()
    options()
    duel()
    finetune()
    crossplay()
    fresh()
    safe_skills()
    devices()
    planner()
    training_changes()
    audit()
    l2fix()
    scale()
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "src", "_checks_auto.json"), "w", encoding="utf-8") as f:
        json.dump(CHECKS, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(MANIFEST)} entries")
    for c in CHECKS:
        if c[0] != "INFO":
            print(c[0], "|", c[1], "|", str(c[2])[:220])


if __name__ == "__main__":
    main()
