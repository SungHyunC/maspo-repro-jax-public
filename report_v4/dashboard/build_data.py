"""Dashboard data (draft): every commander's Table I results by family and seed, plus cross-play, loss causes, safe
skills, the equivalence test and the batch status, read from the result files.
usage: python3 build_data.py  -> dash_data.json next to this script"""
import glob
import json
import os
import re

BASE = "/home/moiq/sunghyun/GoogleDrive_MASPO_repro"
JX = os.path.join(BASE, "sim2sim_jax")
R = os.path.join(JX, "results_v4")
HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = (3, 5, 10)
ROOT_TAGS = {"maspo", "mamars", "fcspo_v4"}
JSB_ALIAS = {"x6_ftA30_35M": "x6_35M", "x8_ftA30_s2_35M": "x8_35M", "x10_ftA30_s3_35M": "x10_35M",
             "v1_ftA30_mixed_35M": "v1_35M", "v1_ftA30_mixed_s2_35M": "v1_s2_35M", "v1_ftA30_mixed_s3_35M": "v1_s3_35M",
             "x7_ftMARS30_35M": "x7_35M", "x13_ftMARS30_s2_35M": "x13_35M", "x14_ftMARS30_s3_35M": "x14_35M"}


def summ(p):
    try:
        return json.load(open(p))["summary"]
    except (OSError, ValueError, KeyError):
        return None


def wdl(s):
    return None if s is None else [round(100 * s["win"], 1), round(100 * s["draw"], 1), round(100 * s["loss"], 1)]


def jax10(tag, n):
    return f"{R}/table1_jax_{tag}_{n}v{n}.json" if tag in ROOT_TAGS else f"{R}/table1_jax_x_{tag}_{n}v{n}.json"


def jsb10(tag, n):
    return f"{R}/table1_jsbsim_{tag}_{n}v{n}.json" if tag in ROOT_TAGS else f"{R}/table1_jsbsim_x_{JSB_ALIAS.get(tag, tag)}_{n}v{n}.json"


def seeds(pattern, upto=8):
    return [pattern.format(i) for i in range(1, upto + 1) if os.path.isdir(os.path.join(JX, "runs_hier_v4x", pattern.format(i)))]


# family id, label, group, tags; ammo_trained: Table I files hold the unlimited-ammo evaluation (EVAL_ARGS 1000)
FAMS = [
    ("HH", "MA-SPO · 공개 코드식 업데이트", "paper", ["maspo"] + [t for t in seeds("base_maspo_s{}_30M") if t != "base_maspo_s1_30M"]),
    ("RL", "MA-SPO · RLlib식 업데이트", "paper", seeds("base_maspo_rllib_s{}_30M")),
    ("PPO", "MA-PPO · 공개 코드식 업데이트", "base", [t for t in seeds("base_mappo_s{}_30M")
                                                  if os.path.exists(f"{R}/table1_jax_x_{t}_10v10.json")]),
    ("PPO_RL", "MA-PPO · RLlib식 업데이트", "base", [t for t in seeds("base_mappo_rllib_s{}_30M")
                                                 if os.path.exists(f"{R}/table1_jax_x_{t}_10v10.json")]),
    ("MARS", "MA-MARS", "base", ["mamars"]),
    ("FC", "FC-SPO (계층 없음)", "base", ["fcspo_v4"]),
    ("C0", "C0 · 논문 설정으로 +5M", "tune", ["fair_c0_s1_35M", "fair_c0_s2_35M", "fair_c0_s3_35M"]),
    ("C1", "C1 · 평가용 상대로 학습", "tune", ["fair_c1_s1_35M", "fair_c1_s2_35M", "fair_c1_s3_35M"]),
    ("C2", "C2 · C1 + 1,000스텝 전투", "tune", ["fair_c2_s1_35M", "fair_c2_s2_35M", "fair_c2_s3_35M"]),
    ("X", "X · C2 + 승패 보상", "tune", ["x6_ftA30_35M", "x8_ftA30_s2_35M", "x10_ftA30_s3_35M"]),
    ("V1", "V1 · 혼합 상대 + 1,000스텝 + 승패 보상", "tune", ["v1_ftA30_mixed_35M", "v1_ftA30_mixed_s2_35M", "v1_ftA30_mixed_s3_35M"]),
    ("D1a", "D1a · 상대 전략 무작위", "tune", ["d1a_s1_35M", "d1a_s2_35M", "d1a_s3_35M"]),
    ("D1bFT", "D1b-FT · 상대 다양화, 미세조정", "tune", ["d1b_s1_35M", "d1b_s2_35M", "d1b_s3_35M"]),
    ("D1b", "D1b · 상대 다양화, 처음부터", "tune", ["d1b_scratch_s1_30M", "d1b_scratch_s2_30M", "d1b_scratch_s3_30M"]),
    ("AMMO", "탄약 무제한으로 학습", "ext", seeds("base_maspo_ammo1000_s{}_30M", 3)),
    ("AMMORAND", "탄약 규칙 무작위화 (D1b 설정)", "ext", seeds("d1b_ammorand_s{}_30M", 3)),
    ("SAFE", "안전 스킬로 재학습", "ext", seeds("safe_maspo_s{}_30M", 3)),
]

cmd = []
for fid, label, group, tags in FAMS:
    for tag in tags:
        m = re.search(r"_s(\d+)_", tag)
        seed = int(m.group(1)) if m else 1
        r10, rinf, rjsb = {}, {}, {}
        for n in SIZES:
            if fid == "AMMO":     # trained with unlimited ammunition: stage evaluations are unlimited, ammo10_* is ten bursts
                rinf[n] = wdl(summ(jax10(tag, n)))
                r10[n] = wdl(summ(f"{R}/ammo10_jax_{tag}_{n}v{n}.json"))
            else:
                r10[n] = wdl(summ(jax10(tag, n)))
                rinf[n] = wdl(summ(f"{R}/ammo1000_jax_{tag}_{n}v{n}.json"))
            rjsb[n] = wdl(summ(jsb10(tag, n))) if fid != "AMMO" else None
        if not any(r10.values()) and not any(rinf.values()):
            continue
        cmd.append({"fam": fid, "tag": tag, "seed": seed, "jax10": r10, "jaxinf": rinf, "jsb10": rjsb})
fams = [{"id": f, "label": l, "group": g} for f, l, g, t in FAMS if any(c["fam"] == f for c in cmd)]

F = json.load(open(f"{BASE}/report_v4/final.json"))
X = json.load(open(f"{BASE}/report_v4/crossplay.json"))
crash = {}
for key, lab in (("cpu300_A_mean_3v3", "논문 방식 MA-SPO (시드 1)"), ("cpu300_D1b_s1_mean_3v3", "D1b (시드 1)"),
                 ("cpu300_attack_mean_3v3", "'항상 공격' 규칙")):
    c = F["crash"][key]
    o = c["own_reason"]
    crash[lab] = {"shot": c["own_shot"], "floor": o["floor"], "ceiling": o["ceiling"],
                  "other": round(o["boundary"] + o["overload"] + o.get("diverged", 0) + o.get("unexplained", 0), 2),
                  "total": c["own_losses"], "wdl": c["wdl"]}
safe = []
for task, tl in (("cannon", "공격"), ("track", "추적"), ("escape", "회피")):
    for ac, al in (("f16", "F-16"), ("A4", "A-4")):
        nm = f"{task}_L4_{ac}"
        o = F["lf"].get(f"{nm}_orig_h3000")
        v = summ(f"{R}/lf2/{nm}_lf2alt_h3000.json")
        safe.append({"skill": f"{tl} {al}", "orig": o["crash"] if o else None,
                     "lf2alt": round(100 * v["agent_crashed"], 1) if v else None})
ev = F["evidence"]["commanders"]
# asymmetric battles: the 3v3-trained commander as is, our 1-3 aircraft against 1-5 opponents (tests/job_asym_eval.sh)
asym = []
for tag, lab in (("base_maspo_s4_30M", "MA-SPO 공개 코드식 · 시드 4"), ("base_maspo_rllib_s4_30M", "MA-SPO RLlib식 · 시드 4 (가장 강한 시드)")):
    cells = {}
    for nb in (1, 2, 3):
        for nr in (1, 2, 3, 4, 5):
            s = summ(f"{R}/asym/asym_{tag}_{nb}v{nr}.json")
            if s:
                cells[f"{nb}v{nr}"] = {"wdl": wdl(s), "n": s["episodes"], "opp_lost": round(s["kills_per_ep"], 2),
                                       "opp_crash": round(s["opp_crashes_per_ep"], 2), "own_lost": round(s["own_losses_per_ep"], 2),
                                       "own_crash": round(s["own_crashes_per_ep"], 2), "defend": round(100 * s["option_freq"]["defend"])}
    if cells:
        asym.append({"tag": tag, "label": lab, "cells": cells})

# 3v3 win-rate improvement (report_v4/improve_summary.py -> improve_summary.json): family means per condition with the
# paired 'none' baseline, the JSBSim shield check, the rule-commander sweep
IMP = f"{BASE}/report_v4/improve_summary.json"
imp = json.load(open(IMP)) if os.path.exists(IMP) else {}
improve = {"family": imp.get("family", {}), "rule": imp.get("rule", {}),
           "jsbsim": {k: {kk: vv for kk, vv in v.items() if kk != "per"} for k, v in imp.get("jsbsim", {}).items()},
           "jsbsim_cond": {k: {kk: vv for kk, vv in v.items() if kk != "per"} for k, v in imp.get("jsbsim_cond", {}).items()},
           "jsbsim_rule_shield": imp.get("jsbsim_rule_shield"), "geo": imp.get("geo", {}),
           "stage2": {k: list(v) for k, v in imp.get("stage2", {}).items()}}
# test-time rollout planner and commander ensemble (report_v4/plan_summary.py -> plan_summary.json, 11-16)
PLN = f"{BASE}/report_v4/plan_summary.json"
pln = json.load(open(PLN)) if os.path.exists(PLN) else {}
# 11-21 the planner in JSBSim battles (plan_summary.json jsbsim block): per commander off / planned win on the same 100
# battles and the paired McNemar p (joff / jplan / jp), totals and pending commanders in plan["jsb"]
PJ = pln.get("jsbsim") or {}
pjc = {r["commander"]: r for r in PJ.get("per_commander", [])}
plan = {"main": pln.get("main"), "rule": pln.get("rule_opponent"), "rule_pending": pln.get("rule_pending", []),
        "per": [dict({"c": r["commander"], "off": r["off"]["win"], "plan": r["plan"]["win"]},
                     **({"joff": pjc[r["commander"]]["off"]["win"], "jplan": pjc[r["commander"]]["plan"]["win"],
                         "jp": pjc[r["commander"]]["mcnemar_p"]} if r["commander"] in pjc else {}))
                for r in pln.get("per_commander", [])],
        "checks": [{"check": c["check"], "what": c["what"], "off": c["off"]["win"], "plan": c["plan"]["win"]}
                   for c in pln.get("checks", [])],
        "ensemble": pln.get("ensemble", {}),
        "jsb": {"main": PJ["main"], "pending": PJ.get("pending", [])} if (PJ.get("main") or {}).get("k") else None} if pln else {}
if plan.get("jsb"):
    # 11-22: a commander that won all but n battles without the planner, the n all won with it, cannot get a McNemar p
    # below 2 / 2^n: the template reports it apart (capped) and bounds the others' p (rest)
    cap = lambda r: (r["wins_lost"] == 0 and r["mcnemar_p"] >= 0.05
                     and r["wins_gained"] == round(r["paired"] * (1 - r["off"]["win"] / 100)))
    rows_j = PJ.get("per_commander", [])
    rest_j = [r for r in rows_j if not cap(r)]
    plan["jsb"].update({"capped": [{"c": r["commander"], "off": r["off"]["win"], "n": r["wins_gained"], "p": r["mcnemar_p"]}
                                   for r in rows_j if cap(r)],
                        "rest_k": len(rest_j), "rest_p": max((r["mcnemar_p"] for r in rest_j), default=None),
                        "rest_fisher": max((r["fisher_p"] for r in rest_j), default=None)})

# retrained commanders (report_v4/ext_summary.py -> ext_summary.json, 11-20): battle-length training paired by seed with
# the 150-s control (ftctrlh vs ftctrl), the pool on top of it (ftpoolh vs ftctrlh), and B2 situation inputs / B4 target
# selection (from scratch) against the baseline of the same seed number (11-22) and the mean of the 8 RLlib-style baselines
EXS = f"{BASE}/report_v4/ext_summary.json"
exs = json.load(open(EXS)) if os.path.exists(EXS) else {}
retrain = {}
if exs.get("paired", {}).get("ftctrlh|T1_3"):
    EA, EP, EC = exs["arms"], exs["paired"], exs["per_commander"]
    LBK = ("T1_3", "T1_5", "T1_10", "JSB_3", "IMP_none", "IMP_shield_own", "IMP_safe_shield_geo", "IMP_condopp",
           "IMP_condopp_shield", "XP_heldout", "AMMO_3")
    pick = lambda e: {k: e[k] for k in ("k", "d", "up", "p") if k in e}
    # a = 150-s control, b = battle-length training: means over the paired seeds only (mean_ref / mean)
    retrain["pair"] = {k: dict(pick(EP[f"ftctrlh|{k}"]), a=EP[f"ftctrlh|{k}"]["mean_ref"], b=EP[f"ftctrlh|{k}"]["mean"])
                       for k in LBK if "mean" in EP.get(f"ftctrlh|{k}", {})}
    retrain["mech"] = {f: dict(pick(EP[f"ftctrlh|T1_3|{f}"]), a=EP[f"ftctrlh|T1_3|{f}"]["mean_ref"], b=EP[f"ftctrlh|T1_3|{f}"]["mean"])
                       for f in ("own_crash", "own_shot", "shot", "opp_crash") if "mean" in EP.get(f"ftctrlh|T1_3|{f}", {})}
    retrain["pool"] = {k: pick(EP[f"ftpoolh|{k}"]) for k in ("T1_3", "IMP_condopp", "XP_heldout") if f"ftpoolh|{k}" in EP}
    seeds_lb = []
    for i in range(1, 9):
        b0, c0, h0 = (EC.get(a, {}).get(t.format(i), {}) for a, t in (("base", "base_maspo_rllib_s{}_30M"),
                                                                      ("ftctrl", "ext_ftctrl_s{}_40M"), ("ftctrlh", "ext_ftctrlh_s{}_40M")))
        if "T1_3" in c0 and "T1_3" in h0:
            wv = lambda m, k: m[k]["win"] if k in m else None
            seeds_lb.append({"seed": i, "start": wv(b0, "T1_3"), "ctrl": wv(c0, "T1_3"), "long": wv(h0, "T1_3"),
                             "jctrl": wv(c0, "JSB_3"), "jlong": wv(h0, "JSB_3")})
    retrain["seeds"] = seeds_lb
    # 11-22: arm sizes (final wording once every seed is in) and the comparison with the same-seed baseline
    # (ext_summary.json same_seed: for the +10M arms their own 30M starting point; for B2 / B4, trained from scratch, a
    # same-seed comparison with the exact sign test over seeds, not a paired control)
    ES = exs.get("same_seed", {})
    ssk = lambda e: {k: e[k] for k in ("k", "d", "up", "down", "p_sign", "p_sign_min", "p", "mean", "mean_ref") if k in e}
    retrain["k_total"] = len(EC.get("ftctrlh", {}))
    retrain["start"] = {a: ssk(ES[f"{a}|T1_3"]) for a in ("ftctrlh", "ftctrl") if f"{a}|T1_3" in ES}
    B24K = ("T1_3", "T1_10", "IMP_none", "IMP_condopp", "IMP_safe_shield_geo", "XP_heldout", "JSB_3", "MIX_3")
    keep = lambda e: {k: e[k] for k in ("k", "win", "min", "max", "d_vs_base", "p", "k_base", "own_crash") if k in e}
    retrain["base"] = {k: keep(EA["base"][k]) for k in B24K if k in EA.get("base", {})}
    for arm in ("obs", "tgt"):
        retrain[arm] = {k: keep(EA[arm][k]) for k in B24K if k in EA.get(arm, {})}
        retrain[arm]["done"] = sum("T1_10" in m for m in EC.get(arm, {}).values())
        retrain[arm]["total"] = len(EC.get(arm, {}))
        retrain[arm]["same"] = {k: ssk(ES[f"{arm}|{k}"]) for k in B24K if f"{arm}|{k}" in ES}

# batch status: running = last job of each slot without a later "slot X done"; queued = logs_v4/queue
def friendly(job):
    m = re.search(r"job_ext\.sh (\w+) (\d+)", job)          # 11-09 research extensions B1 / B2 / B4
    if m:
        return {"pool": "연구 확장 1: 다양한 상대로 학습", "poolobs": "연구 확장 1+2: 다양한 상대 + 관측 보강",
                "obs": "연구 확장 2: 관측 보강", "tgt": "연구 확장 4: 목표 선택"}.get(m.group(1), m.group(1)) + f", 시드 {m.group(2)}"
    m = re.search(r"job_ext_ft\.sh (\w+) (\d+)", job)        # 11-10 B1 as paired fine-tuning
    if m:
        return {"pool": "연구 확장 1: 기준 지휘관 + 다양한 상대로 10M 추가 학습", "ctrl": "연구 확장 1 대조군: 논문 상대로 10M 추가 학습",
                "poolh": "긴 전투 학습 + 다양한 상대 (10M 추가)", "ctrlh": "긴 전투 학습 대조군: 논문 상대 (10M 추가)"
                }.get(m.group(1), m.group(1)) + f", 시드 {m.group(2)}"
    if re.search(r"job_plan_\w+\.sh", job):                 # 11-12 test-time rollout planner
        return "시험 시점 계획(미리 보기) 평가"
    if "job_ensemble_eval.sh" in job:
        return "지휘관 앙상블 평가"
    if "job_ext_xp_base.sh" in job:
        return "기준 지휘관 교차 대전 (RLlib식 8개, 연구 확장 비교용)"
    m = re.search(r"job_commander_v4(?:x|rl)?\.sh (\S+)", job)
    if m:
        name = m.group(1)
        rules = [(r"shield_rllib_s(\d+)", "안전장치를 켜고 학습 (RLlib식), 시드 {}"),
                 (r"base_mappo_rllib_s(\d+)", "MA-PPO RLlib식, 시드 {}"), (r"base_mappo_s(\d+)", "MA-PPO 공개 코드식, 시드 {}"),
                 (r"base_maspo_rllib_s(\d+)", "MA-SPO RLlib식, 시드 {}"), (r"base_maspo_ammo1000_s(\d+)", "탄약 무제한 학습, 시드 {}"),
                 (r"base_maspo_s(\d+)", "MA-SPO 공개 코드식, 시드 {}"), (r"safe_maspo_s(\d+)", "안전 스킬 지휘관, 시드 {}"),
                 (r"d1b_ammorand_s(\d+)", "탄약 규칙 무작위화, 시드 {}")]
        for rx, lab in rules:
            mm = re.match(rx, name)
            if mm:
                return lab.format(mm.group(1))
        return name
    m = re.search(r"job_skill_lf2\.sh (\w+)_L4_(\w+)", job)
    if m:
        return f"안전 스킬 학습: {dict(cannon='공격', track='추적', escape='회피')[m.group(1)]} {dict(f16='F-16', A4='A-4')[m.group(2)]}"
    m = re.search(r"job_improve_eval\.sh \d+ (A2|A|B|F|G|X)", job)
    if m:
        return {"A": "3대3 개선 평가: 공개 코드식 지휘관 8개", "A2": "3대3 개선 평가: 공개 코드식 8개에 안전 기술 + 안전장치",
                "B": "3대3 개선 평가: RLlib식 지휘관 8개 + 규칙 지휘관 + 추락 원인",
                "F": "3대3 개선 평가: 경계 규칙 (지휘관 16개)", "G": "3대3 개선 평가: 비행 단계 경계 장치 (지휘관 16개)",
                "X": "연구 확장 지휘관 평가"}[m.group(1)]
    if "job_asym_eval.sh" in job:
        return "수가 다른 전투 평가 (우리 1~3대 대 상대 1~5대)"
    m = re.search(r"job_skill_ppo_l1\.sh (\w+) (\w+)", job)
    if m:
        return f"PPO 스킬 곡선 (Fig. 4): {dict(cannon='공격', track='추적', escape='회피')[m.group(1)]} {dict(f16='F-16', A4='A-4')[m.group(2)]}"
    return job[:60]


log = open(f"{JX}/logs_v4/after_skills.log").read().splitlines()
last = {}
for line in log:
    m = re.match(r"\[([^\]]+)\] slot (\w) \(([^)]*)\): run:(.*)$", line)
    if m:
        last[m.group(2)] = {"t": m.group(1), "gpu": m.group(3), "job": m.group(4), "done": False}
    m = re.match(r"\[[^\]]+\] slot (\w) (done|left)", line)
    if m and m.group(1) in last:
        last[m.group(1)]["done"] = True
    m = (re.match(r"\[[^\]]+\] slot (\w): (slice released|job ended)", line)
         or re.match(r"\[[^\]]+\] FAIL slot (\w):", line))
    if m and m.group(1) in last:
        last[m.group(1)]["done"] = True
gpu_name = lambda g: "새 GPU (RTX PRO 6000)" if g.startswith("GPU-b858") else \
    {"MIG-16189bf3": "A100 1g", "MIG-847ba8b3": "A100 1g", "MIG-b7907664": "A100 1g", "MIG-36948a5e": "A100 3g", "MIG-251f9513": "A100 2g", "MIG-ab6ee6af": "A100 2g"}.get(g[:12], g[:12])
running = [{"name": friendly(v["job"]), "since": v["t"], "where": gpu_name(v["gpu"])} for k, v in sorted(last.items()) if not v["done"]]
queued = [friendly(l[4:]) for l in open(f"{JX}/logs_v4/queue").read().splitlines() if l.startswith("run:")]

out = {"updated": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"),
       "paper": {"MA-SPO": [90, 87, 83], "MA-PPO": [88, 82, 80], "FC-SPO": [0, 0, 0]},
       "fams": fams, "commanders": cmd,
       "crossplay": {"elo": X["bt_elo"], "families": X["families"]},
       "crash": crash, "safe": safe,
       "equiv": {"pairs": ev["pairs"], "diff": round(ev["mean_diff_pp"], 2), "tost": round(ev["tost_margin_pp"], 2),
                 "chi2": round(ev["chi2"], 1)},
       "scale": F["scale"], "running": running, "queued": queued, "asym": asym, "improve": improve, "plan": plan,
       "retrain": retrain,
       "spo_ppo": F.get("cmp_spo_ppo", {}),
       "impl": {"n": F["cmp_rl_hh"]["jax"]["3"]["n"], "jax": {n: F["cmp_rl_hh"]["jax"][n] for n in ("3", "5", "10")},
                "jsbsim": {n: F["cmp_rl_hh"]["jsbsim"][n] for n in ("3", "5", "10")}},
       "battles": json.load(open(f"{BASE}/report_v4/battles/battles.json")) if os.path.exists(f"{BASE}/report_v4/battles/battles.json") else {}}
json.dump(out, open(os.path.join(HERE, "dash_data.json"), "w"), ensure_ascii=False)
print(len(cmd), "commanders in", len(fams), "families;", len(running), "running,", len(queued), "queued")
for f in fams:
    print(" ", f["id"], sum(c["fam"] == f["id"] for c in cmd))
