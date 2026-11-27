"""Research extensions (11-09, user: "다양한 상대로 다시 학습 ... 지휘관 관측 보강 ... 목표 선택 ... 추가로 시드도"):
RLlib-style MA-SPO commanders trained from scratch for 30M commander steps (sim2sim_jax/tests/job_ext.sh) with
  pool     B1 opponent pool (scripted mixes with Table I's held out, rule commanders with the 5 / 3 km box held out,
           earlier commanders HH1-4 + RL1-4)
  poolobs  B1 + B2 situation token
  obs      B2 only
  tgt      B4 target selection (option x nearest / second-nearest enemy)
against the 8 RLlib-style baseline commanders (base_maspo_rllib_s1-8: same trainer, budget and opponents as the paper).
Metrics per commander: JAX Table I (1000 battles; 3v3 every 5M), the paired 500-battle protocol of
tests/job_improve_eval.sh (none, shield, safe+shield, condopp = rule opponent at 5 / 3 km, condopp+shield, geofence),
held-out mixes, fresh conditions, unlimited ammunition, cross-play (results_v4/ext/xp_<tag>.json: against held-out
HH5-8 / RL5-8, league HH1-4 / RL1-4, script) and JSBSim Table I. Arm vs baseline: mean difference, Welch 95% CI,
exact permutation p (two-sided) over commanders.
same_seed (11-22): every arm against the baseline commander of the same seed number (base_maspo_rllib_s<k>_30M): the
starting point of the +10M arms; for B2 / B4 (from scratch) a same-seed comparison, not a paired control. Mean
difference, seeds higher / lower, exact two-sided sign test over seeds (and its smallest possible p), sign-flip p.
usage: python3 report_v4/ext_summary.py   -> report_v4/ext_summary.json
"""
import itertools
import json
import math
import os
import re
import statistics as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(BASE, "sim2sim_jax", "results_v4")
IMP = os.path.join(R, "improve")
ARMS = {"base": [f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)],
        "ftpool": [f"ext_ftpool_s{i}_40M" for i in range(1, 6)],
        "ftctrl": [f"ext_ftctrl_s{i}_40M" for i in range(1, 9)],
        "ftpoolh": [f"ext_ftpoolh_s{i}_40M" for i in range(1, 6)],
        "ftctrlh": [f"ext_ftctrlh_s{i}_40M" for i in range(1, 9)],
        "obs": [f"ext_obs_s{i}_30M" for i in range(1, 6)],
        "tgt": [f"ext_tgt_s{i}_30M" for i in range(1, 6)]}
LAB = {"base": "RLlib-style baseline (30M)", "ftpool": "B1 opponent pool, +10M from the baseline",
       "ftctrl": "control: paper opponents, +10M from the baseline",
       "ftpoolh": "B1 opponent pool, +10M, battle-length training (h1000, win/draw, ammo draw)",
       "ftctrlh": "control: paper opponents, +10M, battle-length training", "obs": "B2 situation token (from scratch)",
       "tgt": "B4 target selection (from scratch)"}
# B1 is paired by seed: ext_ftpool_s<i> and ext_ftctrl_s<i> both continue base_maspo_rllib_s<i>_30M
PAIRS = (("ftpool", "ftctrl"), ("ftpoolh", "ftctrlh"), ("ftctrlh", "ftctrl"))   # last: battle-length vs paper settings
# the first B1 form (11-09, from scratch, paper settings) stopped early: Table I 3v3 of its snapshots
SCRATCH = {"ext_poolobs_s1": (5, 10), "ext_pool_s1": (5,)}
IMP_CONDS = ("none", "shield_own", "safe_shield", "condopp", "condopp_shield", "shield_geo", "safe_shield_geo")
FRESH = ("aggr_4v4", "aggr_7v7", "attack90_3v3", "attack90_5v5", "engage_3v3", "engage_5v5", "aggr_3v3_h2000")


def summ(path):
    if not os.path.exists(path):
        return None
    s = json.load(open(path))["summary"]
    out = {"win": 100 * s["win"], "draw": 100 * s["draw"], "loss": 100 * s["loss"]}
    if "own_crashes_per_ep" in s:
        out["own_crash"] = s["own_crashes_per_ep"]
    # 11-20: how a battle is won, per battle (JAX files only): opponents shot down by us (kills minus opponent
    # self-crashes), opponent self-crashes, own aircraft shot down (losses minus own self-crashes)
    if "kills_per_ep" in s and "opp_crashes_per_ep" in s:
        out["shot"] = s["kills_per_ep"] - s["opp_crashes_per_ep"]
        out["opp_crash"] = s["opp_crashes_per_ep"]
    if "own_losses_per_ep" in s and "own_crashes_per_ep" in s:
        out["own_shot"] = s["own_losses_per_ep"] - s["own_crashes_per_ep"]
    return out


def crossplay(tag):
    """win % against the held-out commanders (HH5-8, RL5-8), the league (HH1-4, RL1-4) and the script"""
    p = os.path.join(R, "ext", f"xp_{tag}.json")
    if not os.path.exists(p):
        return None
    pairs = json.load(open(p))["pairs"]
    grp = {"heldout": [], "league": [], "script": []}
    for k, v in pairs.items():
        b, r = k.split("|")
        if b != "NEW":
            continue
        if r == "SCR":
            grp["script"].append(100 * v["win"])
        elif r[:2] in ("HH", "RL"):
            grp["heldout" if int(r[2:]) >= 5 else "league"].append(100 * v["win"])
    if len(grp["heldout"]) < 7 or len(grp["league"]) < 7:     # unfinished (a baseline RL commander misses itself)
        return None
    return {k: st.mean(v) for k, v in grp.items() if v}


def metrics(tag):
    m = {}
    for n in (3, 5, 10):
        s = summ(f"{R}/table1_jax_x_{tag}_{n}v{n}.json")
        if s:
            m[f"T1_{n}"] = s
        s = summ(f"{R}/table1_jsbsim_x_{tag}_{n}v{n}.json")
        if s:
            m[f"JSB_{n}"] = s
        s = summ(f"{R}/ammo1000_jax_{tag}_{n}v{n}.json")
        if s:
            m[f"AMMO_{n}"] = s
        s = summ(f"{R}/table1mixed_jax_{tag}_{n}v{n}.json")
        if s:
            m[f"MIX_{n}"] = s
    for stg in ("uniform", "defensive"):
        for n in (3, 5):
            s = summ(f"{R}/table1heldout_jax_{tag}_{stg}_{n}v{n}.json")
            if s:
                m[f"HO_{stg}_{n}"] = s
    for c in FRESH:
        s = summ(f"{R}/fresh_jax_{tag}_{c}.json")
        if s:
            m[f"FR_{c}"] = s
    for c in IMP_CONDS:
        s = summ(f"{IMP}/{c}_{tag}_3v3.json")
        if s:
            m[f"IMP_{c}"] = s
    xp = crossplay(tag)
    if xp:
        for k, v in xp.items():
            m[f"XP_{k}"] = {"win": v}
    # training curve: Table I 3v3 every 5M
    name = tag.rsplit("_", 1)[0] if tag.endswith("M") else tag
    for stage in (5, 10, 15, 20, 25, 30, 35, 40):
        s = summ(f"{R}/table1_jax_x_{name}_{stage}M_3v3.json")
        if s:
            m[f"CURVE_{stage}"] = s
    return m


def signflip(d):
    """exact two-sided sign-flip p of the mean paired difference"""
    obs = abs(st.mean(d))
    hits = tot = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        hits += abs(st.mean([s * x for s, x in zip(signs, d)])) >= obs - 1e-9
        tot += 1
    return hits / tot


def sign_p(d):
    """exact two-sided sign test over seeds (ties dropped); None when every difference is zero"""
    x = [v for v in d if v != 0]
    n, k = len(x), sum(v > 0 for v in x)
    if not n:
        return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def seed_no(tag):
    return int(re.search(r"_s(\d+)_", tag).group(1))


def perm_p(a, b):
    """exact two-sided permutation p of the difference in means (all splits of the pooled values)"""
    pool, na = a + b, len(a)
    obs = abs(st.mean(a) - st.mean(b))
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), na):
        s = set(idx)
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in s]
        hits += abs(st.mean(x) - st.mean(y)) >= obs - 1e-9
        tot += 1
    return hits / tot


def welch_ci(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return (0.0, 0.0)
    dfree = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    # t quantile 0.975 for the Welch degrees of freedom (Hill's approximation is enough at these sizes)
    t = _t975(dfree)
    d = st.mean(a) - st.mean(b)
    return (d - t * se, d + t * se)


def _t975(df):
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}
    keys = sorted(table)
    if df >= 30:
        return 1.96 + (2.042 - 1.96) * 30 / df
    lo = max(k for k in keys if k <= max(df, 1))
    hi = min(k for k in keys if k >= max(df, 1))
    if lo == hi:
        return table[lo]
    return table[lo] + (table[hi] - table[lo]) * (df - lo) / (hi - lo)


def main():
    per = {arm: {t: metrics(t) for t in tags} for arm, tags in ARMS.items()}
    keys = sorted({k for a in per.values() for m in a.values() for k in m})
    out = {"arms": {}, "per_commander": per}
    for arm, tags in ARMS.items():
        fam = {}
        for k in keys:
            vals = [per[arm][t][k]["win"] for t in tags if k in per[arm][t]]
            if not vals:
                continue
            e = {"k": len(vals), "win": round(st.mean(vals), 1), "sd": round(st.stdev(vals), 1) if len(vals) > 1 else None,
                 "min": round(min(vals), 1), "max": round(max(vals), 1)}
            for f in ("loss", "draw", "own_crash", "shot", "opp_crash", "own_shot"):
                fv = [per[arm][t][k][f] for t in tags if k in per[arm][t] and f in per[arm][t][k]]
                if fv:
                    e[f] = round(st.mean(fv), 1 if f in ("loss", "draw") else 2)
            if arm != "base":
                bv = [per["base"][t][k]["win"] for t in ARMS["base"] if k in per["base"][t]]
                if len(vals) >= 2 and len(bv) >= 2:
                    ci = welch_ci(vals, bv)
                    e |= {"d_vs_base": round(st.mean(vals) - st.mean(bv), 1), "ci95": [round(ci[0], 1), round(ci[1], 1)],
                          "p": round(perm_p(vals, bv), 4), "k_base": len(bv)}
            fam[k] = e
        out["arms"][arm] = fam
    # B1 paired by seed (same starting commander): ftpool - ftctrl per seed, exact sign-flip p
    out["paired"] = {}
    for a, b in PAIRS:
        for k in keys:
            ab = [(per[a][ta][k]["win"], per[b][tb][k]["win"]) for ta, tb in zip(ARMS[a], ARMS[b])
                  if k in per[a][ta] and k in per[b][tb]]
            d = [x - y for x, y in ab]
            if d:
                # 11-20: mean / mean_ref = the two arms' means over the paired seeds only (the arm means in 'arms' can
                # include a seed whose partner is still training)
                out["paired"][f"{a}|{k}"] = {"k": len(d), "d": round(st.mean(d), 1), "min": round(min(d), 1),
                                             "max": round(max(d), 1), "up": sum(x > 0 for x in d),
                                             "p": round(signflip(d), 4) if len(d) >= 3 else None,
                                             "mean": round(st.mean(x for x, _ in ab), 1),
                                             "mean_ref": round(st.mean(y for _, y in ab), 1)}
            for f in ("own_crash", "shot", "opp_crash", "own_shot"):     # 11-20: per battle, '<arm>|<metric>|<field>'
                ab = [(per[a][ta][k][f], per[b][tb][k][f]) for ta, tb in zip(ARMS[a], ARMS[b])
                      if f in per[a][ta].get(k, {}) and f in per[b][tb].get(k, {})]
                d = [x - y for x, y in ab]
                if d:
                    out["paired"][f"{a}|{k}|{f}"] = {"k": len(d), "d": round(st.mean(d), 2), "min": round(min(d), 2),
                                                     "max": round(max(d), 2), "up": sum(x > 0 for x in d),
                                                     "p": round(signflip(d), 4) if len(d) >= 3 else None,
                                                     "mean": round(st.mean(x for x, _ in ab), 2),
                                                     "mean_ref": round(st.mean(y for _, y in ab), 2)}
    # 11-22: every arm against the baseline of the same seed number (see the docstring); vals / ref per seed in 'seeds'
    out["same_seed"] = {}
    bt = {seed_no(t): t for t in ARMS["base"]}
    for arm, tags in ARMS.items():
        if arm == "base":
            continue
        for k in keys:
            trip = [(seed_no(t), per[arm][t][k]["win"], per["base"][bt[seed_no(t)]][k]["win"]) for t in tags
                    if seed_no(t) in bt and k in per[arm][t] and k in per["base"][bt[seed_no(t)]]]
            if not trip:
                continue
            d = [x - y for _, x, y in trip]
            ps = sign_p(d)
            out["same_seed"][f"{arm}|{k}"] = {
                "k": len(d), "d": round(st.mean(d), 1), "min": round(min(d), 1), "max": round(max(d), 1),
                "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d),
                "p_sign": None if ps is None else round(ps, 4), "p_sign_min": round(2 / 2 ** len(d), 4),
                "p": round(signflip(d), 4) if len(d) >= 3 else None,
                "mean": round(st.mean(x for _, x, _ in trip), 1), "mean_ref": round(st.mean(y for _, _, y in trip), 1),
                "seeds": [s for s, _, _ in trip], "vals": [round(x, 1) for _, x, _ in trip],
                "ref": [round(y, 1) for _, _, y in trip]}
    out["scratch"] = {}
    for name, stages in SCRATCH.items():
        for stg in stages:
            s0 = summ(f"{R}/table1_jax_x_{name}_{stg}M_3v3.json")
            if s0:
                out["scratch"][f"{name}_{stg}M"] = s0
    json.dump(out, open(os.path.join(BASE, "report_v4", "ext_summary.json"), "w"), indent=1)
    for a, b in PAIRS:
        rows = [(k, out["paired"].get(f"{a}|{k}")) for k in ("T1_3", "T1_5", "T1_10", "IMP_condopp", "IMP_condopp_shield",
                                                            "XP_heldout", "XP_league", "IMP_safe_shield_geo", "AMMO_3",
                                                            "FR_engage_3v3", "FR_attack90_3v3", "JSB_3")]
        if any(e for _, e in rows):
            print(f"== B1 paired by seed: {a} minus {b} (both +10M from the same baseline commander)")
            for k, e in rows:
                if e:
                    print(f"   {k:22s} d {e['d']:+5.1f} ({e['min']:+.1f}..{e['max']:+.1f}, {e['up']}/{e['k']} up, p {e['p']})")
    if out["scratch"]:
        print("== B1 from scratch (stopped): " + ", ".join(f"{k} {v['win']:.0f}/{v['draw']:.0f}/{v['loss']:.0f}"
                                                          for k, v in out["scratch"].items()))
    show = ["T1_3", "T1_5", "T1_10", "IMP_none", "IMP_condopp", "IMP_condopp_shield", "IMP_safe_shield",
            "IMP_safe_shield_geo", "XP_heldout", "XP_league", "XP_script", "AMMO_3", "MIX_3", "FR_aggr_4v4",
            "FR_attack90_3v3", "FR_engage_3v3", "JSB_3"]
    for arm in ARMS:
        fam = out["arms"][arm]
        done = len([t for t in ARMS[arm] if "T1_10" in per[arm][t]])
        print(f"== {LAB[arm]} ({done}/{len(ARMS[arm])} commanders finished)")
        for k in show:
            e = fam.get(k)
            if not e:
                continue
            cmp = (f"  d {e['d_vs_base']:+5.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}] p {e['p']:.3f}"
                   if "d_vs_base" in e else "")
            print(f"   {k:22s} win {e['win']:5.1f} (sd {e['sd']}, k {e['k']})" + cmp)
        curve = [(s, fam.get(f"CURVE_{s}")) for s in (5, 10, 15, 20, 25, 30, 35, 40)]
        if any(c for _, c in curve):
            print("   curve 3v3: " + "  ".join(f"{s}M {c['win']:.0f}" for s, c in curve if c))
    for arm in ("obs", "tgt", "ftctrlh", "ftctrl"):
        rows = [(k, out["same_seed"].get(f"{arm}|{k}")) for k in ("T1_3", "T1_10", "JSB_3", "IMP_condopp",
                                                                 "IMP_safe_shield_geo", "XP_heldout")]
        if any(e for _, e in rows):
            print(f"== {LAB[arm]} against the same-seed baseline (exact sign test over seeds)")
            for k, e in rows:
                if e:
                    print(f"   {k:22s} d {e['d']:+5.1f} ({e['up']}/{e['k']} higher, {e['down']} lower, sign p {e['p_sign']}, "
                          f"smallest possible {e['p_sign_min']}; sign-flip p {e['p']})")


if __name__ == "__main__":
    main()
