"""3v3 win-rate improvement (tests/job_improve_eval.sh, tests/job_stage2_post.sh and the stage-2 Table I runs): for every
commander each condition's win / draw / loss and self-crashes against its paired 'none' run (same 500 episodes), the
means over the paper-protocol (HH) and RLlib-style (RL) commanders with exact sign-flip permutation p-values, the
rule-commander sweep, the crash causes with and without the shield, and the commanders trained with the shield.
usage: python3 report_v4/improve_summary.py [--json report_v4/improve_summary.json]"""
import argparse
import itertools
import json
import os
import statistics as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(BASE, "sim2sim_jax", "results_v4")
IMP = os.path.join(R, "improve")
HH = ["maspo"] + [f"base_maspo_s{i}_30M" for i in range(2, 9)]
RL = [f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)]
S2 = [f"shield_rllib_s{i}_30M" for i in (1, 2, 3)]            # trained with the shield on (stage 2)
FAMS = {"HH": HH, "RL": RL, "ALL": HH + RL, "S2": S2}
CONDS = ("none", "shield_own", "safe_own", "safe_shield", "hybrid", "hybrid_shield", "condopp", "shield_fence",
         "safe_shield_fence", "condopp_shield", "shield_geo", "safe_shield_geo")
LAB = {"none": "no change", "shield_own": "shield (ours)", "safe_own": "safe attack skills (ours)",
       "safe_shield": "safe attack skills + shield (ours)", "hybrid": "hybrid leader (threat defend + 4 km gate)",
       "hybrid_shield": "hybrid leader + shield", "condopp": "conditional opponent (robustness)",
       "shield_fence": "shield + geofence rule (34 km)", "safe_shield_fence": "safe skills + shield + geofence",
       "condopp_shield": "conditional opponent, our shield on",
       "shield_geo": "shield + flight-level geofence (B3)", "safe_shield_geo": "safe skills + shield + flight geofence"}
# B3 (11-09): the flight-level geofence against the same devices without it (paired, same battles)
GEO_REF = {"shield_geo": "shield_own", "safe_shield_geo": "safe_shield"}
JSB_GEO_REF = {"shield_geo": "shield", "safe_shield_geo": "safe_shield"}
STAGE2 = [f"shield_rllib_s{i}" for i in (1, 2, 3)]


def load(path):
    return json.load(open(path))["summary"] if os.path.exists(path) else None


def row(s):
    return {"win": round(100 * s["win"], 1), "draw": round(100 * s["draw"], 1), "loss": round(100 * s["loss"], 1),
            "own_crash": round(s["own_crashes_per_ep"], 2), "opp_crash": round(s["opp_crashes_per_ep"], 2),
            "attack": round(100 * s["option_freq"]["attack"], 1), "episodes": s["episodes"]}


def signflip_p(d):
    """Exact two-sided sign-flip permutation p of the mean of paired differences d (k <= 20)."""
    k, obs = len(d), abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-9 for signs in itertools.product((1, -1), repeat=k))
    return hits / 2 ** k


def family(tags, cond):
    rows, base = [], []
    for t in tags:
        s0, s1 = load(f"{IMP}/none_{t}_3v3.json"), load(f"{IMP}/{cond}_{t}_3v3.json")
        if s0 and s1:
            rows.append(row(s1))
            base.append(row(s0))
    if not rows:
        return None
    dw = [r["win"] - b["win"] for r, b in zip(rows, base)]
    dc = [r["own_crash"] - b["own_crash"] for r, b in zip(rows, base)]
    out = {"k": len(rows), "win": round(st.mean(r["win"] for r in rows), 1),
           "draw": round(st.mean(r["draw"] for r in rows), 1), "loss": round(st.mean(r["loss"] for r in rows), 1),
           "own_crash": round(st.mean(r["own_crash"] for r in rows), 2),
           "opp_crash": round(st.mean(r["opp_crash"] for r in rows), 2),
           "attack": round(st.mean(r["attack"] for r in rows), 1),
           "min_win": min(r["win"] for r in rows), "max_win": max(r["win"] for r in rows)}
    if cond != "none":
        out |= {"d_win": round(st.mean(dw), 1), "d_win_sd": round(st.stdev(dw), 1) if len(dw) > 1 else None,
                "d_win_min": round(min(dw), 1), "d_win_max": round(max(dw), 1), "improved": sum(x > 0 for x in dw),
                "d_own_crash": round(st.mean(dc), 2), "p": round(signflip_p(dw), 4) if len(dw) >= 3 else None}
    return out


def jsb(path):
    """JSBSim Table I file -> win / draw / loss % and own self-crashes per battle (from the episode records)."""
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    s, eps = d["summary"], d["episodes"]
    return {"win": round(100 * s["win"], 1), "draw": round(100 * s["draw"], 1), "loss": round(100 * s["loss"], 1),
            "own_crash": round(sum(e["own_dead"] - e["own_shot"] for e in eps) / len(eps), 2),
            "episodes": len(eps), "shield_s_own": s.get("shield_s_own"),
            "seeds": [e["seed"] for e in eps]}


JSB_CONDS = ("shield", "hybrid_shield", "safe", "safe_shield", "shield_geo", "safe_shield_geo")   # job_jsbsim_improve.sh


def paired(tags, cond, ref, path):
    """cond against ref on the same battles (both from path(cond, tag)): mean win, d_win, sign-flip p, own crashes."""
    rows = []
    for t in tags:
        a, b = path(ref, t), path(cond, t)
        if a and b:
            rows.append((t, a, b))
    if not rows:
        return None
    dw = [b["win"] - a["win"] for _, a, b in rows]
    return {"k": len(rows), "ref": ref, "win_ref": round(st.mean(a["win"] for _, a, _ in rows), 1),
            "win": round(st.mean(b["win"] for _, _, b in rows), 1), "d_win": round(st.mean(dw), 1),
            "d_win_min": round(min(dw), 1), "d_win_max": round(max(dw), 1), "improved": sum(x > 0 for x in dw),
            "worse": sum(x < 0 for x in dw), "p": round(signflip_p(dw), 4) if len(dw) >= 3 else None,
            "own_crash_ref": round(st.mean(a["own_crash"] for _, a, _ in rows), 2),
            "own_crash": round(st.mean(b["own_crash"] for _, _, b in rows), 2),
            "loss_ref": round(st.mean(a["loss"] for _, a, _ in rows), 1) if "loss" in rows[0][1] else None,
            "loss": round(st.mean(b["loss"] for _, _, b in rows), 1) if "loss" in rows[0][2] else None}


def jsb_family(tags, cond="shield"):
    rows = []
    for t in tags:
        s0 = jsb(f"{R}/table1_jsbsim_maspo_3v3.json" if t == "maspo" else f"{R}/table1_jsbsim_x_{t}_3v3.json")
        s1 = jsb(f"{R}/table1_jsbsim_{cond}_{t}_3v3.json")
        if s0 and s1:
            assert s0["seeds"] == s1["seeds"], t          # paired: the same JSBSim battles
            rows.append((t, s0, s1))
    if not rows:
        return None
    dw = [b["win"] - a["win"] for _, a, b in rows]
    return {"k": len(rows), "none": round(st.mean(a["win"] for _, a, _ in rows), 1),
            "shield": round(st.mean(b["win"] for _, _, b in rows), 1), "d_win": round(st.mean(dw), 1),
            "d_win_min": round(min(dw), 1), "d_win_max": round(max(dw), 1), "improved": sum(x > 0 for x in dw),
            "p": round(signflip_p(dw), 4) if len(dw) >= 3 else None,
            "own_crash_none": round(st.mean(a["own_crash"] for _, a, _ in rows), 2),
            "own_crash_shield": round(st.mean(b["own_crash"] for _, _, b in rows), 2),
            "per": {t: {"none": a["win"], "shield": b["win"], "crash_none": a["own_crash"],
                        "crash_shield": b["own_crash"]} for t, a, b in rows}}


def crash_reasons(path):
    s = load(path)
    if not s or "crash" not in s:
        return None
    c = s["crash"]["own"]
    return {"win": round(100 * s["win"], 1), "crashes": round(c["crashes_per_ep"], 3),
            **{k: round(v, 3) for k, v in c["by_reason_per_ep"].items()},
            "by_skill": {k: round(v["crashes_per_ep"], 3) for k, v in c["by_skill"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(BASE, "report_v4", "improve_summary.json"))
    a = ap.parse_args()
    out = {"commanders": {}, "family": {}, "rule": {}, "diag": {}, "stage2": {}, "jsbsim": {}, "jsbsim_cond": {}}
    for t in HH + RL + S2:
        for cond in CONDS:
            s = load(f"{IMP}/{cond}_{t}_3v3.json")
            if s:
                out["commanders"].setdefault(t, {})[cond] = row(s)
    for fam, tags in FAMS.items():
        for cond in CONDS:
            f = family(tags, cond)
            if f:
                out["family"][f"{fam}|{cond}"] = f
    for fam, tags in FAMS.items():
        for cond in JSB_CONDS:
            f = jsb_family(tags, cond)
            if f:
                out["jsbsim_cond"][f"{fam}|{cond}"] = f
                if cond == "shield":
                    out["jsbsim"][fam] = f
    rj = jsb(f"{R}/table1_jsbsim_rule_shield_rule_3v3.json")
    if rj:
        out["jsbsim_rule_shield"] = {k: v for k, v in rj.items() if k != "seeds"}
    for att in (3, 4, 5, 6, 8):                         # 5 km / 3 km is stage 1's rule_own (results_v4/shield)
        for dfn in (2, 3, 5):
            p = (f"{R}/shield/rule_own_rule_3v3.json" if (att, dfn) == (5, 3)
                 else f"{IMP}/rule_a{att}_d{dfn}_rule_3v3.json")
            s = load(p)
            if s:
                out["rule"][f"{att}|{dfn}"] = row(s)
    for cond in ("rule_own_shield", "rule_both"):
        s = load(f"{R}/shield/{cond}_rule_3v3.json")
        if s:
            out["rule"][cond] = row(s)
    s = load(f"{IMP}/rule_safe_shield_rule_3v3.json")
    if s:
        out["rule"]["rule_safe_shield"] = row(s)
    for t in ("base_maspo_s4_30M", "base_maspo_s7_30M", "base_maspo_rllib_s3_30M", "base_maspo_rllib_s4_30M"):
        for cond in ("none", "shield_own", "shield_fence", "shield_geo"):
            c = crash_reasons(f"{IMP}/diag_{cond}_{t}_3v3.json")
            if c:
                out["diag"].setdefault(t, {})[cond] = c
    for name in STAGE2:
        e = {}
        for stage in (5, 10, 15, 20, 25, 30):
            for n in (3, 5, 10):
                s = load(f"{R}/table1_jax_x_{name}_{stage}M_{n}v{n}.json")
                if s:
                    e.setdefault("table1_shield", {})[f"{stage}M|{n}"] = row(s)
        for cond in ("noshield", "condopp_shield", "hybrid_shield"):
            for n in (3, 5, 10):
                s = load(f"{IMP}/stage2_{cond}_{name}_30M_{n}v{n}.json")
                if s:
                    e.setdefault(cond, {})[str(n)] = row(s)
        if e:
            out["stage2"][name] = e
    def jax_row(c, t):
        s = load(f"{IMP}/{c}_{t}_3v3.json")
        return row(s) if s else None

    def jsb_row(c, t):
        return jsb(f"{R}/table1_jsbsim_{c}_{t}_3v3.json")
    out["geo"] = {}
    for fam in ("HH", "RL", "ALL"):
        for cond, ref in GEO_REF.items():
            f = paired(FAMS[fam], cond, ref, jax_row)
            if f:
                out["geo"][f"jax|{fam}|{cond}"] = f
        for cond, ref in JSB_GEO_REF.items():
            f = paired(FAMS[fam], cond, ref, jsb_row)
            if f:
                out["geo"][f"jsbsim|{fam}|{cond}"] = f
    json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False)
    print("== 3v3, 500 battles per condition, change against the paired 'none' run (pp; self-crashes per battle)")
    for fam in ("HH", "RL", "ALL", "S2"):
        f0 = out["family"].get(f"{fam}|none")
        if not f0:
            continue
        print(f"-- {fam} (k={f0['k']}): none {f0['win']:.1f}% (range {f0['min_win']:.0f}-{f0['max_win']:.0f}), "
              f"own crash {f0['own_crash']:.2f}")
        for cond in CONDS[1:]:
            f = out["family"].get(f"{fam}|{cond}")
            if f:
                print(f"   {LAB[cond]:44s} {f['win']:5.1f}%  d {f['d_win']:+5.1f} (sd {f['d_win_sd']}, "
                      f"{f['d_win_min']:+.0f}..{f['d_win_max']:+.0f}, {f['improved']}/{f['k']} up, p {f['p']})  "
                      f"own crash {f['own_crash']:.2f} ({f['d_own_crash']:+.2f})  draw {f['draw']:.1f}")
    for key, f in out["jsbsim_cond"].items():
        fam, cond = key.split("|")
        print(f"-- JSBSim 3v3 (300 battles, paired) {fam} {cond} k={f['k']}: none {f['none']:.1f}% -> {f['shield']:.1f}% "
              f"(d {f['d_win']:+.1f}, {f['improved']}/{f['k']} up, p {f['p']}); own crash {f['own_crash_none']:.2f} -> "
              f"{f['own_crash_shield']:.2f}")
    for key, f in out["geo"].items():
        print(f"-- geofence {key}: {f['ref']} {f['win_ref']:.1f}% -> {f['win']:.1f}% (d {f['d_win']:+.1f}, "
              f"{f['improved']} up / {f['worse']} down of {f['k']}, p {f['p']}); own crash {f['own_crash_ref']:.2f} -> "
              f"{f['own_crash']:.2f}" + (f"; loss {f['loss_ref']:.1f} -> {f['loss']:.1f}" if f['loss'] is not None else ""))
    if "jsbsim_rule_shield" in out:
        v = out["jsbsim_rule_shield"]
        print(f"-- JSBSim rule commander + shield: {v['win']:.1f}/{v['draw']:.1f}/{v['loss']:.1f}")
    if out["rule"]:
        print("-- rule commander (attack within A km, defend when threatened within D km), 3v3")
        for k, v in out["rule"].items():
            print(f"   {k:18s} {v['win']:5.1f}/{v['draw']:4.1f}/{v['loss']:4.1f}  own crash {v['own_crash']:.2f}")
    for t, v in out["diag"].items():
        for cond, c in v.items():
            print(f"   diag {t:26s} {cond:10s} win {c['win']:5.1f}  crashes {c['crashes']:.2f} (floor {c['floor']:.2f}, "
                  f"ceiling {c['ceiling']:.2f}, boundary {c['boundary']:.2f}, overload {c['overload']:.2f})")
    for name, e in out["stage2"].items():
        print(f"-- stage 2 {name}: " + ", ".join(f"{k} {v['win']:.0f}" for k, v in e.get("table1_shield", {}).items())
              + "".join(f"; {c} " + "/".join(f"{v['win']:.0f}" for v in e[c].values())
                        for c in ("noshield", "condopp_shield", "hybrid_shield") if c in e))


if __name__ == "__main__":
    main()
