"""Summary of the test-time rollout planner (tests/plan_hier_jax.py, config h10k8z1: 15 s ahead, 8 common-random-number
rollouts per option, z = 1, no critic) against the same commander without planning (off), Table I 3v3, 100 battles each.

Reads sim2sim_jax/results_v4/plan/*.json and writes report_v4/plan_summary.json:
  main     the 16 MA-SPO commanders (RLlib-style s1-8, public-code s1-8), Table I scripted opponents, battle set 777
  checks   one row per robustness check (rule opponent, new battle set 778, wrong hit probability, wrong opponent skills,
           unlimited ammo, MA-PPO commander, with the safety devices)
  per_commander, wins, kills, own/opp crashes, decisions changed, wall time
  jsbsim   (11-21) the same planner in JSBSim battles (tests/plan_hier_jsbsim.py, sim2sim_jax/results_v4/plan_jsbsim/
           <tag>_off_100_3v3.json and <tag>_h10k8z1_100_3v3.json, Table I 3v3 battles 100000-100099): per commander off and
           planned W/D/L, own crashes / shot down, our shoot-downs, opponent self-crashes, decisions changed, McNemar test
           on the paired battles (and Fisher's test, the two runs read as independent samples), off battles identical to
           the stored JSBSim Table I battles, the commander's JAX numbers
           (battle set 777, other battles) side by side; group means, commander-level sign test, transfer checks;
           (11-22) main.off_runs*: every planner-off run so far, also those still waiting for their planned run
Commander-level test: exact two-sided sign test on the per-commander differences (ties dropped).
usage: python3 report_v4/plan_summary.py
"""
import collections
import glob
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "sim2sim_jax", "results_v4", "plan")
PLANJ = os.path.join(ROOT, "sim2sim_jax", "results_v4", "plan_jsbsim")
RES = os.path.join(ROOT, "sim2sim_jax", "results_v4")
OUT = os.path.join(ROOT, "report_v4", "plan_summary.json")
CFG = "h10k8z1"


def load(name):
    p = os.path.join(PLAN, name)
    return json.load(open(p))["summary"] if os.path.exists(p) else None


def commanders():
    """(label, file prefix) of the 16 MA-SPO commanders; public-code s1 is stored as 'maspo'."""
    out = [(f"RLlib s{s}", f"base_maspo_rllib_s{s}_30M") for s in range(1, 9)]
    out += [("public s1", "maspo")] + [(f"public s{s}", f"base_maspo_s{s}_30M") for s in range(2, 9)]
    return out


def pair(prefix, cond):
    """(off, plan) summaries of one commander under one condition; the RLlib s3 pilot files carry no condition."""
    off, pl = load(f"{prefix}_{cond}_off_100_3v3.json"), load(f"{prefix}_{cond}_{CFG}_100_3v3.json")
    if cond == "none" and prefix == "base_maspo_rllib_s3_30M":
        off = off or load(f"{prefix}_off_100_3v3.json")
        pl = pl or load(f"{prefix}_{CFG}_100_3v3.json")
    return off, pl


def row(s):
    return {"win": round(100 * s["win"], 1), "draw": round(100 * s["draw"], 1), "loss": round(100 * s["loss"], 1),
            "kills": round(s["kills_per_ep"], 2), "own_crash": round(s["own_crashes_per_ep"], 2),
            "opp_crash": round(s["opp_crashes_per_ep"], 2), "len": round(s["mean_len"], 0),
            "changed": None if s.get("changed_share") is None else round(100 * s["changed_share"], 1),
            "wall_h": round(s.get("wall_s", 0) / 3600, 2)}


def sign_p(diffs):
    d = [x for x in diffs if x != 0]
    n, k = len(d), sum(x > 0 for x in d)
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def ensemble():
    """Commander ensemble (tests/eval_hier_jax.py --ensemble, mean of the members' option probabilities), 500 battles.
    The members' mean comes from report_v4/improve_summary.json (same 500 battles, battle set 777) and, for the new
    battle set 778, from the member files evaluated with it."""
    ens = os.path.join(ROOT, "sim2sim_jax", "results_v4", "ensemble")
    fam = json.load(open(os.path.join(ROOT, "report_v4", "improve_summary.json"))).get("family", {})
    out = {}
    for cond in ("none", "safe_shield_geo", "condopp", "condopp_shield"):
        for mode, tag in (("prob", "ALL16"), ("vote", "ALL16vote")):
            p = os.path.join(ens, f"{tag}_{cond}.json")
            if os.path.exists(p):
                s = json.load(open(p))["summary"]
                m = fam.get(f"ALL|{cond}") or {}
                out[f"{mode}|{cond}"] = {"win": round(100 * s["win"], 1), "members_mean": m.get("win"),
                                         "members_max": m.get("max_win"), "kills": round(s["kills_per_ep"], 2),
                                         "opp_crash": round(s["opp_crashes_per_ep"], 2),
                                         "own_crash": round(s["own_crashes_per_ep"], 2)}
    p778 = os.path.join(ens, "seed778", "ALL16_none.json")
    mem = [json.load(open(f))["summary"]["win"] for f in glob.glob(os.path.join(ens, "seed778", "member_*.json"))]
    if os.path.exists(p778) and mem:
        w = 100 * json.load(open(p778))["summary"]["win"]
        out["prob|none|778"] = {"win": round(w, 1), "members_mean": round(100 * sum(mem) / len(mem), 1),
                                "members_below": sum(100 * x < w for x in mem), "members": len(mem)}
    return out


def load_jsb(path):
    """(summary, finished battles by seed) of a JSBSim planner result, None when the file is missing"""
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return d["summary"], {e["seed"]: e for e in d.get("episodes", []) if e.get("finished", True)}


def outcome(e):
    """battle outcome as in tests/plan_hier_jsbsim.py compare(): win = every opponent down, loss = every own aircraft down"""
    return "win" if e["opp_dead"] == e["n_opp"] else ("loss" if e["own_dead"] == e["n_own"] else "draw")


def mcnemar(off, pl):
    """exact two-sided McNemar test of win / no win on the battles both runs finished (paired by seed)"""
    seeds = sorted(set(off) & set(pl))
    b01 = sum(outcome(off[s]) != "win" and outcome(pl[s]) == "win" for s in seeds)
    b10 = sum(outcome(off[s]) == "win" and outcome(pl[s]) != "win" for s in seeds)
    n, k = b01 + b10, min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    tab = collections.Counter(f"{outcome(off[s])}->{outcome(pl[s])}" for s in seeds)
    w0, w1 = (sum(outcome(x[s]) == "win" for s in seeds) for x in (off, pl))
    return {"paired": len(seeds), "wins_gained": b01, "wins_lost": b10, "mcnemar_p": p,
            "fisher_p": fisher_p(w0, len(seeds) - w0, w1, len(seeds) - w1), "outcomes": dict(sorted(tab.items()))}


def fisher_p(a, b, c, d):
    """exact two-sided Fisher test of the 2x2 table [[a, b], [c, d]] (rows: off / planned, columns: win / no win): the
    two runs read as independent samples (the flight dynamics are chaotic, so the pairing by battle is loose)"""
    n1, n2, k = a + b, c + d, a + c
    pr = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-7)))


def stored(tag, off):
    """off battles identical to the stored JSBSim Table I battles of the same seeds (the keys of compare() in
    tests/plan_hier_jsbsim.py). Public s1 is stored as table1_jsbsim_maspo_3v3.json, which its job does not pass as
    --compare, so this is computed here for every commander (and checked against the result file's own compare)."""
    p = os.path.join(RES, f"table1_jsbsim_{tag}_3v3.json" if tag == "maspo" else f"table1_jsbsim_x_{tag}_3v3.json")
    if not os.path.exists(p):
        return None
    ref = {e["seed"]: e for e in json.load(open(p))["episodes"]}
    keys = ("steps", "opp_dead", "opp_shot", "own_dead", "own_shot")
    both = [s for s in off if s in ref]
    same = [s for s in both if all(off[s][k] == ref[s][k] for k in keys)]
    return {"identical": len(same), "identical_with_options": sum(off[s]["options"] == ref[s]["options"] for s in same),
            "paired": len(both), "ref": os.path.relpath(p, os.path.join(ROOT, "sim2sim_jax"))}


def jrow(s, eps):
    """one JSBSim run: W/D/L %, per battle: kills (all opponents down), our shoot-downs, opponent self-crashes, own
    self-crashes, own aircraft shot down; length (commander steps), decisions changed %, JAX-vs-torch base option
    mismatches %, wall hours"""
    n = max(1, len(eps))
    m = lambda k: round(sum(e[k] for e in eps.values()) / n, 2)
    return {"win": round(100 * s["win"], 1) + 0.0, "draw": round(100 * s["draw"], 1) + 0.0,
            "loss": round(100 * s["loss"], 1) + 0.0, "kills": round(s["kills_per_ep"], 2), "shot": m("opp_shot"),
            "opp_crash": round(s["opp_crashes_per_ep"], 2), "own_crash": round(s["own_crashes_per_ep"], 2),
            "own_shot": m("own_shot"), "len": round(s["mean_len"], 0), "changed": round(100 * s["changed_share"], 1),
            "cmd_mismatch": round(100 * s.get("cmd_mismatch_share", 0.0), 3), "battles": len(eps),
            "unfinished": s.get("unfinished", 0), "platform": s.get("platform"),
            "wall_h": round(s["timing"]["wall_s"] / 3600, 2)}


def jsbsim(per):
    """the planner in JSBSim battles (tests/plan_hier_jsbsim.py), paired with the commander's own options on the same
    battles; per_commander also carries the commander's JAX row (main table, battle set 777: other battles, not paired)"""
    jax = {r["commander"]: r for r in per}
    rows, runs, pending = [], [], []
    for label, pre in commanders():
        off, pl = (load_jsb(os.path.join(PLANJ, f"{pre}_{c}_100_3v3.json")) for c in ("off", CFG))
        if not (off and pl):
            pending.append(label)
            continue
        runs += [off, pl]
        r = {"commander": label, "tag": pre, "off": jrow(*off), "plan": jrow(*pl)}
        r.update(mcnemar(off[1], pl[1]))
        st = stored(pre, off[1])
        r["stored"] = st
        own = off[0].get("compare")          # the result file's own comparison with the stored battles (when --compare)
        if own and st and (own["identical"], own["paired"]) != (st["identical"], st["paired"]):
            print(f"WARNING {label}: identical to stored {st['identical']}/{st['paired']} here, "
                  f"{own['identical']}/{own['paired']} in the off file")
        pc = pl[0].get("compare")
        if pc and st and st["identical"] == st["paired"] and abs(pc["mcnemar_exact_p"] - r["mcnemar_p"]) > 1e-12:
            print(f"WARNING {label}: McNemar p {r['mcnemar_p']:.3g} here, {pc['mcnemar_exact_p']:.3g} in the planned file")
        for side, (s, eps) in (("off", off), ("plan", pl)):
            w = sum(outcome(e) == "win" for e in eps.values()) / max(1, len(eps))
            if abs(w - s["win"]) > 1e-9:
                print(f"WARNING {label} {side}: summary win {s['win']} but {w} from the battles")
        j = jax.get(label)
        r["jax"] = ({"off": j["off"]["win"], "plan": j["plan"]["win"], "own_crash_off": j["off"]["own_crash"],
                     "own_crash_plan": j["plan"]["own_crash"], "changed": j["plan"]["changed"]} if j else None)
        rows.append(r)
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    col = lambda side, key, rs=rows: [r[side][key] for r in rs]
    diffs = [r["plan"]["win"] - r["off"]["win"] for r in rows]
    grp = {g: [r for r in rows if r["commander"].startswith(g)] for g in ("RLlib", "public")}
    st = [r["stored"] for r in rows if r["stored"]]
    jx = [r for r in rows if r["jax"]]
    main_ = {"k": len(rows), "k_total": len(commanders()), "off": mean(col("off", "win")), "plan": mean(col("plan", "win")),
             "up": sum(d > 0 for d in diffs), "down": sum(d < 0 for d in diffs), "p_sign": sign_p(diffs),
             "p_sign_min": round(2 / 2 ** len(rows), 6) if rows else None,
             "mcnemar_p_max": max((r["mcnemar_p"] for r in rows), default=None),
             "fisher_p_max": max((r["fisher_p"] for r in rows), default=None),
             "wins_gained": sum(r["wins_gained"] for r in rows), "wins_lost": sum(r["wins_lost"] for r in rows),
             "rllib_k": len(grp["RLlib"]), "rllib_off": mean(col("off", "win", grp["RLlib"])),
             "rllib_plan": mean(col("plan", "win", grp["RLlib"])), "public_k": len(grp["public"]),
             "public_off": mean(col("off", "win", grp["public"])), "public_plan": mean(col("plan", "win", grp["public"])),
             "min_plan": min((r["plan"]["win"], r["commander"]) for r in rows) if rows else None}
    for key in ("own_crash", "own_shot", "shot", "opp_crash", "kills", "len"):
        main_[f"{key}_off"], main_[f"{key}_plan"] = mean(col("off", key)), mean(col("plan", key))
    main_.update({"changed": mean(col("plan", "changed")), "wall_h": mean(col("plan", "wall_h")),
                  "wall_h_off": mean(col("off", "wall_h")),
                  "identical": sum(s["identical"] for s in st), "identical_paired": sum(s["paired"] for s in st),
                  "identical_k": len(st), "all_identical": bool(st) and all(s["identical"] == s["paired"] for s in st),
                  "jax_k": len(jx), "jax_off": mean([r["jax"]["off"] for r in jx]), "jax_plan": mean([r["jax"]["plan"] for r in jx])})
    # 11-22: every planner-off run so far (also those whose planned run is still going) against the stored battles
    offall = []
    for label, pre in commanders():
        o = load_jsb(os.path.join(PLANJ, f"{pre}_off_100_3v3.json"))
        s = stored(pre, o[1]) if o else None
        if s:
            offall.append(dict(s, commander=label))
    main_.update({"off_runs": len(offall), "off_runs_identical": sum(s["identical"] for s in offall),
                  "off_runs_paired": sum(s["paired"] for s in offall),
                  "off_runs_identical_with_options": sum(s["identical_with_options"] for s in offall),
                  "off_runs_all_identical": bool(offall) and all(s["identical"] == s["paired"] for s in offall),
                  "off_runs_waiting": [s["commander"] for s in offall if s["commander"] in pending]})
    # transfer checks recorded in the result files: the JAX commander observation of the copied JSBSim state against
    # HHMARL's own observation at every decision, and the JAX commander's greedy option against the torch commander's
    od = [s["obs_diff"] for s, _ in runs if s.get("obs_diff")]
    dec = lambda rs: sum(e["decided"] for _, eps in rs for e in eps.values())
    mis = lambda rs: sum(e["cmd_mismatch"] for _, eps in rs for e in eps.values())
    offs, plans = runs[0::2], runs[1::2]
    val = {"obs_diff_max": max((o["max"] for o in od), default=None), "obs_diff_n": sum(o["n"] for o in od),
           "obs_diff_over_1e-4": sum(o["n_over_1e-4"] for o in od),
           "off_decisions": dec(offs), "off_cmd_mismatch": mis(offs),
           "off_platforms": sorted({s.get("platform") for s, _ in offs}),
           "plan_decisions": dec(plans), "plan_cmd_mismatch": mis(plans),
           "plan_cmd_mismatch_battles": sum(e["cmd_mismatch"] > 0 for _, eps in plans for e in eps.values()),
           "plan_platforms": sorted({s.get("platform") for s, _ in plans})}
    chk = load_jsb(os.path.join(PLANJ, "tests", "base_maspo_rllib_s3_30M_off_300_3v3_cpu_all.json"))
    if chk:                               # the RLlib s3 reproduction check before the batch: 300 battles, plan off, CPU
        c = chk[0].get("compare") or {}
        val["check_rllib_s3_300"] = {"battles": len(chk[1]), "decisions": dec([chk]), "cmd_mismatch": mis([chk]),
                                     "identical": c.get("identical"), "identical_with_options": c.get("identical_with_options"),
                                     "paired": c.get("paired")}
    return {"config": CFG, "battles": "Table I 3v3, battles 100000-100099 (HHMARL seeds)", "main": main_,
            "pending": pending, "per_commander": rows, "validation": val}


def main():
    per, diffs = [], []
    for label, pre in commanders():
        off, pl = pair(pre, "none")
        if off and pl:
            r = {"commander": label, "off": row(off), "plan": row(pl)}
            per.append(r)
            diffs.append(r["plan"]["win"] - r["off"]["win"])
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    grp = lambda key, side: [r[side]["win"] for r in per if r["commander"].startswith(key)]
    main_ = {"k": len(per), "off": mean([r["off"]["win"] for r in per]), "plan": mean([r["plan"]["win"] for r in per]),
             "up": sum(d > 0 for d in diffs), "p_sign": sign_p(diffs),
             "rllib_off": mean(grp("RLlib", "off")), "rllib_plan": mean(grp("RLlib", "plan")),
             "public_off": mean(grp("public", "off")), "public_plan": mean(grp("public", "plan")),
             "min_plan": min((r["plan"]["win"], r["commander"]) for r in per) if per else None,
             "kills_off": mean([r["off"]["kills"] for r in per]), "kills_plan": mean([r["plan"]["kills"] for r in per]),
             "opp_crash_off": mean([r["off"]["opp_crash"] for r in per]),
             "opp_crash_plan": mean([r["plan"]["opp_crash"] for r in per]),
             "changed": mean([r["plan"]["changed"] for r in per if r["plan"]["changed"] is not None]),
             "wall_h": mean([r["plan"]["wall_h"] for r in per])}

    checks = []
    def add(name, what, off, pl):
        if off and pl:
            checks.append({"check": name, "what": what, "off": row(off), "plan": row(pl)})
    for label, pre in commanders():
        add("rule opponent", label, *pair(pre, "condopp"))
    for label, pre in commanders():
        add("battle set 778", label, *pair(pre, "seed778"))
    s3 = "base_maspo_rllib_s3_30M"
    off3 = pair(s3, "none")[0]
    add("wrong hit probability (0.5, true 0.8)", "RLlib s3", off3, load(f"{s3}_none_{CFG}_hit05_100_3v3.json"))
    add("wrong opponent skills (JSBSim-trained)", "RLlib s3", off3, load(f"{s3}_none_{CFG}_oppcpu_100_3v3.json"))
    add("unlimited ammo", "RLlib s3", *pair(s3, "ammo1000"))
    add("safe skills + shield + geofence", "RLlib s3", *pair(s3, "safe_shield_geo"))
    add("MA-PPO commander", "MA-PPO RLlib s4", *pair("base_mappo_rllib_s4_30M", "none"))
    rule = [c for c in checks if c["check"] == "rule opponent"]
    rule_sum = {"k": len(rule), "off": mean([c["off"]["win"] for c in rule]),
                "plan": mean([c["plan"]["win"] for c in rule]),
                "up": sum(c["plan"]["win"] > c["off"]["win"] for c in rule)}
    pending = [label for label, pre in commanders() if os.path.exists(os.path.join(PLAN, f"{pre}_condopp_off_100_3v3.json"))
               and not os.path.exists(os.path.join(PLAN, f"{pre}_condopp_{CFG}_100_3v3.json"))]
    out = {"config": CFG, "main": main_, "rule_opponent": rule_sum, "rule_pending": pending,
           "per_commander": per, "checks": checks, "ensemble": ensemble(), "jsbsim": jsbsim(per)}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)

    print(f"== planner {CFG}: {main_['k']} MA-SPO commanders, Table I 3v3, 100 battles each")
    print(f"   win {main_['off']} -> {main_['plan']}  ({main_['up']}/{main_['k']} up, sign p {main_['p_sign']:.1e})")
    print(f"   RLlib {main_['rllib_off']} -> {main_['rllib_plan']}   public {main_['public_off']} -> {main_['public_plan']}"
          f"   lowest with planning {main_['min_plan']}")
    print(f"   kills {main_['kills_off']} -> {main_['kills_plan']}   opp crashes {main_['opp_crash_off']} -> "
          f"{main_['opp_crash_plan']}   decisions changed {main_['changed']}%   {main_['wall_h']} h per 100 battles")
    for r in per:
        print(f"   {r['commander']:10s} {r['off']['win']:5.1f} -> {r['plan']['win']:5.1f}")
    print(f"== rule opponent: {rule_sum}  pending {pending}")
    for c in checks:
        print(f"   {c['check']:40s} {c['what']:16s} {c['off']['win']:5.1f} -> {c['plan']['win']:5.1f}")
    J = out["jsbsim"]
    jm = J["main"]
    print(f"== JSBSim check {CFG}: {jm['k']}/{jm['k_total']} commanders, Table I 3v3 battles 100000-100099 (same 100 per run)")
    if jm["k"]:
        print(f"   win {jm['off']} -> {jm['plan']}  ({jm['up']}/{jm['k']} up, commander sign p {jm['p_sign']:.3g}, smallest "
              f"possible {jm['p_sign_min']:.3g}; McNemar p max {jm['mcnemar_p_max']:.2g})   JAX same commanders "
              f"{jm['jax_off']} -> {jm['jax_plan']}")
        print(f"   own crash {jm['own_crash_off']} -> {jm['own_crash_plan']}   shoot-downs {jm['shot_off']} -> {jm['shot_plan']}"
              f"   opp crashes {jm['opp_crash_off']} -> {jm['opp_crash_plan']}   changed {jm['changed']}%   "
              f"{jm['wall_h']} h per 100 planned battles; off identical to stored {jm['identical']}/{jm['identical_paired']}")
    for r in J["per_commander"]:
        o, p, s, j = r["off"], r["plan"], r["stored"], r["jax"]
        print(f"   {r['commander']:10s} {o['win']:5.1f}/{o['draw']:4.1f}/{o['loss']:4.1f} -> {p['win']:5.1f}/{p['draw']:4.1f}/"
              f"{p['loss']:4.1f}  own crash {o['own_crash']:.2f} -> {p['own_crash']:.2f}  shot {o['shot']:.2f} -> {p['shot']:.2f}"
              f"  opp crash {o['opp_crash']:.2f} -> {p['opp_crash']:.2f}  changed {p['changed']}%  +{r['wins_gained']}/"
              f"-{r['wins_lost']} McNemar p {r['mcnemar_p']:.2g} Fisher p {r['fisher_p']:.2g}  stored "
              + (f"{s['identical']}/{s['paired']}" if s else "n/a")
              + (f"  JAX {j['off']:.0f} -> {j['plan']:.0f}" if j else ""))
    print(f"   pending: {', '.join(J['pending']) or 'none'}")
    if jm.get("off_runs"):
        print(f"   planner-off runs so far: {jm['off_runs']}, identical to the stored battles {jm['off_runs_identical']}/"
              f"{jm['off_runs_paired']} (with the same options {jm['off_runs_identical_with_options']}); waiting for the "
              f"planned run: {', '.join(jm['off_runs_waiting']) or 'none'}")
    print(f"   validation: {J['validation']}")


if __name__ == "__main__":
    main()
