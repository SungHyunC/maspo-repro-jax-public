"""Stage-1 crash and leader experiments (tests/job_shield_eval.sh): per commander and battle size, each condition's
win / draw / loss and self-crashes against the paired 'none' run (same episodes), and the averages over commanders.
usage: python3 report_v4/shield_summary.py [--json report_v4/shield_summary.json]"""
import argparse
import glob
import json
import os
import statistics as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(BASE, "sim2sim_jax", "results_v4", "shield")
CONDS = ("none", "shield_own", "shield_both", "gate4", "gate8", "condopp", "shield_own_gate4")
LAB = {"none": "no change", "shield_own": "shield, our team", "shield_both": "shield, both teams",
       "gate4": "attack gate 4 km", "gate8": "attack gate 8 km", "condopp": "conditional opponent",
       "shield_own_gate4": "shield (ours) + gate 4 km", "safe_both": "safe skills, both teams",
       "safe_own": "safe skills, our team only", "rule_own": "rule commander (ours)",
       "rule_both": "rule commander, both teams", "rule_own_shield": "rule commander + shield (ours)"}


def load(cond, tag, n):
    p = os.path.join(R, f"{cond}_{tag}_{n}v{n}.json")
    return json.load(open(p))["summary"] if os.path.exists(p) else None


def row(s):
    return {"win": round(100 * s["win"], 1), "draw": round(100 * s["draw"], 1), "loss": round(100 * s["loss"], 1),
            "own_crash": round(s["own_crashes_per_ep"], 2), "opp_crash": round(s["opp_crashes_per_ep"], 2),
            "shield_s_own": s.get("shield_s_own"), "attack": round(100 * s["option_freq"]["attack"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(BASE, "report_v4", "shield_summary.json"))
    a = ap.parse_args()
    files = glob.glob(os.path.join(R, "*.json"))
    tags = sorted({os.path.basename(f).rsplit("_", 1)[0].split("_", 1)[1] for f in files if not os.path.basename(f).startswith(("safe_", "rule_"))})
    out = {"commanders": {}, "mean": {}, "safe": {}, "rule": {}}
    for n in (3, 10):
        for cond in CONDS:
            rows = []
            for tag in sorted({t for t in tags if t.startswith("base_")}):
                s0, s1 = load("none", tag, n), load(cond, tag, n)
                if not (s0 and s1):
                    continue
                r0, r1 = row(s0), row(s1)
                out["commanders"].setdefault(f"{tag}|{n}", {})[cond] = r1
                rows.append({k: (r1[k] - r0[k]) for k in ("win", "loss", "own_crash", "opp_crash")})
            if rows:
                out["mean"][f"{cond}|{n}"] = {k: round(st.mean(r[k] for r in rows), 2) for k in rows[0]} | {"k": len(rows)}
        for i in (1, 2, 3):
            tag = f"safe_maspo_s{i}_30M"
            b, o = load("safe_both", tag, n), load("safe_own", tag, n)
            if b and o:
                out["safe"][f"{tag}|{n}"] = {"both": row(b), "own": row(o)}
        for cond in ("rule_own", "rule_both", "rule_own_shield"):
            s = load(cond, "rule", n)
            if s:
                out["rule"][f"{cond}|{n}"] = row(s)
    json.dump(out, open(a.json, "w"), indent=1)
    for n in (3, 10):
        print(f"== {n}v{n}: change against the paired 'none' run, mean over commanders (pp; crashes per battle)")
        for cond in CONDS[1:]:
            m = out["mean"].get(f"{cond}|{n}")
            if m:
                print(f"  {LAB[cond]:28s} win {m['win']:+6.1f}  loss {m['loss']:+6.1f}  own crash {m['own_crash']:+5.2f}  "
                      f"opp crash {m['opp_crash']:+5.2f}  (k={m['k']})")
        for k, v in out["safe"].items():
            if k.endswith(f"|{n}"):
                print(f"  {k.split('|')[0]:22s} safe both {v['both']['win']:5.1f}% (crash {v['both']['own_crash']:.2f})  "
                      f"safe ours only {v['own']['win']:5.1f}% (crash {v['own']['own_crash']:.2f}, opp {v['own']['opp_crash']:.2f})")
        for k, v in out["rule"].items():
            if k.endswith(f"|{n}"):
                print(f"  {LAB[k.split('|')[0]]:28s} {v['win']:.1f}/{v['draw']:.1f}/{v['loss']:.1f}  own crash {v['own_crash']:.2f}")


if __name__ == "__main__":
    main()
