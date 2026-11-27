"""Export finished JAX commanders that have no HHMARL export yet into sim2sim_jax/hh_runs_v4_replay/ (a runs dir of its
own, which the batch JSBSim jobs never read) for the seed dashboard's battle replays, and write
hh_runs_v4_replay/replay_conditions.json: per dashboard tag, how make_seed_replays.py renders it under the commander's
own evaluation conditions (skill library, shield, flat mode) and a note saying which.

Commanders: records of report_v4/seed_dashboard/data.json that finished training (st done / stopped), have a snapshot
runs_hier_v4x/<tag> and no export in hh_runs_v4 / hh_runs_v4safe (export_commander, as tests/job_jsbsim_verify.sh), and
flat policies already exported as hh_runs_v4/flat_<tag> (FC-SPO: watch_ext.py's flat mode). A commander whose training
setting has no faithful HHMARL counterpart is listed as skipped with the reason. Existing exports are kept.
usage (from sim2sim_jax): CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python \
    ../report_v4/seed_replays/export_replay_commanders.py [TAG ...]
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
JX = os.path.join(BASE, "sim2sim_jax")
OUT = os.path.join(JX, "hh_runs_v4_replay")
SNAP = os.path.join(JX, "runs_hier_v4x")
DASH = os.path.join(BASE, "report_v4", "seed_dashboard", "data.json")
SKILL_DIRS = [f"{t}_L4_{m}" for t in ("cannon", "escape", "track") for m in ("f16", "A4")]
# JAX skill library of a run -> HHMARL runs dir holding its export (both teams fly it, as in the run's Table I)
SKILLS = {"runs_v4": OUT, "runs_v4safe_attack": os.path.join(JX, "hh_runs_v4safe")}
JSB_ALIAS = {"x6_ftA30_35M": "x6_35M", "x8_ftA30_s2_35M": "x8_35M", "x10_ftA30_s3_35M": "x10_35M",
             "v1_ftA30_mixed_35M": "v1_35M", "v1_ftA30_mixed_s2_35M": "v1_s2_35M", "v1_ftA30_mixed_s3_35M": "v1_s3_35M",
             "x7_ftMARS30_35M": "x7_35M", "x13_ftMARS30_s2_35M": "x13_35M", "x14_ftMARS30_s3_35M": "x14_35M"}
FLAT_ARGS = ["--template", "flat_spec", "--horizon", "10000"]


def exported(tag):
    return any(os.path.isfile(os.path.join(JX, d, f"hier_{t}", "checkpoint.pt"))
               for d in ("hh_runs_v4", "hh_runs_v4safe") for t in (tag, JSB_ALIAS.get(tag, tag)))


def candidates():
    return [r["tag"] for r in json.load(open(DASH, encoding="utf-8"))
            if r.get("kind") == "cmd" and r.get("st") in ("done", "stopped") and not exported(r["tag"])]


def conditions(tag):
    """(entry, None) for a renderable commander, (None, reason) otherwise."""
    flat = os.path.join(JX, "hh_runs_v4", f"flat_{tag}")
    if os.path.isfile(os.path.join(flat, "checkpoint.pt")):
        return {"mode": "flat", "policy_dir": flat, "runs_dir": os.path.join(JX, "hh_runs_v4"), "watch_args": FLAT_ARGS,
                "ll_per_step": 1, "source": flat,
                "conditions": "flat FC policy (no commander; one action every 0.1 s) in the flat Table I battle "
                              "(flat_spec, 10,000 steps max, aggressive scripted red commanders), as its JSBSim Table I; "
                              "existing export hh_runs_v4/flat_" + tag}, None
    src = os.path.join(SNAP, tag)
    try:
        cfg = json.load(open(os.path.join(src, "config.json")))
        meta = json.load(open(os.path.join(src, "meta.json")))
    except (OSError, ValueError):
        return None, f"no finished snapshot runs_hier_v4x/{tag} (config.json / meta.json)"
    for f in ("commander_f16.npz", "commander_A4.npz", "critic.npz"):
        if not os.path.isfile(os.path.join(src, f)):
            return None, f"snapshot runs_hier_v4x/{tag} has no {f}"
    if cfg.get("flat"):
        return None, "flat policy without an HHMARL export"
    if meta.get("task", "hier_spec") != "hier_spec":
        return None, f"task {meta.get('task')} is not the hier_spec commander"
    bad = [k for k in ("skill_sampling", "opp_skills", "throttle_max", "gate_km", "threat_defend", "geofence")
           if cfg.get(k) not in (None, False)]
    if bad:
        return None, "training setting without an HHMARL counterpart in watch_ext.py: " + ", ".join(bad)
    skills = meta.get("skills") or cfg.get("skills")
    if skills not in SKILLS:
        return None, f"skill library {skills} has no HHMARL export"
    notes, args = [], []
    if skills == "runs_v4safe_attack":
        notes.append("both teams fly the safe skills (hh_runs_v4safe = runs_v4safe_attack), as in its Table I")
    else:
        notes.append("v4 skills (runs_v4) for both teams")
    if cfg.get("shield") == "own":
        t, m = float(cfg.get("shield_t") or 6.0), float(cfg.get("shield_margin") or 300.0)
        args += ["--shield", "own", "--shield_t", f"{t:g}", "--shield_margin", f"{m:g}"]
        notes.append(f"shield on for the commander's team (look-ahead {t:g} s, margin {m:g} m), as trained and as in "
                     "its reference Table I")
    elif cfg.get("shield"):
        return None, f"shield {cfg['shield']} has no HHMARL counterpart"
    if cfg.get("obs_aug"):
        notes.append("situation token (watch_ext patch)")
    if cfg.get("target_select"):
        notes.append("target selection (watch_ext patch)")
    if cfg.get("num_missiles"):
        notes.append(f"trained with {cfg['num_missiles']} bursts per aircraft; rendered in the standard 10-burst Table I "
                     "battle (the dashboard card's ammo10 evaluation)")
    if cfg.get("ammo_choices"):
        notes.append(f"trained with burst limits drawn from {cfg['ammo_choices']}; standard 10-burst Table I battle")
    if tag.startswith("ext_pool"):
        notes.append(f"training stopped at {meta['step'] / 1e6:.1f}M steps (snapshot {tag})")
    return {"mode": "hier", "policy_dir": os.path.join(OUT, f"hier_{tag}"), "runs_dir": SKILLS[skills],
            "watch_args": args, "ll_per_step": 15, "source": src, "conditions": "; ".join(notes)}, None


def main():
    sys.path.insert(0, JX)
    os.makedirs(OUT, exist_ok=True)
    for d in SKILL_DIRS:                                  # the standard v4 skills, as exported in hh_runs_v4
        if not os.path.lexists(os.path.join(OUT, d)):
            os.symlink(os.path.join(JX, "hh_runs_v4", d), os.path.join(OUT, d))
    path = os.path.join(OUT, "replay_conditions.json")
    table = json.load(open(path)) if os.path.exists(path) else {}
    table.setdefault("skipped", {})
    tags = sys.argv[1:] or candidates()
    for tag in tags:
        entry, why = conditions(tag)
        if entry is None:
            table["skipped"][tag] = why
            print(f"skip {tag}: {why}", flush=True)
            continue
        table["skipped"].pop(tag, None)
        if entry["mode"] == "hier" and not os.path.isfile(os.path.join(entry["policy_dir"], "checkpoint.pt")):
            from s2s.train_hier import export_commander
            export_commander(entry["source"], OUT, f"hier_{tag}")
            entry["exported"] = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"exported {tag} -> {entry['policy_dir']}", flush=True)
        else:
            entry["exported"] = (table.get(tag) or {}).get("exported", "existing")
        table[tag] = entry
    tmp = path + ".tmp"
    json.dump(table, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(f"{len(table) - 1} commanders in {path}, {len(table['skipped'])} skipped", flush=True)


if __name__ == "__main__":
    main()
