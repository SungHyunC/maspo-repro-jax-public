"""Read the dashboard summaries and source evidence bundled alongside this module."""
from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics as st
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
RDATA = os.path.join(HERE, "data")
EVID = os.path.join(RDATA, "evidence")
# Equivalence margin for the paired JAX/JSBSim evaluation (post hoc smallest effect of interest, ±1 pp).
EQUIVALENCE_MARGIN_PP = 1.0

SIZES = (3, 5, 10)
SIZE_LABEL = {3: "3대3", 5: "5대5", 10: "10대10"}


class Data:
    def __init__(self):
        self.missing: list[tuple[str, str]] = []
        self.used: dict[str, str] = {}
        self.forced = os.environ.get("MASPO_DATA_DIR")
        self._cache = {}

    # ------------------------------------------------------------------ file access
    def path(self, name: str) -> str:
        folder = self.forced or RDATA
        candidate = os.path.join(folder, name)
        if self.forced and not os.path.isfile(candidate):
            candidate = os.path.join(RDATA, name)
        if os.path.isfile(candidate):
            self.used[name] = candidate
        return candidate

    def j(self, name: str):
        if name not in self._cache:
            p = self.path(name)
            try:
                with open(p, encoding="utf-8") as f:
                    self._cache[name] = json.load(f)
            except (OSError, ValueError):
                self.miss(name, p)
                self._cache[name] = {}
        return self._cache[name]

    def rows(self, name: str) -> list[dict]:
        key = "csv:" + name
        if key not in self._cache:
            p = self.path(name)
            try:
                with open(p, encoding="utf-8-sig", newline="") as f:
                    self._cache[key] = list(csv.DictReader(f))
            except OSError:
                self.miss(name, p)
                self._cache[key] = []
        return self._cache[key]

    def miss(self, what: str, where: str):
        if (what, where) not in self.missing:
            self.missing.append((what, where))

    def get(self, name: str, *keys, default=None):
        o = self.j(name)
        for k in keys:
            if isinstance(o, dict) and k in o:
                o = o[k]
            elif isinstance(o, list) and isinstance(k, int) and -len(o) <= k < len(o):
                o = o[k]
            else:
                self.miss(f"{name} › {'.'.join(map(str, keys))}", self.path(name))
                return default
        return o

    def num(self, key: str, default=None):
        """Value of a verified number in numbers.json (347 numbers with sources)."""
        d = self.j("numbers.json")
        if key in d and isinstance(d[key], dict) and "value" in d[key]:
            return d[key]["value"]
        self.miss(f"numbers.json › {key}", self.path("numbers.json"))
        return default

    def num_src(self, key: str) -> str:
        d = self.j("numbers.json").get(key, {})
        return d.get("src", "")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def write_missing(self, path: str):
        lines = ["# MISSING — 대시보드에서 '데이터 없음'으로 표시된 항목", "",
                 "대시보드(`R/dashboard`)가 찾지 못한 값입니다. 서버에서 받아 오면 data_loader.py가 자동으로 읽습니다.", ""]
        if not self.missing:
            lines.append("현재 빠진 항목이 없습니다. 모든 화면의 숫자는 아래 파일에서 읽었습니다.")
        else:
            lines.append("| 항목 | 찾은 위치 |")
            lines.append("|-|-|")
            for what, where in self.missing:
                lines.append(f"| {what} | `{where}` |")
        lines += ["", "## 읽은 파일", ""]
        for k, v in sorted(self.used.items()):
            lines.append(f"- `{k}` ← `{os.path.relpath(v, HERE)}`")
        rep = os.path.join(R, "replays", "data")
        try:
            n_rep = len([f for f in os.listdir(rep) if f.endswith(".json") and f != "index.json"])
        except OSError:
            n_rep = 0
        lines += ["", f"- 동등성 원자료: `{os.path.relpath(EVID, HERE)}`", f"- 감사 표(N1–N13): `data/audit_rows.json`",
                  f"- 3D 리플레이: `{os.path.relpath(rep, HERE)}` (전투 파일 {n_rep}개" + ("" if n_rep else ", 없음 → 합성 궤적으로 표시") + ")", ""]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))

    # ================================================================== page builders
    # ------------------------------------------------------------------ Table I
    def table1_points(self) -> list[dict]:
        out = []
        for r in self.rows("table1_points.csv"):
            out.append({
                "algo": r["algo"], "family": r["family"], "seed": int(r["seed"]),
                "size": int(r["size"].split("v")[0]), "sim": r["sim"],
                "win": float(r["win_pct"]), "draw": float(r["draw_pct"]), "loss": float(r["loss_pct"]),
                "battles": int(r["battles"]), "orig16": r["in_orig16"] == "1",
                "self_crash": self.f(r["own_self_crash_per_battle"]),
                "shot_down": self.f(r["own_shot_down_per_battle"]),
                "file": r["file"],
            })
        return out

    def paper_table1(self):
        p = {}
        for algo, key in (("MA-SPO", "spo"), ("MA-PPO", "ppo"), ("FC-SPO", "fcspo")):
            p[algo] = {n: self.num(f"A.paper.{key}.win.{n}v{n}") for n in SIZES}
            p[algo + "_wdl"] = {n: self.num(f"A.paper.{key}.wdl.{n}v{n}") for n in SIZES}
        return p

    def table1(self):
        pts = self.table1_points()
        summ = {}
        for algo, key in (("MA-SPO", "spo"), ("MA-PPO", "ppo")):
            for sim in ("jax", "jsbsim"):
                for n in SIZES:
                    summ[(algo, sim, n)] = self.num(f"D.t1.all.{key}.{sim}.{n}v{n}")
        diff = {(sim, n): self.num(f"D.spo_minus_ppo.all.{sim}.{n}v{n}") for sim in ("jax", "jsbsim") for n in SIZES}
        fc = {}
        for sim in ("jax", "jsbsim"):
            for n in SIZES:
                v = self.num(f"D.fcspo.{sim}.{n}v{n}")
                fc[(sim, n)] = [float(x) for x in v.split("/")] if isinstance(v, str) else None
        return {"points": pts, "paper": self.paper_table1(), "summary": summ, "diff": diff, "fc": fc,
                "battles": {"jax": self.num("D.battles.jax"), "jsbsim": self.num("D.battles.jsbsim")},
                "src": ["table1_points.csv (지휘관별 승/무/패)",
                        "numbers.json › A.paper.*.win (논문 Table I), D.t1.all.*, D.spo_minus_ppo.all.*, D.fcspo.*"]}

    # ------------------------------------------------------------------ overview
    def overview(self):
        t = self.table1()
        n = self.num
        return {
            "paper_spo": [t["paper"]["MA-SPO"][k] for k in SIZES],
            "spo_jsb": [(t["summary"][("MA-SPO", "jsbsim", k)] or {}).get("mean") for k in SIZES],
            "ppo_jsb": [(t["summary"][("MA-PPO", "jsbsim", k)] or {}).get("mean") for k in SIZES],
            "gap_jsb": [(t["diff"][("jsbsim", k)] or {}).get("diff") for k in SIZES],
            "gap_p": [(t["diff"][("jsbsim", k)] or {}).get("p_perm") for k in SIZES],
            "seed_range_3": [(t["summary"][("MA-SPO", "jsbsim", 3)] or {}).get("min"),
                             (t["summary"][("MA-SPO", "jsbsim", 3)] or {}).get("max")],
            "sim_pairs": n("C.sim2sim.all.pairs"), "sim_mean": n("C.sim2sim.all.mean_diff_pp"),
            "sim_tost": EQUIVALENCE_MARGIN_PP, "sim_ci95": n("C.sim2sim.all.ci95_pp"),
            "cpu_days": n("B.cpu.cmd_v4.days_30M"), "gpu_h": n("B.gpu.cmd_x.1g.hours_30M"),
            "speedup": n("B.speedup.cmd_1g_vs_cpu"),
            "battles": self.get("final.json", "scale", "eval_episodes"),
            "runs": self.get("final.json", "scale", "commander_runs"),
            "planner_jsb": n("F.jsbsim.win"), "devices_jsb": n("F.devices.jsbsim.all3"),
            "fc_jsb": [t["fc"][("jsbsim", k)] for k in SIZES],
            "n_seeds": (t["summary"][("MA-SPO", "jsbsim", 3)] or {}).get("n"),
            "src": ["numbers.json › D.t1.all.*.jsbsim, D.spo_minus_ppo.all.jsbsim, C.sim2sim.all.*, B.*, F.jsbsim.win, "
                    "F.devices.jsbsim.all3", "final.json › scale"],
        }

    # ------------------------------------------------------------------ simulator equivalence
    def divergence(self, ac: str):
        """Per-frame separation (ft) JAX vs JSBSim and JSBSim vs JSBSim(+1e-9 ft/s), 6 initial conditions x 60 s."""
        key = "div:" + ac
        if key in self._cache:
            return self._cache[key]
        p = os.path.join(EVID, f"divergence_{ac}.npz")
        res = None
        try:
            import numpy as np
            z = np.load(p)
            dt = float(z["dt"])
            res = {"dt": dt, "jax": z["jax"], "jsb2": z["jsb2"], "alt": z["alt"],
                   "t": (np.arange(z["jax"].shape[1]) + 1) * dt}
            txt = os.path.join(EVID, f"divergence_{ac}.txt")
            ics = []
            with open(txt, encoding="utf-8") as fh:
                for ln in fh:
                    m = re.search(r"IC (\d+): altitude\s+-\d+-\s+(\d+) ft \| JAX vs JSBSim\s+(\S+)\s+(\S+)\s+(\S+) \| "
                                  r"JSBSim\(\+1e-9 ft/s\) vs JSBSim\s+(\S+)\s+(\S+)\s+(\S+)", ln)
                    if m:
                        g = m.groups()
                        ics.append({"ic": int(g[0]), "alt_ft": int(g[1]),
                                    "jax_1ft": self.f(g[2]), "jsb_1ft": self.f(g[5])})
            res["ics"] = ics
        except Exception:  # noqa: BLE001 — missing optional evidence
            self.miss(f"divergence_{ac}.npz (발산 곡선)", p)
        self._cache[key] = res
        return res

    def lockstep_configs(self):
        out = []
        for task in ("cannon", "track", "escape"):
            for lv in (1, 2, 3, 4):
                for ac in ("f16", "A4"):
                    p = os.path.join(EVID, f"env_{task}_L{lv}_{ac}.txt")
                    try:
                        with open(p, encoding="utf-8") as fh:
                            txt = fh.read()
                    except OSError:
                        self.miss(f"lock-step {task} L{lv} {ac}", p)
                        continue
                    m = re.search(r"paper4 \w+ L\d \w+: (\d+) steps, worst obs diff (\S+), worst reward diff (\S+), "
                                  r"mismatched steps (\d+)", txt)
                    ends = re.findall(r"hh term/trunc/oppkill/killed/crashed=(\([^)]*\))\s+jax=(\([^)]*\))", txt)
                    if m:
                        out.append({"task": task, "level": lv, "ac": ac, "steps": int(m.group(1)),
                                    "obs": float(m.group(2)), "rew": float(m.group(3)),
                                    "mismatch": int(m.group(4)), "episodes": len(ends),
                                    "same_end": sum(1 for a, b in ends if a == b)})
        return out

    def trainer_parity(self):
        out = {}
        for name in ("commander", "skill"):
            p = os.path.join(EVID, f"trainer_{name}.txt")
            secs = []
            try:
                with open(p, encoding="utf-8") as fh:
                    cur = None
                    for ln in fh:
                        if ln.startswith("== "):
                            cur = {"title": ln[3:].split(":")[0].strip(), "rows": []}
                            secs.append(cur)
                        else:
                            m = re.match(r"\s+(.+?)\s+max \|diff\| (\S+)", ln)
                            if m and cur is not None:
                                cur["rows"].append((m.group(1).strip(), float(m.group(2))))
                        if ln.startswith("PASS"):
                            out[name + "_verdict"] = ln.strip()
            except OSError:
                self.miss(f"trainer_{name}.txt (업데이트 동등성)", p)
            out[name] = secs
        return out

    def commander_env_parity(self):
        return self.num("C.lockstep.commander_env")

    @staticmethod
    def zstats_rows(rows):
        """Same computation as report_v4/evidence_analysis.py zstats (Agresti–Caffo SE, JSBSim − JAX)."""
        d, z = [], []
        for pa, na, pb, nb in rows:
            qa, qb = (pa * na + 1) / (na + 2), (pb * nb + 1) / (nb + 2)
            se = math.sqrt(qa * (1 - qa) / (na + 2) + qb * (1 - qb) / (nb + 2))
            d.append(100 * (pb - pa))
            z.append((pb - pa) / se)
        return d, z

    def sim_equiv(self):
        ev = self.j("evidence.json")
        pairs = []
        for row in ev.get("commander_pairs", []):
            tag, trained, size, wj, wb, nj, nb = row
            pairs.append({"tag": tag, "trained": trained, "size": int(size), "jax": float(wj), "jsb": float(wb),
                          "nj": int(nj), "nb": int(nb)})
        d, z = self.zstats_rows([(p["jax"] / 100, p["nj"], p["jsb"] / 100, p["nb"]) for p in pairs])
        for p, di, zi in zip(pairs, d, z):
            p["diff"] = di
            p["z"] = zi
        check = None
        if z:
            check = {"z_mean": st.mean(z), "z_sd": st.stdev(z), "chi2": sum(x * x for x in z), "n": len(z)}
        return {
            "fdm": {"short_runs": self.num("C.fdm.short_runs"), "variables": self.num("C.fdm.variables"),
                    "max_alt_err_ft": self.num("C.fdm.max_alt_err_ft"), "by_var": self.num("C.fdm.max_err_by_var"),
                    "divergence": self.num("C.fdm.divergence"), "long": self.num("C.fdm.long_runs")},
            "div": {ac: self.divergence(ac) for ac in ("f16", "A4")},
            "lock": {"episodes": self.num("C.lockstep.episodes"), "identical": self.num("C.lockstep.identical_endings"),
                     "steps": self.num("C.lockstep.steps"), "mismatched": self.num("C.lockstep.mismatched_steps"),
                     "worst": self.num("C.lockstep.worst_obs_diff"), "commander": self.num("C.lockstep.commander_env"),
                     "configs": self.lockstep_configs()},
            "trainer": self.trainer_parity(),
            "stats": ev.get("commanders"), "by_size": ev.get("commanders_by_size"),
            "stats_draw": ev.get("commanders_draw"), "stats_loss": ev.get("commanders_loss"),
            "pairs": pairs, "zcheck": check,
            "training": ev.get("training_equivalence"),
            "src": ["evidence.json › commanders, commander_pairs (435쌍), training_equivalence",
                    "numbers.json › C.fdm.*, C.lockstep.*, C.sim2sim.all.*",
                    "ORIG/09 sim2sim_jax/results_evidence › divergence_*.npz, env_*.txt, trainer_*.txt"],
        }

    # ------------------------------------------------------------------ speed and cost
    def speed(self):
        n = self.num
        return {
            "cpu_sps": n("B.cpu.cmd_v4.steps_per_s"), "cpu_h30": n("B.cpu.cmd_v4.hours_30M"),
            "cpu_days": n("B.cpu.cmd_v4.days_30M"), "cpu_h2": n("B.cpu.cmd_v4.hours_2M"),
            "gpu_x": {k: n(f"B.gpu.cmd_x.{k}.steps_per_s") for k in ("1g", "2g", "3g", "rtx")},
            "gpu_rl": {k: n(f"B.gpu.cmd_rl.{k}.steps_per_s") for k in ("1g", "2g", "3g", "rtx")},
            "gpu_h30": n("B.gpu.cmd_x.1g.hours_30M"), "gpu_rl_h30": n("B.gpu.cmd_rl.1g.hours_30M"),
            "speedup": n("B.speedup.cmd_1g_vs_cpu"), "speedup_rl": n("B.speedup.cmd_1g_rl_vs_cpu"),
            "paper_vs": n("B.paper_vs_public_cpu"),
            "skill_cpu_h": n("B.cpu.skill_v4.hours_per_level"),
            "skill_gpu_a4": n("B.gpu.skill.1g.A4.min_per_level"), "skill_gpu_f16": n("B.gpu.skill.1g.f16.min_per_level"),
            "skill_speedup": n("B.speedup.skill_1g_vs_cpu"),
            "eval_jax": n("B.eval.jax_s_per_battle_3v3"), "eval_jsb": n("B.eval.jsbsim_s_per_battle_3v3"),
            "eval_speedup": n("B.eval.speedup_3v3"),
            "train_total": n("B.gpu.train_hours.total"), "train_v4_skill": n("B.gpu.train_hours.v4_skill"),
            "train_v4_cmd": n("B.gpu.train_hours.v4_cmd"), "train_v3_skill": n("B.gpu.train_hours.v3_skill"),
            "train_v3_cmd": n("B.gpu.train_hours.v3_cmd"), "by_device": n("B.gpu.cmd_stage_hours.by_device"),
            "eval_h": n("B.gpu.eval_hours_jax_approx"), "total_h": n("B.gpu.hours_total_approx"),
            "paper_quote": n("A.paper.quote.training_time"),
            "battles": self.get("final.json", "scale", "eval_episodes"),
            "runs": self.get("final.json", "scale", "commander_runs"),
            "src": ["numbers.json › B.cpu.*, B.gpu.*, B.speedup.*, B.eval.*, B.paper_vs_public_cpu", "final.json › scale"],
        }

    # ------------------------------------------------------------------ what drives differences
    def drivers(self):
        fam = self.get("final.json", "fam", default={})
        curves = self.get("final.json", "curves", default={})
        pts = self.table1_points()
        # update style vs number of seeds
        style = []
        hh, rl = fam.get("HH", {}), fam.get("RL", {})
        try:
            for sim in ("jax", "jsbsim"):
                style.append({"sim": sim, "label": "시드 1개씩 (s1 대 s1)", "n": [1, 1],
                              "diff": round(rl[sim]["3"][0][0] - hh[sim]["3"][0][0], 1), "p": None,
                              "src": f"final.json › fam.RL/HH.{sim}.3[0] (차이 계산)"})
                v5 = self.get("final.json", "cmp_rl_hh5", sim, "3")
                style.append({"sim": sim, "label": "5개 대 5개", "n": v5["n"], "diff": v5["diff"], "p": v5["p"],
                              "src": "final.json › cmp_rl_hh5"})
                v8 = self.num(f"D.rllib_minus_public.spo.orig16.{sim}.3v3")
                style.append({"sim": sim, "label": "8개 대 8개", "n": v8["n"], "diff": v8["diff"], "p": v8["p_perm"],
                              "src": "numbers.json › D.rllib_minus_public.spo.orig16"})
                v20 = self.get("final.json", "cmp_rl_hh", sim, "3")
                # The archived unstudentized permutation p is unsuitable for these unequal groups.
                style.append({"sim": sim, "label": "20개 대 8개", "n": v20["n"], "diff": v20["diff"], "p": None,
                              "ci95": v20.get("ci95"), "src": "final.json › cmp_rl_hh"})
        except (KeyError, TypeError, IndexError):
            self.miss("구현 방식 비교 (cmp_rl_hh*)", self.path("final.json"))
        style_sizes = {sim: {n: self.get("final.json", "cmp_rl_hh", sim, str(n)) for n in SIZES} for sim in ("jax", "jsbsim")}
        # ammunition: per-commander 10 bursts (table1 jax) vs unlimited (final.ammo)
        ammo = self.get("final.json", "ammo", default={})
        ammo_rows = []
        for algo, famkeys in (("MA-SPO", ("HH", "RL")), ("MA-PPO", ("PPO", "PPO_RL"))):
            for fk in famkeys:
                f = fam.get(fk, {})
                for i, tag in enumerate(f.get("tags", [])):
                    if tag not in ammo:
                        continue
                    row = {"algo": algo, "family": "public" if fk in ("HH", "PPO") else "RLlib", "seed": i + 1,
                           "tag": tag}
                    for n in SIZES:
                        un = ammo[tag].get(str(n))
                        ten = f["jax"][str(n)][i] if i < len(f["jax"][str(n)]) else None
                        row[n] = (ten[0] if ten else None, un[0] if un else None)
                    ammo_rows.append(row)
        ammo_summary = {(a, n): self.num(f"H.ammo.unlimited.{k}.{n}v{n}") for a, k in (("MA-SPO", "spo"), ("MA-PPO", "ppo"))
                        for n in SIZES}
        # crash causes
        causes = [r for r in self.rows("loss_causes.csv") if r["scope"].startswith("diag")]
        loss = [r for r in self.rows("loss_causes.csv") if not r["scope"].startswith("diag")]
        return {
            "points": pts, "curves": curves, "style": style, "style_sizes": style_sizes,
            "ammo_rows": ammo_rows, "ammo_summary": ammo_summary, "ammo_rule": self.num("H.ammo.rule"),
            "ppo_collapse": self.num("H.ammo.ppo_collapse_3v3"),
            "causes": causes, "loss": loss, "diag5": self.num("E.causes.diag5.share_of_self_crashes"),
            "diag5_pb": self.num("E.causes.diag5.per_battle"),
            "corr": {(g, sc, sim): self.num(f"E.corr.{g}.{sc}.{sim}.3v3") for g in ("spo", "both")
                     for sc in ("orig16", "all") for sim in ("jax", "jsbsim")},
            "crash_corr_sizes": self.get("final.json", "crash_corr"),
            "teamsize": self.get("final.json", "teamsize"),
            "paper_spo": [self.num(f"A.paper.spo.win.{n}v{n}") for n in SIZES],
            "seed_sd": {sim: {n: fam.get("RL", {}).get(f"{sim}_sd", {}).get(str(n)) for n in SIZES} for sim in ("jax", "jsbsim")},
            "statement": self.num("E.statement"),
            "src": ["table1_points.csv", "final.json › curves, cmp_rl_hh, cmp_rl_hh5, ammo, crash_corr, teamsize",
                    "numbers.json › D.rllib_minus_public.*, H.ammo.*, E.corr.*, E.causes.diag5.*", "loss_causes.csv"],
        }

    @staticmethod
    def attrition_win(q: float, n: int) -> float:
        """Attrition model (thesis §5): losses alternate at random, a loss is the opponent's with probability q;
        the side that loses all n aircraft first loses. P(win) = sum_k C(n-1+k, k) q^n (1-q)^k, k < n."""
        return sum(math.comb(n - 1 + k, k) * q ** n * (1 - q) ** k for k in range(n))

    # ------------------------------------------------------------------ specification gaming
    def gaming(self):
        fam = self.get("final.json", "fam", default={})
        ammo = self.get("final.json", "ammo", default={})
        d1b = fam.get("D1b", {})
        per_seed = []
        for i, tag in enumerate(d1b.get("tags", [])):
            row = {"tag": tag, "seed": i + 1}
            for n in SIZES:
                ten = d1b["jax"][str(n)][i]
                un = ammo.get(tag, {}).get(str(n))
                row[n] = (ten[0], un[0] if un else None)
            per_seed.append(row)
        crash = self.get("final.json", "crash", default={})
        return {
            "win": self.num("H.d1b.win"), "self_crash_share": self.num("H.d1b.opp_self_crash_share_of_kills"),
            "own_shot_down": self.num("H.d1b.own_shot_down_3v3"), "one_line": self.num("H.d1b.one_line"),
            "jsb": d1b.get("jsbsim_mean"), "jax": d1b.get("jax_mean"), "per_seed": per_seed,
            "spo_ammo": {n: self.num(f"H.ammo.unlimited.spo.{n}v{n}") for n in SIZES},
            "paper": [self.num(f"A.paper.spo.win.{n}v{n}") for n in SIZES],
            "crash_d1b": crash.get("cpu300_D1b_s1_mean_3v3"), "crash_base": crash.get("cpu300_A_mean_3v3"),
            "crash_attack": crash.get("cpu300_attack_mean_3v3"),
            "src": ["numbers.json › H.d1b.*, H.ammo.unlimited.spo.*", "final.json › fam.D1b, ammo.d1b_scratch_*, "
                    "crash.cpu300_D1b_s1_mean_3v3, crash.cpu300_A_mean_3v3"],
        }

    # ------------------------------------------------------------------ cross-play
    def crossplay(self):
        cp = self.j("crossplay.json")
        td = self.get("thesis_data.json", "crossplay", default={})
        fam = self.get("final.json", "fam", default={})
        mapping = {}
        for i in range(5):
            mapping[f"HH{i + 1}"] = ("HH", i)
            mapping[f"RL{i + 1}"] = ("RL", i)
        for i in range(3):
            mapping[f"D1b{i + 1}"] = ("D1b", i)
            mapping[f"X{i + 1}"] = ("X", i)
        mapping["MARS"] = ("MARS", 0)
        mapping["PPO"] = ("PPO", 1)
        t1 = {}
        for k, (fk, i) in mapping.items():
            try:
                t1[k] = fam[fk]["jax"]["3"][i][0]
            except (KeyError, IndexError):
                self.miss(f"Table I 3대3 JAX ({k})", self.path("final.json"))
        return {
            "names": td.get("names") or list(cp.get("score", {}).keys()), "order": td.get("order"),
            "score": cp.get("score", {}), "elo": cp.get("bt_elo", {}), "avg": cp.get("avg_score", {}),
            "families": cp.get("families", {}), "participants": cp.get("config", {}).get("participants", {}),
            "spearman": td.get("spearman"), "pearson": td.get("pearson"), "n_corr": td.get("n_corr"),
            "battles": td.get("battles"), "pairs": cp.get("pairs_done"), "episodes": cp.get("episodes_per_ordered_pair"),
            "tests": cp.get("family_tests_elo_gap_p"), "cycles": td.get("cycles"), "side_bias": td.get("side_bias_mean"),
            "family_scores": td.get("family_scores"), "table1": t1, "config": cp.get("config", {}),
            "src": ["crossplay.json › score, bt_elo, families", "thesis_data.json › crossplay (order, spearman, pearson)",
                    "final.json › fam.*.jax.3 (Table I 3대3)"],
        }

    # ------------------------------------------------------------------ option choices
    def options(self):
        return {"by_size": self.get("thesis_data.json", "option_by_size"),
                "cond": self.get("thesis_data.json", "optcond"),
                "freq3": self.get("final.json", "option_freq_3v3"),
                "src": ["thesis_data.json › option_by_size (논문 값은 논문 Table I), optcond (상황별 공격 비율)", "final.json › option_freq_3v3"]}

    # ------------------------------------------------------------------ duel
    def duel(self):
        return {"jax": self.get("thesis_data.json", "duel_jax"), "jsbsim": self.get("final.json", "duel"),
                "mutual": self.get("final.json", "duel_mutual"),
                # paper V-B, p.5: "64% win and 15% loss for pi_a^f, 56% win and 19% loss for pi_a^a, remaining draws"
                "paper": {"f16": [64, 21, 15], "A4": [56, 25, 19]},
                "src": ["thesis_data.json › duel_jax (JAX, 조건마다 2,000판·지평 10배 1,000판)",
                        "final.json › duel (JSBSim, 공개 코드 평가 스크립트)",
                        "논문 p.5 V-B: F-16 64 % 승 15 % 패, A-4 56 % 승 19 % 패 (나머지 무)"]}

    # ------------------------------------------------------------------ devices
    def devices(self):
        ch6 = self.get("thesis_data.json", "ch6", "devices", default={})
        fam = self.get("improve_summary.json", "family", default={})
        jc = self.get("improve_summary.json", "jsbsim_cond", default={})
        # The per-commander arrays in ch6.devices are in natural order (public-code s1-8, then RLlib-style s1-8); the
        # "order" key is only a display order. Recover each array position's tag by matching the JAX 'none' win rate
        # against improve_summary.json › commanders[tag].none.win (same 500 battles).
        com = self.get("improve_summary.json", "commanders", default={})
        jax_none = (ch6.get("jax") or {}).get("none") or []
        tags = []
        for v in jax_none:
            hit = [t for t, c in com.items() if not t.startswith("shield_") and abs(((c.get("none") or {}).get("win", -1)) - v) < 1e-9]
            tags.append(hit[0] if len(hit) == 1 else None)
        if None in tags or len(set(tags)) != len(tags):
            self.miss("ch6.devices 지휘관 순서 (improve_summary와 대조 실패)", self.path("thesis_data.json"))
        return {"order": tags, "display_order": ch6.get("order", []), "jax": ch6.get("jax", {}), "jsbsim": ch6.get("jsbsim", {}),
                "fam": {k: fam.get(f"ALL|{k}") for k in ("none", "shield_own", "safe_own", "safe_shield", "safe_shield_geo")},
                "jsb_cond": {k: jc.get(f"ALL|{k}") for k in ("shield", "safe", "safe_shield", "safe_shield_geo")},
                "jax_sum": self.num("F.devices.jax"), "jax_all3": self.num("F.devices.jax.all3"),
                "jsb_all3": self.num("F.devices.jsbsim.all3"),
                "src": ["thesis_data.json › ch6.devices (지휘관 16개, JAX 500판 · JSBSim 300판)",
                        "improve_summary.json › family ALL|*, jsbsim_cond ALL|*", "numbers.json › F.devices.*"]}

    # ------------------------------------------------------------------ planner
    def planner(self):
        rows = []
        for r in self.rows("planner_pairs.csv"):
            rows.append({"commander": r["commander"], "family": r["family"], "seed": int(r["seed"]), "sim": r["sim"],
                         "off": float(r["off_win_pct"]), "on": float(r["on_win_pct"]),
                         "crash_off": self.f(r["off_own_self_crash"]), "crash_on": self.f(r["on_own_self_crash"]),
                         "changed": self.f(r["changed_pct"]), "battles": int(r["battles"]),
                         "gained": self.f(r["wins_gained"]), "lost": self.f(r["wins_lost"]),
                         "mcnemar": self.f(r["mcnemar_p"])})
        js = self.get("plan_summary.json", "jsbsim", default={})
        trans = {}
        for pc in js.get("per_commander", []):
            for k, v in (pc.get("outcomes") or {}).items():
                trans[k] = trans.get(k, 0) + v
        return {"rows": rows, "main_jsb": js.get("main"), "main_jax": self.get("plan_summary.json", "main"),
                "trans": trans, "per_battle_jsb": self.num("F.jsbsim.per_battle"),
                "per_battle_jax": self.num("F.jax.per_battle"), "settings": self.num("F.settings"),
                "win_jsb": self.num("F.jsbsim.win"), "win_jax": self.num("F.jax.win"),
                "gained_lost": self.num("F.jsbsim.wins_gained_lost"), "mcnemar_max": self.num("F.jsbsim.mcnemar_p_max"),
                "changed": self.num("F.jsbsim.changed_pct"), "p_sign": self.num("F.jsbsim.p_sign"),
                "identical": self.num("F.jsbsim.identical_off"), "rule": self.num("F.rule_opponent"),
                "pairing_note": self.num("F.jax.pairing_note"),
                "src": ["planner_pairs.csv (지휘관별)", "plan_summary.json › jsbsim.main, jsbsim.per_commander[*].outcomes",
                        "numbers.json › F.jsbsim.*, F.jax.*, F.settings"]}

    # ------------------------------------------------------------------ training changes
    def training(self):
        arms = []
        for key, label, kind in (("G.B1_pool", "B1 다양한 상대 (+10M)", "같은 출발점 짝 비교"),
                                 ("G.B1_pool_long", "B1 + 긴 전투 설정", "긴 전투 대조군과 짝 비교"),
                                 ("G.B2_obs", "B2 관측 보강 (30M)", "같은 번호 기준 지휘관"),
                                 ("G.B4_tgt", "B4 목표 선택 (30M)", "같은 번호 기준 지휘관"),
                                 ("G.long_battle_vs_ctrl", "긴 전투 학습 vs 150초 대조군", "같은 출발점 짝 비교"),
                                 ("G.long_battle_vs_start", "긴 전투 학습 vs 출발점(30M)", "자기 출발점과 비교")):
            v = self.num(key)
            if v:
                arms.append({"key": key, "label": label, "kind": kind, "evals": v})
        return {"arms": arms, "how": self.num("G.long_battle_how"),
                "long": self.get("thesis_data.json", "ch6", "long"),
                "verdicts": {k: self.num(f"G.verdict_{k}") for k in ("B1", "long_battle", "B2", "B4")},
                "holm": self.num("G.caveat_holm"), "vs_start": self.num("G.caveat_vs_start"),
                "src": ["numbers.json › G.* (ext_summary.json에서 계산: d = 평균 차, up = 오른 시드 수, p = 정확 sign-flip)",
                        "thesis_data.json › ch6.long (시드별 출발점·대조군·긴 전투)"]}

    # ------------------------------------------------------------------ learning curves
    def tidy_rows(self, name: str) -> list[dict]:
        """A tidy CSV of the data layer (R/data/<name>, built by the data agent from ORIG train logs)."""
        key = "tidy:" + name
        if key not in self._cache:
            p = self.path(name)
            try:
                with open(p, encoding="utf-8-sig", newline="") as f:
                    self._cache[key] = list(csv.DictReader(f))
                self.used[name] = p
            except OSError:
                self.miss(f"{name} (R/data 데이터 층)", p)
                self._cache[key] = []
        return self._cache[key]

    def curves(self):
        cmd = {}
        for r in self.tidy_rows("curve_commander_training_summary.csv"):
            try:
                cmd.setdefault(r["algo"], []).append(
                    {k: float(r[k]) for k in ("step_M", "n_runs", "reward_mean", "reward_q25", "reward_q75", "net_kills_mean",
                                              "net_kills_q25", "net_kills_q75")})
            except (KeyError, ValueError):
                continue
        sk = {}
        for r in self.tidy_rows("curve_skill_l1.csv"):
            try:
                sk.setdefault((r["skill"], r["airframe"]), {}).setdefault(r["algo"], []).append(
                    (float(r["step_M"]), float(r["mean_ep_reward"])))
            except (KeyError, ValueError):
                continue
        return {"cmd": cmd, "skill_l1": sk,
                "stage": self.get("final.json", "curves"), "skills": self.get("thesis_data.json", "skills"),
                "fig5": self.get("thesis_data.json", "fig5"), "fig4": self.get("thesis_data.json", "fig4"),
                "table1": self.get("final.json", "fam"),
                "src": ["R/data › curve_commander_training_summary.csv, curve_skill_l1.csv (ORIG 학습 로그 train_log.jsonl에서 데이터 층이 추출)",
                        "final.json › curves (5M마다 Table I 3대3 JAX 승률)", "thesis_data.json › skills (L1–L4 스킬 평가)"]}

    # ------------------------------------------------------------------ audit
    def audit(self):
        audit = self.j("audit_rows.json")
        return {"rows": audit.get("rows", []), "en": audit.get("en", {}),
                "ammo_rule": self.num("H.ammo.rule"),
                "src": ["학위논문 부록 C 표 tab:audit (ORIG/01_원고_5종 → renewal/papers/_legacy_src/thesis/main.tex)",
                        "TMLR 원고 Table tab:audit (영문)"]}


@lru_cache(maxsize=1)
def load() -> Data:
    return Data()


if __name__ == "__main__":  # quick self-check: python data_loader.py
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    D = load()
    se = D.sim_equiv()
    print("z check (expect z_mean 0.0078, z_sd 0.967, chi2 405.86):", se["zcheck"])
    print("lock-step configs:", len(se["lock"]["configs"]), "steps:", sum(c["steps"] for c in se["lock"]["configs"]))
    print("trainer sections:", [s["title"] for s in se["trainer"]["commander"]])
    print("attrition 3/5/10 at q_mean:", [round(100 * D.attrition_win(q, n), 1) for q, n in ((0.707, 3), (0.676, 5), (0.658, 10))])
    pl = D.planner()
    print("planner transitions:", pl["trans"])
    print("audit rows:", len(D.audit()["rows"]))
    print("overview:", D.overview())
    print("missing:", D.missing)
