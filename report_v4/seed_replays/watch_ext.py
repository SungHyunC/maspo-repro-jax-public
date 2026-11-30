"""HHMARL repro/watch.py for every exported commander, plus small-video options. watch.py is not changed: this wrapper
installs patches, then runs watch.main() with the remaining arguments (all of watch.py's options work as before).

  - Commanders that need HHMARL patches get them exactly as the JSBSim Table I evaluation installs them
    (sim2sim_jax/tests/eval_hier_jsbsim.py): the situation token for situation-token commanders (ext_obs_*: five
    observation segments, _is_situation_ckpt -> _install_situation) and target selection for target-selecting
    commanders (ext_tgt_*: six actions, _ckpt_actions -> _install_target_select). --patches auto (default) reads the
    checkpoint; the HUD then shows a second-nearest target as e.g. ATTACK(2nd).
  - hier / rule battles: the battle config goes into a temporary copy of HHMARL's env/configs (eval_hier_jsbsim's
    make_root / _patch_root, as in the Table I evaluation), so nothing in HHMARL_AirCombat is written.
  - --size WxH draws a smaller frame (default: the scene's 1280x720), --hud_font sets the HUD font size in pixels
    (banner about 2x); the HUD uses the Noto Sans CJK font, so Korean labels also work in the window.
  - --video_args "-preset veryfast ..." replaces / adds ffmpeg output options of --record.
  - Every finished episode prints "[watch_ext] episode {...}" (steps, kills, losses, crashes); --summary FILE saves them.
  - Optional (11-20), off unless given:
      --shield own [--shield_t 6 --shield_margin 300]: the safety shield on the commander's team (eval_hier_jsbsim's
        _install_shield, s2s.hier_env's law), for commanders trained / evaluated with it (hier mode only);
      mode "flat": a flat FC policy (no commander, e.g. hh_runs_v4/flat_fcspo_v4) in the flat Table I battle, as
        eval_hier_jsbsim --mode flat builds it (template flat_spec, horizon 10000, hierarchy level 3); watch.py draws it
        with its duel loop (one frame per 0.1 s step), so --frame_skip counts 0.1 s steps.
  - Optional (11-30, demo video), off unless given (hier mode):
      --options_from FILE [--battle_index I]: replay a battle of sim2sim_jax/tests/plan_hier_jsbsim.py --record_opts
        (e.g. the rollout planner's): at every commander decision the recorded options are applied instead of the
        commander's own choice. Checked at every decision: decision count, commander step / low-level clock, the alive
        set of the commander's team and the commander's own choice (= the record's HHMARL option) must match the record,
        else the run stops with exit code 2. The HUD marks the options the planner changed (e.g. "B2:DEFEND*") and
        counts them ("미리 보기 변경 N회"); --summary adds "options_check".
      --demo_hud: a compact Korean HUD: options in Korean (공격 / 추적 / 회피), the altitude of each blue aircraft (warning
        colour within 1 km of the 2.5 / 10 km limits) and a message for every aircraft lost (e.g. "B2 추락: 고도 2.5 km
        아래", "R5 격추됨", in the team's colour) shown for --demo_event_s seconds of video.
      --timeline FILE: per recorded frame the low-level step, commander decision and the alive aircraft, plus the loss
        events and the changed decisions with their frame numbers (for cutting the video).

usage (from anywhere; python = HHMARL_AirCombat/venv_render/bin/python):
  python report_v4/seed_replays/watch_ext.py hier --runs_dir sim2sim_jax/hh_runs_v4 \
      --policy sim2sim_jax/hh_runs_v4/hier_ext_tgt_s1_30M --config_set paper4 --template hier_spec --n 3 \
      --strategy aggressive --horizon 1000 --episodes 1 --seed 100203            # window: SPACE pause, +/- speed, ESC
  python report_v4/seed_replays/watch_ext.py hier ... --headless --record out.mp4 --frame_skip 4 --size 640x360 --hud_font 14
  python report_v4/seed_replays/watch_ext.py flat --runs_dir sim2sim_jax/hh_runs_v4 \
      --policy sim2sim_jax/hh_runs_v4/flat_fcspo_v4 --config_set paper4 --n 3 --strategy aggressive --seed 100203 --frame_skip 10
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
HH = os.path.join(BASE, "HHMARL_AirCombat")
JX = os.path.join(BASE, "sim2sim_jax")
CJK = {False: "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
       True: "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"}

sys.path.insert(0, os.path.join(HH, "repro"))
import watch  # noqa: E402  (HHMARL_AirCombat/repro/watch.py; puts HHMARL_AirCombat and repro/ on sys.path)

MODES = ("hier", "rule", "duel", "flat")
FLAT_MODEL = "FLATPOLICY"       # flat mode: watch.py's duel loop loads cannon_L4_<model>; this name maps to the policy
# target-selecting commanders: action = option + 3 x target rank (0 nearest, 1 second-nearest alive enemy)
OPT_TGT = {o + 3 * r: watch.OPT_EN[o] + ("(2nd)" if r else "") for r in (0, 1) for o in (0, 1, 2)}


def eval_module():
    """sim2sim_jax/tests/eval_hier_jsbsim.py, loaded by path (its folder is not put on sys.path)."""
    spec = importlib.util.spec_from_file_location("eval_hier_jsbsim", os.path.join(JX, "tests", "eval_hier_jsbsim.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parse():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--patches", default="auto", choices=["auto", "none"],
                   help="auto: situation token / target selection when the checkpoint needs them")
    p.add_argument("--size", default=None, help="frame size WxH, e.g. 640x360 (default 1280x720)")
    p.add_argument("--hud_font", type=int, default=None, help="HUD font size in pixels (default 21; banner ~2x)")
    p.add_argument("--video_args", default=None, help="ffmpeg output options for --record, e.g. '-preset veryfast'")
    p.add_argument("--summary", default=None, help="write the finished episodes (steps, kills, crashes) as JSON")
    p.add_argument("--shield", default=None, choices=["own"], help="safety shield on the commander's team (hier only)")
    p.add_argument("--shield_t", type=float, default=6.0, help="shield look-ahead in s")
    p.add_argument("--shield_margin", type=float, default=300.0, help="shield margin to the altitude limits in m")
    p.add_argument("--options_from", default=None,
                   help="plan_hier_jsbsim.py --record_opts file: apply its recorded options at every decision (hier)")
    p.add_argument("--battle_index", type=int, default=0, help="battle of --options_from (its seed must be --seed)")
    p.add_argument("--demo_hud", action="store_true", help="compact Korean HUD with altitudes and loss messages")
    p.add_argument("--demo_event_s", type=float, default=4.0, help="--demo_hud: seconds of video a loss message stays")
    p.add_argument("--timeline", default=None, help="write per-frame steps / alive aircraft / events as JSON")
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        print(__doc__)
        p.print_help()
        print("\nwatch.py options:")
    own, rest = p.parse_known_args()
    q = argparse.ArgumentParser(add_help=False)          # watch.py options the patches need (watch.py's defaults)
    q.add_argument("--runs_dir", default=os.environ.get("HHMARL_RUNS_DIR") or os.path.join(HH, "runs"))
    q.add_argument("--policy", default=None)
    q.add_argument("--template", default=None)
    q.add_argument("--n", type=int, default=3)
    q.add_argument("--strategy", default="aggressive")
    q.add_argument("--horizon", type=int, default=None)
    q.add_argument("--label", default=None)
    w, _ = q.parse_known_args(rest)
    w.mode = next((x for x in rest if x in MODES), None)
    flat = w.mode == "flat"                              # flat: eval_hier_jsbsim --mode flat defaults
    w.template = w.template or ("flat_spec" if flat else "hier")
    w.horizon = w.horizon or (10000 if flat else 1000)
    if flat:                                             # watch.py runs it with its duel loop
        rest = ["duel" if x == "flat" else x for x in rest] + ["--model", FLAT_MODEL]
        if w.label is None:
            rest += ["--label", f"flat: {os.path.basename(os.path.normpath(w.policy or 'policy'))}"]
    if own.shield and w.mode != "hier":
        p.error("--shield needs mode hier")
    if flat and not w.policy:
        p.error("flat mode needs --policy (the flat policy's run dir)")
    if (own.options_from or own.demo_hud or own.timeline) and w.mode != "hier":
        p.error("--options_from / --demo_hud / --timeline need mode hier")
    if own.options_from:                                 # the battle to replay: watch.py's --seed / --episodes
        r = argparse.ArgumentParser(add_help=False)
        r.add_argument("--seed", type=int, default=100000)
        r.add_argument("--episodes", type=int, default=5)
        x, _ = r.parse_known_args(rest)
        if x.episodes != 1:
            p.error("--options_from replays one battle: add --episodes 1")
        w.seed = x.seed
    return own, w, rest


def install_flat(ev, w, task):
    """flat mode: the env of eval_hier_jsbsim --mode flat (hierarchy level 3) instead of the duel env, and the flat
    policy where watch.py's duel loop loads cannon_L4_<model>."""
    import env.utils as eu
    load0 = eu.load_pretrained_actors
    rel = os.path.relpath(os.path.abspath(w.policy), os.path.abspath(w.runs_dir))

    def load_pretrained_actors(name, *a, **k):
        return load0(rel if name == f"cannon_L4_{FLAT_MODEL}" else name, *a, **k)

    def build_env(_a):
        from env.env_spec import make_marl_env
        return make_marl_env(task=task, hierarchy_level=3, training_level=2, rendering=False)

    eu.load_pretrained_actors = load_pretrained_actors   # watch.main imports it from env.utils when it runs
    watch.build_env = build_env


def install_patches(own, w):
    """Temporary config root and the commander patches, in eval_hier_jsbsim.worker's order. Returns (tmp, names,
    shield counter)."""
    ev = eval_module()
    tmp, names, shield = None, [], None
    if w.mode in ("hier", "rule", "flat"):
        tmp, task = ev.make_root(w.template, w.n, w.strategy, w.horizon)   # battle config written into tmp
        ev._patch_root(tmp)
        import evaluate                                                 # the module watch.build_env imports
        evaluate.CFG_DIR = os.path.join(tmp, "env", "configs")
        if w.mode == "flat":
            install_flat(ev, w, task)
            names.append("flat_policy")
    situation = target = False
    if w.mode == "hier" and own.patches == "auto":
        pol = os.path.abspath(w.policy or os.path.join(w.runs_dir, "hier_f16_maspo"))
        situation, target = ev._is_situation_ckpt(pol), ev._ckpt_actions(pol) == 6
    if situation:
        ev._install_situation()
        names.append("situation_token")
    if own.shield:                                       # after the situation token, before target selection
        shield = ev._install_shield(own.shield_t, own.shield_margin)
        names.append(f"shield_own(t={own.shield_t:g}s,margin={own.shield_margin:g}m)")
    if target:
        ev._install_target_select()
        watch.OPT_EN = dict(OPT_TGT)
        names.append("target_select")
    return tmp, names, shield


def patch_renderer(own):
    """Frame size, HUD fonts and ffmpeg options, applied when watch.Renderer is created (after --headless setup)."""
    init0 = watch.Renderer.__init__

    def init(self, env, args, title):
        import rendering.scene as rs
        if own.size and not getattr(rs, "_watch_ext_sized", False):
            W, H = (int(v) for v in own.size.lower().split("x"))
            viewer0 = rs.Viewer
            rs.Viewer = lambda _w, _h, *a, **k: viewer0(W, H, *a, **k)
            rs._watch_ext_sized = True
        if own.video_args and args.record:
            import imageio
            get0 = imageio.get_writer

            def get_writer(*a, **k):
                out = list(k.get("output_params") or [])
                extra = own.video_args.split()
                i = 0
                while i < len(extra):
                    key = extra[i]
                    val = extra[i + 1] if i + 1 < len(extra) and not extra[i + 1].startswith("-") else None
                    if key in out and val is not None and out.index(key) + 1 < len(out):
                        out[out.index(key) + 1] = val
                    else:
                        out += [key] + ([val] if val is not None else [])
                    i += 2 if val is not None else 1
                k["output_params"] = out
                return get0(*a, **k)
            imageio.get_writer = get_writer
        init0(self, env, args, title)
        size = own.hud_font or 21
        if os.path.exists(CJK[False]):
            self.font = self.pg.font.Font(CJK[False], size)
            self.font_big = self.pg.font.Font(CJK[True], round(size * 44 / 21))
        elif own.hud_font:
            self.font = self.pg.font.SysFont("malgungothic,notosanskr,arial", size)
            self.font_big = self.pg.font.SysFont("malgungothic,notosanskr,arial", round(size * 44 / 21), bold=True)

    watch.Renderer.__init__ = init
    blit0 = watch.Renderer._blit

    def _blit(self, surf, px, py):
        """watch.Renderer._hud draws the HUD box at (12, 12), then the result banner at y = 70: move the banner below
        the box when the two would overlap (small frames, large fonts)."""
        w, h = surf.get_size()
        if (px, py) == (12, 12):
            self._watch_ext_box = (px + w, py + h)
        elif py == 70 and getattr(self, "_watch_ext_box", None):
            right, bottom = self._watch_ext_box
            if px < right and bottom > py:
                py = bottom + 8
        return blit0(self, surf, px, py)

    watch.Renderer._blit = _blit


def track_episodes(store, shield=None):
    """Counts commander steps (flat mode: 0.1 s steps) and records every finished episode (the fields of the Table I
    evaluation; with the shield also its low-level steps on, summed over the commander's aircraft)."""
    build0 = watch.build_env

    def build_env(a):
        env = build0(a)
        inner = env.env
        reset0, step0 = env.reset, env.step
        st = {"seed": None, "steps": 0, "shield0": 0}

        def reset(*args, **kw):
            out = reset0(*args, **kw)
            st.update(seed=kw.get("seed", args[0] if args else None), steps=0, shield0=shield["on"] if shield else 0)
            return out

        def step(actions):
            out = step0(actions)
            st["steps"] += 1
            term, trunc = out[2], out[3]
            if term["all"] or trunc["all"]:
                opp = [inner.agents[x] for x in inner.opp_agent_ids]
                own = [inner.agents[x] for x in inner.rl_agent_ids]
                rec = {"seed": None if st["seed"] is None else int(st["seed"]), "steps": st["steps"],
                       "opp_dead": sum(not x.alive for x in opp), "opp_shot": sum(bool(x.shotdown) for x in opp),
                       "own_dead": sum(not x.alive for x in own), "own_shot": sum(bool(x.shotdown) for x in own),
                       "n_opp": len(opp), "n_own": len(own), "time_up": bool(trunc["all"] and not term["all"])}
                win, loss = rec["opp_dead"] == rec["n_opp"], rec["own_dead"] == rec["n_own"]
                rec["outcome"] = "mutual" if win and loss else "win" if win else "loss" if loss else "draw"
                if shield is not None:
                    rec["shield_on_steps"] = shield["on"] - st["shield0"]
                store.append(rec)
                print("[watch_ext] episode " + json.dumps(rec), flush=True)
            return out

        env.reset, env.step = reset, step
        return env

    watch.build_env = build_env


# ------------------------------------------------------------------------------------------------------------------------
# demo video options (11-30, off unless given): --options_from, --demo_hud, --timeline

OPT_KO = {0: "공격", 1: "추적", 2: "회피"}          # watch.OPT (HierTask: cannon, track, escape)
COL = {"text": (255, 255, 255), "dim": (170, 180, 195), "changed": (255, 214, 64), "warn": (255, 160, 90),
       "blue_loss": (140, 190, 255), "red_loss": (255, 140, 130)}       # loss messages in the team's colour
WARN_M = 1000.0                                      # altitude warning band inside the limits (m)
RESULT_KEYS = ("steps", "opp_dead", "opp_shot", "opp_crash", "own_dead", "own_shot", "own_crash")


class Demo:
    """State shared by the env wrapper (the commander's decisions), the HUD and the per-frame timeline."""

    def __init__(self, own, w):
        self.own, self.rec, self.battle = own, None, None
        if own.options_from:
            self.rec = json.load(open(own.options_from))
            self.battle = self.rec["battles"][own.battle_index]
            if int(self.battle["seed"]) != int(w.seed):
                raise SystemExit(f"[watch_ext] --options_from battle {own.battle_index} has seed {self.battle['seed']},"
                                 f" not --seed {w.seed}")
        self.inner, self.keys, self.ids, self.seed = None, [], [], None
        self.error, self.check = None, None
        self.frame = 0                                   # frames drawn so far (= frames written with --record)
        self.frames, self.events, self.changes, self.episodes = [], [], [], []
        self.banner_frame, self.meta, self.box_w = None, {}, 0
        self.reset()

    def reset(self):
        self.k = 0                                       # commander decisions taken in this battle
        self.dec = -1                                    # the decision running now (-1 before the first)
        self.cur = None                                  # its options: chosen (applied), changed flags
        self.n_changed = 0
        self.last_change = None                          # (frame, [(id, base, chosen)])
        self.alive_prev = None
        self.shown = []                                  # loss messages: (frame, text, colour)

    # ---- the commander's decisions
    def install_env(self):
        """wrap watch.build_env (after track_episodes): record / replace the options of every decision"""
        build0, demo = watch.build_env, self

        def build_env(a):
            env = build0(a)
            demo.inner, demo.keys = env.env, list(env.agent_keys)
            if demo.rec is not None and demo.keys != list(demo.rec["agents"]):
                raise SystemExit(f"[watch_ext] agents {demo.keys} != the record's {demo.rec['agents']}")
            reset0, step0 = env.reset, env.step

            def reset(*args, **kw):
                out = reset0(*args, **kw)
                demo.reset()
                demo.seed = kw.get("seed", args[0] if args else None)
                return out

            def step(actions):
                inner, k = demo.inner, demo.k
                alive = [bool(inner.agents[x].alive) for x in demo.keys]
                own_opts = [int(actions[x]) for x in demo.keys]
                changed = [False] * len(demo.keys)
                if demo.rec is not None:
                    dec = demo.battle["decisions"]
                    try:
                        if k >= len(dec):
                            raise AssertionError(f"decision {k}: the record has only {len(dec)} decisions")
                        d = dec[k]
                        if (int(inner.steps), int(inner.ll_steps)) != (d["step"], d["ll_step"]):
                            raise AssertionError(f"decision {k}: commander step / low-level clock {inner.steps} / "
                                                 f"{inner.ll_steps}, record {d['step']} / {d['ll_step']}")
                        if alive != [bool(x) for x in d["alive"]]:
                            raise AssertionError(f"decision {k}: alive {alive}, record {d['alive']}")
                        bad = [x for i, x in enumerate(demo.keys) if alive[i] and own_opts[i] != d["cmd"][i]]
                        if bad:
                            raise AssertionError(f"decision {k}: the commander's own option of {bad} is not the "
                                                 f"record's ({own_opts} vs {d['cmd']})")
                    except AssertionError as e:
                        demo.error = str(e)
                        raise
                    changed = [bool(alive[i] and d["chosen"][i] != d["base"][i]) for i in range(len(demo.keys))]
                    actions = {x: int(d["chosen"][i]) for i, x in enumerate(demo.keys)}
                demo.dec = k
                demo.cur = {"chosen": [int(actions[x]) for x in demo.keys], "changed": changed}
                if any(changed):
                    d = demo.battle["decisions"][k]
                    ch = [(x, int(d["base"][i]), int(d["chosen"][i])) for i, x in enumerate(demo.keys) if changed[i]]
                    demo.n_changed += len(ch)
                    demo.last_change = (demo.frame, ch)
                    demo.changes.append({"decision": k, "frame": demo.frame, "ll": int(inner.ll_steps),
                                         "aircraft": [{"id": x, "base": b, "chosen": c, "base_name": OPT_KO[b % 3],
                                                       "chosen_name": OPT_KO[c % 3]} for x, b, c in ch],
                                         "changed_so_far": demo.n_changed})
                out = step0(actions)
                demo.k += 1
                if out[2]["all"] or out[3]["all"]:
                    demo.finish()
                return out

            env.reset, env.step = reset, step
            return env

        watch.build_env = build_env

    def finish(self):
        inner = self.inner
        opp = [inner.agents[x] for x in inner.opp_agent_ids]
        own = [inner.agents[x] for x in inner.rl_agent_ids]
        rec = {"seed": None if self.seed is None else int(self.seed), "steps": self.k, "ll_steps": int(inner.ll_steps),
               "opp_dead": sum(not x.alive for x in opp), "opp_shot": sum(bool(x.shotdown) for x in opp),
               "opp_crash": sum(bool(x.crashed) for x in opp), "own_dead": sum(not x.alive for x in own),
               "own_shot": sum(bool(x.shotdown) for x in own), "own_crash": sum(bool(x.crashed) for x in own),
               "n_opp": len(opp), "n_own": len(own), "changed": self.n_changed}
        self.episodes.append(rec)
        if self.rec is not None:
            ref = self.battle.get("episode") or {}
            diff = {k: [rec[k], ref.get(k)] for k in RESULT_KEYS + ("changed",) if rec[k] != ref.get(k)}
            n_dec = len(self.battle["decisions"])
            self.check = {"file": os.path.abspath(self.own.options_from), "battle_index": self.own.battle_index,
                          "seed": rec["seed"], "decisions": self.k, "record_decisions": n_dec,
                          "same_result_as_record": not diff, "diff": diff, "result": rec, "record": ref}
            if diff or self.k != n_dec:
                self.error = f"the replay differs from the record: {diff}, decisions {self.k} vs {n_dec}"

    # ---- frames: loss events and the timeline
    def install_frames(self):
        draw0, demo = watch.Renderer._draw, self

        def _draw(r):
            demo.on_frame(r)
            draw0(r)
            demo.frame += 1

        watch.Renderer._draw = _draw

    def limits(self):
        cfg = getattr(self.inner, "config", None)
        return (float(getattr(cfg, "altitude_limit", 2500)), float(getattr(cfg, "altitude_limit_max", 10000)),
                float(getattr(cfg, "map_size", 80)) * 500.0)

    def on_frame(self, r):
        from env.catalog import Catalog as c
        env = r.env
        if not self.meta:
            a = r.args
            fps = a.record_fps if r.writer is not None else r.fps
            self.ids = list(env.agents)
            self.meta = {"record_fps": fps, "frame_skip": a.frame_skip, "sim_dt": watch.SIM_DT,
                         "speed": round(fps * watch.SIM_DT * a.frame_skip, 3), "width": r.viewer.width,
                         "height": r.viewer.height, "aircraft": self.ids}
        alive = {aid: bool(ag.alive) for aid, ag in env.agents.items()}
        if self.alive_prev is not None:
            lo, hi, edge = self.limits()
            for aid, al in alive.items():
                if self.alive_prev.get(aid) and not al:
                    ag = env.agents[aid]
                    h = float(ag.get_property_value(c.position_h_sl_m))
                    if ag.shotdown:
                        kind, text = "shot", f"{aid} 격추됨"
                    elif h <= lo + 5.0:
                        kind, text = "low", f"{aid} 추락: 고도 {lo / 1000:g} km 아래"
                    elif h >= hi - 5.0:
                        kind, text = "high", f"{aid} 추락: 고도 {hi / 1000:g} km 위"
                    elif ag.get_distance_to_origin_2d() > edge:
                        kind, text = "edge", f"{aid} 추락: 전장 경계 밖"
                    else:
                        kind, text = "other", f"{aid} 추락"
                    blue = bool(ag.is_learning)
                    self.events.append({"frame": self.frame, "ll": int(env.ll_steps), "decision": self.dec,
                                        "aircraft": aid, "team": "blue" if blue else "red", "kind": kind,
                                        "alt_m": round(h, 1), "text": text})
                    self.shown.append((self.frame, text, COL["blue_loss" if blue else "red_loss"]))
        self.alive_prev = alive
        if r.banner and self.banner_frame is None:
            self.banner_frame = self.frame
        self.frames.append([self.frame, int(env.ll_steps), self.dec,
                            sum(1 << i for i, aid in enumerate(self.ids) if alive[aid])])

    # ---- HUD
    def opt_name(self, o, ko):
        return OPT_KO[o % 3] + ("(2nd)" if o >= 3 else "") if ko else watch.OPT_EN.get(o, str(o))

    def hud_rows(self, r):
        """HUD rows as lists of (text, colour) segments"""
        from env.catalog import Catalog as c
        ko, env, base = self.own.demo_hud, r.env, list(r.hud_lines)
        vfps = self.meta.get("record_fps") or 30
        rows = []
        if not ko:                                       # watch.py's lines, options line with the changed marks
            rows = [[(t, COL["text"])] for t in base[:3]]
            if self.cur is not None:
                seg = []
                for i, x in enumerate(self.keys):
                    o = self.cur["chosen"][i]
                    lab = (self.opt_name(o, False) + ("*" if self.cur["changed"][i] else "")) if env.agents[x].alive \
                        else "---"
                    seg.append((("  " if i else "") + f"{x}:{lab}",
                                COL["changed"] if self.cur["changed"][i] else COL["text"]))
                rows.append(seg)
        else:
            if base:
                rows.append([(base[0], COL["text"])])
            if len(base) > 1:
                t = base[1]
                rows.append([(t[t.index("seed"):] if "seed" in t else t, COL["text"])])
            blue = [ag for ag in env.agents.values() if ag.is_learning]
            red = [ag for ag in env.agents.values() if not ag.is_learning]
            rows.append([(f"생존  파랑 {sum(a.alive for a in blue)}/{len(blue)} · 빨강 {sum(a.alive for a in red)}/"
                          f"{len(red)}", COL["text"])])
            lo, hi, _ = self.limits()
            seg = []
            for i, x in enumerate(self.keys):
                ag = env.agents[x]
                sep = "   " if i else ""
                if not ag.alive:
                    seg.append((f"{sep}{x} " + ("격추" if ag.shotdown else "추락"), COL["warn"]))
                    continue
                h = float(ag.get_property_value(c.position_h_sl_m))
                if self.cur is not None:
                    o, chg = self.cur["chosen"][i], self.cur["changed"][i]
                    seg.append((f"{sep}{x} ", COL["text"]))
                    seg.append((self.opt_name(o, True) + ("*" if chg else ""), COL["changed"] if chg else COL["text"]))
                    seg.append((f" {h / 1000:.1f}km", COL["warn"] if (h < lo + WARN_M or h > hi - WARN_M) else COL["dim"]))
                else:
                    seg.append((f"{sep}{x} ", COL["text"]))
                    seg.append((f"{h / 1000:.1f}km", COL["warn"] if (h < lo + WARN_M or h > hi - WARN_M) else COL["dim"]))
            rows.append(seg)
        if self.rec is not None:
            seg = [(f"미리 보기 변경 {self.n_changed}회", COL["changed"] if self.n_changed else COL["text"])]
            if self.last_change and self.frame - self.last_change[0] < 2.5 * vfps:
                seg.append(("  (" + ", ".join(f"{x}: {self.opt_name(b, ko)}→{self.opt_name(c_, ko)}"
                                              for x, b, c_ in self.last_change[1]) + ")", COL["changed"]))
            rows.append(seg)
        if ko:
            self.shown = [e for e in self.shown if self.frame - e[0] < self.own.demo_event_s * vfps]
            rows += [[(t, col)] for _, t, col in self.shown[-3:]]
        return rows

    def install_hud(self):
        demo = self

        def _hud(r):
            pg = r.pg
            rows = [[r.font.render(t, True, col) for t, col in segs if t] for segs in demo.hud_rows(r)]
            rows = [x for x in rows if x]
            if rows:
                pad = max(10, round(r.font.get_height() * 0.35))
                w = max(sum(s.get_width() for s in x) for x in rows) + 2 * pad
                demo.box_w = max(demo.box_w, w)          # the box only grows: no jitter
                h = sum(max(s.get_height() for s in x) for x in rows) + 2 * pad
                surf = pg.Surface((demo.box_w, h), pg.SRCALPHA)
                surf.fill((15, 20, 30, 170))
                y = pad
                for x in rows:
                    px = pad
                    for s in x:
                        surf.blit(s, (px, y))
                        px += s.get_width()
                    y += max(s.get_height() for s in x)
                r._blit(surf, 12, 12)
            if r.banner:                                 # watch.Renderer._hud's banner
                b = r.font_big.render(r.banner, True, (255, 255, 255))
                bs = pg.Surface((b.get_width() + 40, b.get_height() + 20), pg.SRCALPHA)
                bs.fill((15, 20, 30, 190))
                bs.blit(b, (20, 10))
                r._blit(bs, (r.viewer.width - bs.get_width()) // 2, 70)

        watch.Renderer._hud = _hud

    def dump(self, path):
        with open(path, "w") as f:
            json.dump({"meta": self.meta, "frame_cols": ["frame", "ll_step", "decision", "alive_bits (meta.aircraft)"],
                       "n_frames": self.frame, "banner_frame": self.banner_frame, "events": self.events,
                       "changes": self.changes, "episodes": self.episodes, "options_check": self.check,
                       "frames": self.frames}, f)


def main():
    own, w, rest = parse()
    if "-h" in rest or "--help" in rest:
        sys.argv = [watch.__file__] + rest
        return watch.main()
    tmp, names, shield = install_patches(own, w) if w.mode else (None, [], None)
    if names:
        print("[watch_ext] patches: " + ", ".join(names), flush=True)
    patch_renderer(own)
    store = []
    track_episodes(store, shield)
    demo = None
    if own.options_from or own.demo_hud or own.timeline:
        demo = Demo(own, w)
        demo.install_env()
        demo.install_frames()
        if own.options_from or own.demo_hud:
            demo.install_hud()
    sys.argv = [watch.__file__] + rest
    try:
        watch.main()
    finally:
        if own.summary:
            with open(own.summary, "w") as f:
                out = {"patches": names, "episodes": store}
                if demo is not None:
                    out.update(demo_episodes=demo.episodes, options_check=demo.check, demo_error=demo.error)
                json.dump(out, f)
        if demo is not None and own.timeline:
            demo.dump(own.timeline)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    if demo is not None:
        if demo.check is not None:
            print("[watch_ext] options check " + json.dumps({k: v for k, v in demo.check.items()
                                                             if k not in ("record",)}), flush=True)
        if demo.error or (own.options_from and demo.check is None):
            print(f"[watch_ext] ERROR: {demo.error or 'the replayed battle did not finish'}", flush=True)
            sys.exit(2)


if __name__ == "__main__":
    main()
