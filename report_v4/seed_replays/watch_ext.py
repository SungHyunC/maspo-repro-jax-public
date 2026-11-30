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
        colour within 500 m of the 2.5 / 10 km limits) and a message for every aircraft lost (e.g. "B2 추락: 고도 2.5 km
        아래", "R5 격추됨") shown for --event_s seconds of video.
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
    p.add_argument("--event_s", type=float, default=4.0, help="--demo_hud: seconds of video a loss message stays")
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
    sys.argv = [watch.__file__] + rest
    try:
        watch.main()
    finally:
        if own.summary:
            with open(own.summary, "w") as f:
                json.dump({"patches": names, "episodes": store}, f)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
