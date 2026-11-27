#!/usr/bin/env python3
"""Seed dashboard: every trained commander, organised research -> method -> seed, with its numbers, learning curve,
same-seed comparisons and battle replay. Reads the result files directly, so it can be re-run as results arrive:
  sim2sim_jax/results_v4/   Table I (JAX 1000 / JSBSim 300 battles), improve/ (3v3 add-ons, 500 paired battles),
                            plan/ (test-time planner, 100 battles), plan_jsbsim/ (the planner in JSBSim, 11-21),
                            ensemble/, ext/xp_* (cross-play), held-out, mixed,
                            fresh, unlimited ammunition, Table I 3v3 every 5M steps (learning curves)
  sim2sim_jax/runs_hier_v4x/<name>/meta.json (training step), logs_v4/after_skills.log (running jobs), logs_v4/queue
  report_v4/crossplay.json (October league Elo), report_v4/plan_summary.json (planner totals; JSBSim paired tests per
  commander, so run report_v4/plan_summary.py first)
  report_v4/seed_replays/manifest.json (replays; written progressively by another job, may be missing)
Family definitions and labels follow report_v4/dashboard/build_data.py; extension arms follow report_v4/ext_summary.py.
Writes next to this script:
  data.json             one JSON array, one record per line: a 'meta' record, then one 'cmd' record per commander
  index.html            template.html with the build stamp (the page fetches data.json and videos/<tag>.mp4)
  publish_list.json     every file to publish: [{"as": ..., "path": ...}] (index.html, data.json, finished videos)
  publish_batches.json  the same entries split into batches under the publish limits (64 MiB / 256 files per call)
usage: python3 report_v4/seed_dashboard/build.py
"""
import datetime
import glob
import json
import os
import re
import statistics as st
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
JX = os.path.join(BASE, "sim2sim_jax")
R = os.path.join(JX, "results_v4")
IMP = os.path.join(R, "improve")
PLAN = os.path.join(R, "plan")
ENS = os.path.join(R, "ensemble")
RUNS = os.path.join(JX, "runs_hier_v4x")
LOGS = os.path.join(JX, "logs_v4")
REP = os.path.join(BASE, "report_v4", "seed_replays")
FILE_LIMIT = 20 * 2 ** 20          # publish_files refuses files over 20 MiB
SIZES = (3, 5, 10)
ROOT_TAGS = {"maspo", "mamars", "fcspo_v4"}           # stored without the x_ prefix (runs_hier_v4/<tag>)
JSB_ALIAS = {"x6_ftA30_35M": "x6_35M", "x8_ftA30_s2_35M": "x8_35M", "x10_ftA30_s3_35M": "x10_35M",
             "v1_ftA30_mixed_35M": "v1_35M", "v1_ftA30_mixed_s2_35M": "v1_s2_35M", "v1_ftA30_mixed_s3_35M": "v1_s3_35M",
             "x7_ftMARS30_35M": "x7_35M", "x13_ftMARS30_s2_35M": "x13_35M", "x14_ftMARS30_s3_35M": "x14_35M"}
STAGES = (2, 5, 10, 15, 20, 25, 30, 32, 35, 38, 40)
IMP_CONDS = ("none", "shield_own", "safe_own", "safe_shield", "shield_geo", "safe_shield_geo", "shield_fence",
             "safe_shield_fence", "hybrid", "hybrid_shield", "condopp", "condopp_shield")
JSB_CONDS = {"shield": "shield_own", "safe": "safe_own", "safe_shield": "safe_shield", "hybrid_shield": "hybrid_shield",
             "shield_geo": "shield_geo", "safe_shield_geo": "safe_shield_geo"}      # JSBSim file name -> improve name
FRESH = ("aggr_4v4", "aggr_7v7", "attack90_3v3", "attack90_5v5", "engage_3v3", "engage_5v5", "aggr_3v3_h2000")
PLAN_CFG = "h10k8z1"
HH8 = ["maspo"] + [f"base_maspo_s{i}_30M" for i in range(2, 9)]
RL8 = [f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)]


# ---------------------------------------------------------------- result files
_cache = {}


def summ(path):
    if path not in _cache:
        try:
            _cache[path] = json.load(open(path)).get("summary")
        except (OSError, ValueError, AttributeError):
            _cache[path] = None
    return _cache[path]


def rec(s):
    """[win, draw, loss (%), own self-crashes per battle, battles] of a result summary (JAX or JSBSim)"""
    if not s or "win" not in s:
        return None
    c = s.get("own_crashes_per_ep")
    if c is None and s.get("own_losses_per_ep") is not None and s.get("own_losses_shot_down_share") is not None:
        c = s["own_losses_per_ep"] * (1 - s["own_losses_shot_down_share"])      # JSBSim files: losses minus shot down
    return [round(100 * s["win"], 1), max(0.0, round(100 * s["draw"], 1)), round(100 * s["loss"], 1),
            None if c is None else round(c, 2), s.get("episodes")]


def jax_t1(tag, n):
    return f"{R}/table1_jax_{tag}_{n}v{n}.json" if tag in ROOT_TAGS else f"{R}/table1_jax_x_{tag}_{n}v{n}.json"


def jsb_t1(tag, n):
    return (f"{R}/table1_jsbsim_{tag}_{n}v{n}.json" if tag in ROOT_TAGS
            else f"{R}/table1_jsbsim_x_{JSB_ALIAS.get(tag, tag)}_{n}v{n}.json")


def split_tag(tag):
    """(run name, final step in M) of a commander tag; root tags have no step suffix"""
    m = re.fullmatch(r"(.+)_(\d+)M", tag)
    return (m.group(1), int(m.group(2))) if m else (tag, None)


def meta_step(name):
    try:
        return round(json.load(open(os.path.join(RUNS, name, "meta.json")))["step"] / 1e6, 2)
    except (OSError, ValueError, KeyError):
        return None


# ---------------------------------------------------------------- running and queued jobs
def job_commander(job):
    """(run name, final step M, start step M) of a training job line, None for evaluation jobs"""
    m = re.search(r"job_ext_ft\.sh (\w+) (\d+)", job)
    if m:
        return f"ext_ft{m.group(1)}_s{m.group(2)}", 40, 30
    m = re.search(r"job_ext\.sh (\w+) (\d+)", job)
    if m:
        return f"ext_{m.group(1)}_s{m.group(2)}", 30, 0
    m = re.search(r"job_commander_v4(?:x|rl)?\.sh (\S+)", job)
    if m:
        stages = [int(x) for x in re.findall(r"(\d{6,}):", job)]
        return m.group(1), (max(stages) // 1_000_000 if stages else 30), 0
    return None


GPU = {"MIG-16189bf3": "A100 1g", "MIG-847ba8b3": "A100 1g", "MIG-b7907664": "A100 1g", "MIG-36948a5e": "A100 3g",
       "MIG-251f9513": "A100 2g", "MIG-ab6ee6af": "A100 2g"}


def running_jobs():
    """last job of each scheduler slot without a later 'done' (same rule as report_v4/dashboard/build_data.py)"""
    last = {}
    try:
        lines = open(os.path.join(LOGS, "after_skills.log"), errors="replace").read().splitlines()
    except OSError:
        return []
    for line in lines:
        m = re.match(r"\[([^\]]+)\] slot (\w) \(([^)]*)\): run:(.*)$", line)
        if m:
            last[m.group(2)] = {"t": m.group(1), "gpu": m.group(3), "job": m.group(4).strip(), "done": False}
            continue
        m = (re.match(r"\[[^\]]+\] slot (\w) (done|left)", line) or re.match(r"\[[^\]]+\] slot (\w): (slice released|job ended)", line)
             or re.match(r"\[[^\]]+\] FAIL slot (\w):", line))
        if m and m.group(1) in last:
            last[m.group(1)]["done"] = True
    out = []
    for slot, v in sorted(last.items()):
        if v["done"]:
            continue
        g = v["gpu"]
        out.append({"slot": slot, "since": v["t"], "where": "RTX PRO 6000" if g.startswith("GPU-") else GPU.get(g[:12], g[:12]),
                    "job": v["job"], "cmd": job_commander(v["job"])})
    return out


def queued_jobs():
    try:
        return [l[4:].strip() for l in open(os.path.join(LOGS, "queue")).read().splitlines() if l.startswith("run:")]
    except OSError:
        return []


RUNNING = running_jobs()
QUEUE = queued_jobs()
RUN_NAMES = {r["cmd"][0]: r for r in RUNNING if r["cmd"]}
QUEUE_NAMES = {}
for i, job in enumerate(QUEUE):
    c = job_commander(job)
    if c and c[0] not in QUEUE_NAMES:
        QUEUE_NAMES[c[0]] = (i + 1, c)
XP_BASE_QUEUED = any("job_ext_xp_base.sh" in j for j in QUEUE) or any("job_ext_xp_base.sh" in r["job"] for r in RUNNING)


def seeds(prefix, final, upto=None):
    """tags <prefix><k>_<final>M for every seed k with a run directory, a running job or a queued job"""
    ks = set()
    rx = re.compile(re.escape(prefix) + r"(\d+)(?:_\d+M)?")
    for d in os.listdir(RUNS):
        m = rx.fullmatch(d)
        if m:
            ks.add(int(m.group(1)))
    for nm in list(RUN_NAMES) + list(QUEUE_NAMES):
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", nm)
        if m:
            ks.add(int(m.group(1)))
    return [f"{prefix}{k}_{final}M" for k in sorted(ks) if upto is None or k <= upto]


# ---------------------------------------------------------------- researches and methods
RESEARCH = [
    ("repro", "논문 재현", "논문 Table I을 같은 조건으로 다시 학습하고 평가했습니다. 같은 방법이라도 시드마다 결과가 크게 다릅니다."),
    ("imp3", "3대3 승률 올리기", "다시 학습하지 않고, 같은 MA-SPO 지휘관 16개(공개 코드식 8, RLlib식 8)에 장치를 더해 같은 500판을 다시 치렀습니다."),
    ("ext", "연구 확장", "학습법 자체를 바꾼 실험입니다. 시드마다 같은 시드 번호의 RLlib식 기준 지휘관과 비교합니다. 10M 추가 "
                     "학습 실험은 같은 지휘관에서 출발한 대조군과 짝지어 비교하고, 처음부터 따로 학습한 관측 보강(B2)과 목표 "
                     "선택(B4)은 같은 시드끼리 비교합니다(짝지은 대조군이 아닙니다)."),
    ("prev", "이전 실험", "10월에 해 본 승률 개선 시도(C0~V1, D1)와 탄약·안전 스킬 실험입니다."),
]
METHODS = []


def method(rid, mid, label, short, desc, tags, view="t1", **kw):
    METHODS.append(dict(research=rid, id=mid, label=label, short=short, desc=desc, tags=list(tags), view=view, **kw))


ADD16 = HH8 + RL8
# repro (labels as report_v4/dashboard/build_data.py FAMS)
method("repro", "HH", "MA-SPO · 공개 코드식 업데이트", "MA-SPO 공개 코드식",
       "논문 저자가 공개한 코드와 같은 방식으로 지휘관을 3,000만 스텝(30M) 학습했습니다. 시드 1은 처음 학습한 지휘관입니다.",
       HH8[:1] + seeds("base_maspo_s", 30), paper="MA-SPO")
method("repro", "RL", "MA-SPO · RLlib식 업데이트", "MA-SPO RLlib식",
       "같은 MA-SPO를 Ray RLlib 방식으로 갱신했습니다. 두 기종의 지휘관이 각자 미니배치와 가치 함수(critic)를 씁니다.",
       seeds("base_maspo_rllib_s", 30), paper="MA-SPO")
method("repro", "PPO", "MA-PPO · 공개 코드식 업데이트", "MA-PPO 공개 코드식",
       "논문의 비교 모델 MA-PPO(SPO 대신 PPO 갱신)를 공개 코드식으로 학습했습니다.", seeds("base_mappo_s", 30), paper="MA-PPO")
method("repro", "PPO_RL", "MA-PPO · RLlib식 업데이트", "MA-PPO RLlib식",
       "MA-PPO를 RLlib식으로 학습했습니다.", seeds("base_mappo_rllib_s", 30), paper="MA-PPO")
method("repro", "MARS", "MA-MARS", "MA-MARS", "논문의 또 다른 비교 모델 MA-MARS입니다 (시드 1개).", ["mamars"])
method("repro", "FC", "FC-SPO (계층 없음)", "FC-SPO",
       "지휘관과 스킬로 나누지 않고 정책 하나로 학습한 비교 모델입니다. 논문에서도 0%입니다.", ["fcspo_v4"], paper="FC-SPO")
method("repro", "ABL", "요소 분리 실험", "요소 분리",
       "공개 코드식과 RLlib식의 두 차이(미니배치, 가치 함수) 중 하나만 바꿔 본 실험입니다 (시드 1, 각 1회).",
       ["base_maspo_rlmb_s1_30M", "base_maspo_rlcr_s1_30M"], paper="MA-SPO",
       variants={"base_maspo_rlmb_s1_30M": "정책별 미니배치만", "base_maspo_rlcr_s1_30M": "정책별 critic만"})
# 3v3 add-ons on the 16 paper-protocol MA-SPO commanders (labels follow the 11-17 explainer)
method("imp3", "SHIELD", "방패", "방패",
       "6초 뒤 고도가 2.8~9.7 km를 벗어날 것 같으면 잠시 조종을 넘겨받아 수평으로 되돌립니다 (전투기의 자동 지면 충돌 회피와 같은 생각).",
       ADD16, view="addon", cond="shield_own")
method("imp3", "SAFESK", "안전 기술", "안전 기술",
       "우리 팀의 공격 스킬만 안전 공격 스킬(300초 비행과 고도 유지 보상으로 더 학습한 스킬)로 바꿉니다.",
       ADD16, view="addon", cond="safe_own")
method("imp3", "SAFESHIELD", "안전 기술 + 방패", "안전 기술 + 방패", "두 장치를 함께 씁니다.", ADD16, view="addon", cond="safe_shield")
method("imp3", "GEO", "방패 + 경계 장치", "방패 + 경계 장치",
       "20초 뒤 위치가 지도 중심에서 37 km를 넘으면 기종에 맞춘 선회로 중심 쪽으로 돌립니다. 방패가 그 위에서 작동합니다.",
       ADD16, view="addon", cond="shield_geo", inc="shield_own")
method("imp3", "ALL3", "세 장치 모두", "세 장치 모두", "안전 기술 + 방패 + 경계 장치를 함께 씁니다.",
       ADD16, view="addon", cond="safe_shield_geo", inc="safe_shield")
method("imp3", "HYBRID", "혼합 지휘관", "혼합 지휘관",
       "학습한 선택을 쓰되, 3 km 안의 적이 뒤에서 겨누면 회피하고 4 km 밖에서는 공격 대신 추적하도록 규칙으로 덮습니다.",
       ADD16, view="addon", cond="hybrid")
method("imp3", "PLAN", "미리 보기 (시험 시점 계획)", "미리 보기",
       "결정마다 세 선택을 15초 앞까지 8번씩 시뮬레이션해 보고, 다른 선택이 확실히 나을 때만 바꿉니다 (Table I 3대3, 100판).",
       ADD16, view="plan")
method("imp3", "ENS", "지휘관 앙상블", "앙상블",
       "여러 지휘관의 선택 확률을 평균해 하나를 고릅니다(다수결도 시험). 다시 학습하지 않습니다.", [], view="ens")
method("imp3", "CONDOPP", "조건부 공격 상대 (강건성 확인)", "조건부 공격 상대",
       "상대 지휘관을 규칙(5 km 안의 적은 공격, 3 km 안에서 위협받으면 회피)으로 바꿔도 이기는지 봅니다. 장치가 아니라 시험입니다.",
       ADD16, view="addon", cond="condopp")
method("imp3", "S2", "방패를 켜고 학습", "방패 켜고 학습",
       "RLlib식 지휘관을 처음부터 방패를 켠 채로 학습했습니다. 카드의 Table I은 방패를 켠 평가이고, 끈 평가는 회색입니다.",
       [f"shield_rllib_s{i}_30M" for i in (1, 2, 3)], view="s2", paper="MA-SPO", curve_note="방패를 켠 평가")
# research extensions (report_v4/ext_summary.py arms); comparisons are same-seed
method("ext", "FTCTRL", "150초 대조군", "150초 대조군",
       "같은 시드의 RLlib식 기준 지휘관(30M)을 논문 설정(150초 전투, 논문 상대)으로 10M 더 학습했습니다. 다른 확장의 짝 비교 대상입니다.",
       seeds("ext_ftctrl_s", 40), paper="MA-SPO", comp=[["base_maspo_rllib_s{k}_30M", "출발점 (같은 시드 기준)"]],
       start=30)
method("ext", "FTCTRLH", "긴 전투 학습", "긴 전투",
       "기준 지휘관을 1,500초(1,000 스텝) 전투, 승패 보상, 판마다 바뀌는 탄약 한도로 10M 더 학습했습니다.",
       seeds("ext_ftctrlh_s", 40), paper="MA-SPO",
       comp=[["ext_ftctrl_s{k}_40M", "150초 대조군 (같은 시드)"], ["base_maspo_rllib_s{k}_30M", "출발점 (같은 시드 기준)"]], start=30)
method("ext", "FTPOOL", "다양한 상대 (150초)", "다양한 상대",
       "기준 지휘관을 판마다 바뀌는 상대(무작위 스크립트, 규칙 지휘관, 이전 지휘관 8개)와 150초 전투로 10M 더 학습했습니다.",
       seeds("ext_ftpool_s", 40), paper="MA-SPO",
       comp=[["ext_ftctrl_s{k}_40M", "150초 대조군 (같은 시드)"], ["base_maspo_rllib_s{k}_30M", "출발점 (같은 시드 기준)"]], start=30)
method("ext", "FTPOOLH", "긴 전투 + 다양한 상대", "긴 전투 + 다양한 상대",
       "긴 전투 학습에 다양한 상대를 함께 썼습니다 (10M 추가).", seeds("ext_ftpoolh_s", 40), paper="MA-SPO",
       comp=[["ext_ftctrlh_s{k}_40M", "긴 전투 대조군 (같은 시드)"], ["base_maspo_rllib_s{k}_30M", "출발점 (같은 시드 기준)"]], start=30)
method("ext", "OBS", "B2 관측 보강", "관측 보강",
       "지휘관 관측에 생존 비율, 남은 탄약, 6초 뒤 고도 여유, 지도 가장자리 여유 등 6개를 더해 처음부터 30M 학습했습니다.",
       seeds("ext_obs_s", 30), paper="MA-SPO", comp=[["base_maspo_rllib_s{k}_30M", "같은 시드 기준 (RLlib식)"]])
method("ext", "TGT", "B4 목표 선택", "목표 선택",
       "지휘관이 스킬과 함께 노릴 적(가장 가까운 적 또는 두 번째로 가까운 적)도 고르게 해 처음부터 30M 학습했습니다.",
       seeds("ext_tgt_s", 30), paper="MA-SPO", comp=[["base_maspo_rllib_s{k}_30M", "같은 시드 기준 (RLlib식)"]])
method("ext", "SCRATCH", "다양한 상대, 처음부터 (중단)", "처음부터 다양한 상대",
       "다양한 상대로 처음부터 학습한 첫 시도입니다. 싸움을 피하는 쪽으로 굳어 5~10M에서 멈췄습니다. 곡선의 회색은 같은 단계의 기준 지휘관입니다.",
       ["ext_pool_s1_5M", "ext_poolobs_s1_10M"], paper="MA-SPO", stopped=True, curve_only=True,
       comp=[["base_maspo_rllib_s1_30M", "RLlib식 기준 시드 1"]],
       variants={"ext_pool_s1_5M": "다양한 상대 · 시드 1", "ext_poolobs_s1_10M": "다양한 상대 + 관측 보강 · 시드 1"})
# earlier experiments (report_v4/dashboard/build_data.py FAMS 'tune' / 'ext'; XMARS, D1bMARS, D1bPPO, AMMO_D1B and the
# ablation names from report_v4/final_figures.py FAM and build_final.py)
method("prev", "C0", "C0 · 논문 설정으로 +5M", "C0",
       "논문 방식 지휘관(공개 코드식 시드 1)을 같은 설정으로 5M 더 학습한 대조군입니다.",
       ["fair_c0_s1_35M", "fair_c0_s2_35M", "fair_c0_s3_35M"], paper="MA-SPO")
method("prev", "C1", "C1 · 평가용 상대로 학습", "C1", "같은 지휘관을 평가와 같은 공격형 상대(70/20/10)로 5M 더 학습했습니다.",
       ["fair_c1_s1_35M", "fair_c1_s2_35M", "fair_c1_s3_35M"], paper="MA-SPO")
method("prev", "C2", "C2 · C1 + 1,000스텝 전투", "C2", "C1에 1,000스텝(1,500초) 전투를 더했습니다.",
       ["fair_c2_s1_35M", "fair_c2_s2_35M", "fair_c2_s3_35M"], paper="MA-SPO")
method("prev", "X", "X · C2 + 승패 보상", "X", "C2에 승패 보상을 더했습니다. 평가 상대로 학습했으므로 공정한 비교가 아닙니다.",
       ["x6_ftA30_35M", "x8_ftA30_s2_35M", "x10_ftA30_s3_35M"], paper="MA-SPO")
method("prev", "V1", "V1 · 혼합 상대 + 1,000스텝 + 승패 보상", "V1",
       "X와 같되 상대를 논문의 혼합형(40/40/20)으로 바꿔 공정하게 했습니다.",
       ["v1_ftA30_mixed_35M", "v1_ftA30_mixed_s2_35M", "v1_ftA30_mixed_s3_35M"], paper="MA-SPO")
method("prev", "D1a", "D1a · 상대 전략 무작위", "D1a",
       "1,000스텝 전투와 승패 보상에 더해, 판마다 상대 팀의 스킬 비율을 무작위로 뽑아 5M 더 학습했습니다 (제한 없음).",
       ["d1a_s1_35M", "d1a_s2_35M", "d1a_s3_35M"], paper="MA-SPO")
method("prev", "D1bFT", "D1b-FT · 상대 다양화, 미세조정", "D1b-FT",
       "D1a와 같되 공격 비율 50% 이하의 상대만 써서, Table I 상대(공격 70%)를 학습에서 보지 않게 했습니다 (5M 추가).",
       ["d1b_s1_35M", "d1b_s2_35M", "d1b_s3_35M"], paper="MA-SPO")
method("prev", "D1b", "D1b · 상대 다양화, 처음부터", "D1b",
       "같은 무작위 상대로 처음부터 30M 학습했습니다. 상대의 탄약 고갈과 자멸을 기다리는 꼼수가 드러났습니다.",
       ["d1b_scratch_s1_30M", "d1b_scratch_s2_30M", "d1b_scratch_s3_30M"], paper="MA-SPO")
method("prev", "D1bMARS", "MA-MARS + D1b", "MA-MARS + D1b",
       "D1b 설정(무작위 상대, 1,000스텝 전투, 승패 보상)을 MA-MARS 지휘관에 적용했습니다 (35M).",
       [f"d1b_mars_s{i}_35M" for i in (1, 2, 3)])
method("prev", "XMARS", "MA-MARS + X 방식", "MA-MARS + X",
       "X 설정(평가용 공격형 상대, 1,000스텝 전투, 승패 보상)으로 MA-MARS 지휘관을 5M 더 학습했습니다.",
       ["x7_ftMARS30_35M", "x13_ftMARS30_s2_35M", "x14_ftMARS30_s3_35M"])
method("prev", "D1bPPO", "MA-PPO + D1b (처음부터)", "MA-PPO + D1b",
       "D1b 설정으로 MA-PPO를 처음부터 30M 학습했습니다.", [f"d1b_ppo_scratch_s{i}_30M" for i in (1, 2, 3)], paper="MA-PPO")
method("prev", "AMMO", "탄약 무제한으로 학습", "탄약 무제한 학습",
       "연사 한도 없이(1,000회) 논문 설정으로 처음부터 학습했습니다. 카드의 Table I은 연사 10회 평가입니다.",
       seeds("base_maspo_ammo1000_s", 30, 3), paper="MA-SPO", curve_note="탄약 무제한 평가", ammo_trained=True)
method("prev", "AMMOD1B", "탄약 무제한 학습: D1b", "탄약 무제한 D1b",
       "D1b 설정으로 처음부터 탄약 무제한(연사 1,000회) 학습했습니다. 카드의 Table I은 연사 10회 평가입니다.",
       ["d1b_ammo1000_s1_30M"], paper="MA-SPO", curve_note="탄약 무제한 평가", ammo_trained=True)
method("prev", "AMMORAND", "탄약 규칙 무작위화 (D1b 설정)", "탄약 무작위화",
       "판마다 연사 한도를 5·10·20·50·1,000회 중 하나로 바꿔 D1b 설정으로 처음부터 학습했습니다.",
       seeds("d1b_ammorand_s", 30, 3), paper="MA-SPO")
method("prev", "SAFE", "안전 스킬로 재학습", "안전 스킬 재학습",
       "안전 공격 스킬(300초 비행, 고도 유지 보상) 위에서 지휘관을 논문 설정으로 처음부터 다시 학습했습니다.",
       seeds("safe_maspo_s", 30, 3), paper="MA-SPO", comp=[["{hh}", "같은 시드 공개 코드식"]])

PAPER = {"MA-SPO": [90, 87, 83], "MA-PPO": [88, 82, 80], "FC-SPO": [0, 0, 0]}     # thesis/common.py PAPER_WDL wins
COND_LAB = {"none": "장치 없음", "shield_own": "방패", "safe_own": "안전 기술", "safe_shield": "안전 기술 + 방패",
            "shield_geo": "방패 + 경계 장치", "safe_shield_geo": "안전 기술 + 방패 + 경계 장치",
            "shield_fence": "방패 + 경계 규칙 (34 km)", "safe_shield_fence": "안전 기술 + 방패 + 경계 규칙",
            "hybrid": "혼합 지휘관", "hybrid_shield": "혼합 지휘관 + 방패", "condopp": "조건부 공격 상대",
            "condopp_shield": "조건부 공격 상대 + 방패"}


def seed_of(tag):
    m = re.search(r"_s(\d+)(?:_|$)", tag)
    return int(m.group(1)) if m else 1


def hh_tag(k):
    return "maspo" if k == 1 else f"base_maspo_s{k}_30M"


def comp_tags(m, tag):
    k = seed_of(tag)
    return [[c.format(k=k, hh=hh_tag(k)), lab] for c, lab in m.get("comp", [])]


# ---------------------------------------------------------------- per-commander metrics
def crossplay_ext(tag):
    """win % against the held-out commanders (HH5-8, RL5-8), the league (HH1-4, RL1-4) and the script (ext_summary.py)"""
    try:
        pairs = json.load(open(os.path.join(R, "ext", f"xp_{tag}.json")))["pairs"]
    except (OSError, ValueError, KeyError):
        return None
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
    return {k: round(st.mean(v), 1) for k, v in grp.items() if v}


XP_OLD = {}
try:
    _x = json.load(open(os.path.join(BASE, "report_v4", "crossplay.json")))
    for pid, path in _x["config"]["participants"].items():
        if path.startswith("runs_hier"):
            XP_OLD[os.path.basename(path)] = {"id": pid, "elo": round(_x["bt_elo"][pid], 1),
                                              "score": round(100 * _x["avg_score"][pid], 1), "n": len(_x["bt_elo"])}
except (OSError, ValueError, KeyError):
    pass

# 11-21 the planner in JSBSim battles: paired test and stored-battle check per commander tag from the jsbsim block of
# report_v4/plan_summary.json (run report_v4/plan_summary.py first; W/D/L are read from the result files below)
PLAN_JSB = {}
try:
    PLAN_JSB = {r["tag"]: r for r in json.load(open(os.path.join(BASE, "report_v4", "plan_summary.json")))
                .get("jsbsim", {}).get("per_commander", [])}
except (OSError, ValueError, KeyError):
    pass


def plan_jsb(tag):
    """the planner in JSBSim (results_v4/plan_jsbsim/<tag>_off|h10k8z1_100_3v3.json, the same 100 Table I 3v3 battles):
    {"off": rec, "on": rec + [changed %], "p": McNemar p, "fp": Fisher p, "same": [identical to stored, paired],
    "shot": [our shoot-downs per battle off, on]}; p / fp / same / shot only once plan_summary.py has the commander"""
    off, on = summ(f"{R}/plan_jsbsim/{tag}_off_100_3v3.json"), summ(f"{R}/plan_jsbsim/{tag}_{PLAN_CFG}_100_3v3.json")
    if not (off and on and rec(off) and rec(on)):
        return None
    o, p = rec(off), rec(on)
    p.append(None if on.get("changed_share") is None else round(100 * on["changed_share"], 1))
    out = {"off": o, "on": p}
    r = PLAN_JSB.get(tag)
    if r:
        out.update(p=r["mcnemar_p"], fp=r["fisher_p"], shot=[r["off"]["shot"], r["plan"]["shot"]],
                   same=[r["stored"]["identical"], r["stored"]["paired"]] if r.get("stored") else None)
    return out


def plan_pair(prefix, cond):
    """(off, plan) Table I 3v3 summaries of one commander (plan_summary.py pair(); RL s3 pilot files carry no condition)"""
    if cond in ("hit05", "oppcpu"):
        off = summ(f"{PLAN}/{prefix}_none_off_100_3v3.json") or summ(f"{PLAN}/{prefix}_off_100_3v3.json")
        return off, summ(f"{PLAN}/{prefix}_none_{PLAN_CFG}_{cond}_100_3v3.json")
    off, pl = summ(f"{PLAN}/{prefix}_{cond}_off_100_3v3.json"), summ(f"{PLAN}/{prefix}_{cond}_{PLAN_CFG}_100_3v3.json")
    if cond == "none":
        off = off or summ(f"{PLAN}/{prefix}_off_100_3v3.json")
        pl = pl or summ(f"{PLAN}/{prefix}_{PLAN_CFG}_100_3v3.json")
    return off, pl


def curve(name, upto=None):
    pts = []
    for s in STAGES:
        if upto is not None and s > upto:
            continue
        v = summ(f"{R}/table1_jax_x_{name}_{s}M_3v3.json")
        if v:
            pts.append([s, round(100 * v["win"], 1)])
    return pts


def metrics(tag, fid, ammo_trained=False):
    name, final = split_tag(tag)
    c = {"kind": "cmd", "tag": tag, "name": name, "seed": seed_of(tag), "fam": fid, "final": final}
    if ammo_trained:
        c["a10"] = 1
    t1 = {}
    for n in SIZES:
        if ammo_trained:        # trained with unlimited ammunition: its table1 files are the unlimited evaluation
            j, s = rec(summ(f"{R}/ammo10_jax_{tag}_{n}v{n}.json")), None
        else:
            j, s = rec(summ(jax_t1(tag, n))), rec(summ(jsb_t1(tag, n)))
        if j or s:
            t1[str(n)] = {k: v for k, v in (("j", j), ("s", s)) if v}
    if t1:
        c["t1"] = t1
    inf = {str(n): rec(summ(jax_t1(tag, n) if ammo_trained else f"{R}/ammo1000_jax_{tag}_{n}v{n}.json")) for n in SIZES}
    if fid == "S2":             # shield-trained: Table I above is with the shield; the same 1000 battles without it
        nos = {str(n): rec(summ(f"{IMP}/stage2_noshield_{tag}_{n}v{n}.json")) for n in SIZES}
        if any(nos.values()):
            c["t1n"] = {k: v for k, v in nos.items() if v}
    if any(inf.values()):
        c["inf"] = {k: v for k, v in inf.items() if v}
    ho = {}
    for stg in ("uniform", "defensive"):
        for n in (3, 5):
            v = rec(summ(f"{R}/table1heldout_jax_{tag}_{stg}_{n}v{n}.json"))
            if v:
                ho[f"{stg}_{n}"] = v
    for n in SIZES:
        v = rec(summ(f"{R}/table1mixed_jax_{tag}_{n}v{n}.json"))
        if v:
            ho[f"mixed_{n}"] = v
    if ho:
        c["ho"] = ho
    fr = {k: rec(summ(f"{R}/fresh_jax_{tag}_{k}.json")) for k in FRESH}
    if any(fr.values()):
        c["fr"] = {k: v for k, v in fr.items() if v}
    imp = {k: rec(summ(f"{IMP}/{k}_{tag}_3v3.json")) for k in IMP_CONDS}
    if any(imp.values()):
        c["imp"] = {k: v for k, v in imp.items() if v}
    imps = {}
    for jc, ic in JSB_CONDS.items():
        v = rec(summ(f"{R}/table1_jsbsim_{jc}_{tag}_3v3.json"))
        if v:
            imps[ic] = v
    if imps:
        c["imps"] = imps
    plan = {}
    for cond in ("none", "condopp", "seed778", "ammo1000", "safe_shield_geo", "hit05", "oppcpu"):
        off, pl = plan_pair(tag, cond)
        if off and pl:
            o, p = rec(off), rec(pl)
            p.append(None if pl.get("changed_share") is None else round(100 * pl["changed_share"], 1))
            plan[cond] = {"off": o, "on": p}
    if plan:
        c["plan"] = plan
    pj = plan_jsb(tag)                       # planner JSBSim check (11-21, tests/plan_hier_jsbsim.py)
    if pj:
        c["planj"] = pj
    xp = crossplay_ext(tag)
    if xp:
        c["xp"] = xp
    if tag in XP_OLD:
        c["elo"] = XP_OLD[tag]
    if tag not in ROOT_TAGS:
        cv = curve(name, final)
        if cv:
            c["curve"] = cv
    return c


# ---------------------------------------------------------------- status
def status(c, m, siblings_jsb):
    tag, name, final = c["tag"], c["name"], c["final"]
    have = bool(c.get("t1", {}).get("3", {}).get("j"))
    run = RUN_NAMES.get(name)
    q = QUEUE_NAMES.get(name)
    step = meta_step(name) if tag not in ROOT_TAGS else None
    if step is not None:
        c["step"] = step
    if q:
        c["qpos"] = q[0]
    if m.get("stopped"):
        c["st"] = "stopped"
        return
    if have:
        miss = []
        if not c["t1"].get("10", {}).get("j"):
            miss.append("JAX 10대10")
        if siblings_jsb and not c["t1"].get("3", {}).get("s"):
            miss.append("JSBSim")
        if m["id"] == "RL" and XP_BASE_QUEUED and c["seed"] <= 8 and "xp" not in c:
            miss.append("교차 대전")
        c["st"] = "eval" if (run or [x for x in miss if x != "교차 대전"]) else "done"
        if miss:
            c["miss"] = miss
    elif run:
        c["st"] = "train"
        c["since"], c["where"] = run["since"], run["where"]
        c["target"], c["start"] = run["cmd"][1], run["cmd"][2]
    elif q:
        c["st"] = "queued"
        c["target"], c["start"] = q[1][1], q[1][2]
    elif step is not None:
        c["st"] = "stopped"
        c["target"] = final
    else:
        c["st"] = "none"


# ---------------------------------------------------------------- replays
def replays():
    """the replay job rewrites manifest.json after every video: retry a read that lands mid-write"""
    man = None
    for attempt in range(4):
        try:
            man = json.load(open(os.path.join(REP, "manifest.json")))
            break
        except OSError:
            return {}, {}
        except ValueError:
            time.sleep(1.0)
    if not man:
        return {}, {}
    items = man.get("items") or {}
    head = {k: man.get(k) for k in ("battle_seed", "renderer") if man.get(k) is not None}
    return items, head


def replay_of(items, tag):
    """the replay of a commander: manifest key = export name (hh_runs_v4/hier_<key>), JSB_ALIAS for X / V1 / X-MARS;
    always published as videos/<tag>.mp4 so the page can name it from the tag"""
    it = items.get(tag) or items.get(JSB_ALIAS.get(tag, "")) or (items.get("base_maspo_s1_30M") if tag == "maspo" else None)
    if not it:
        return None
    out = {"st": it.get("status") or "pending"}
    v = it.get("video") or f"videos/{tag}.mp4"
    as_name = f"videos/{tag}.mp4"
    path = os.path.join(REP, v)
    if out["st"] == "done":
        if not os.path.exists(path):
            out["st"] = "pending"
        elif os.path.getsize(path) > FILE_LIMIT:
            out["st"], out["big"] = "pending", round(os.path.getsize(path) / 2 ** 20, 1)
        else:
            out["v"], out["b"], out["path"] = as_name, os.path.getsize(path), path
    r = it.get("result") or {}
    keep = {"outcome": "o", "t": "t", "steps": "n", "kills": "k", "red_crashes": "rc", "blue_shot_down": "bs",
            "blue_crashes": "bc", "time_up": "tu", "seed": "seed"}
    if r:
        out["r"] = {short: r[k] for k, short in keep.items() if r.get(k) is not None}
        if "o" not in out["r"] and r.get("result"):
            out["r"]["o"] = r["result"]
    for k, short in (("speed", "sp"), ("table1_match", "m"), ("battle_seed", "seed")):
        if it.get(k) is not None:
            out[short] = it[k]
    if out["st"] == "failed" and it.get("note"):
        out["err"] = str(it["note"])[:200]          # the replay job writes English notes; shown only for failures
    return out


# ---------------------------------------------------------------- ensemble groups
def ensemble():
    groups = [("ALL16", "16개 모두 (확률 평균)", ADD16), ("ALL16vote", "16개 모두 (다수결)", ADD16),
              ("HH8", "공개 코드식 8개", HH8), ("RL8", "RLlib식 8개", RL8),
              ("RL4a", "RLlib식 시드 1~4", RL8[:4]), ("RL4b", "RLlib식 시드 5~8", RL8[4:])]
    out = []
    for gid, lab, members in groups:
        g = {"id": gid, "label": lab, "members": members, "cond": {}, "t1": {}}
        for cond in ("none", "safe_shield_geo", "condopp", "condopp_shield"):
            e = rec(summ(f"{ENS}/{gid}_{cond}.json"))
            mem = [rec(summ(f"{IMP}/{cond}_{t}_3v3.json")) for t in members]
            mem = [x[0] for x in mem if x]
            if e:
                g["cond"][cond] = {"e": e, "mean": round(st.mean(mem), 1) if mem else None,
                                   "max": max(mem) if mem else None, "k": len(mem), "beat": sum(e[0] > x for x in mem)}
        for n in SIZES:
            e = rec(summ(f"{ENS}/{gid}_table1_{n}v{n}.json"))
            mem = [rec(summ(jax_t1(t, n))) for t in members]
            mem = [x[0] for x in mem if x]
            if e:
                g["t1"][str(n)] = {"e": e, "mean": round(st.mean(mem), 1) if mem else None,
                                   "max": max(mem) if mem else None, "k": len(mem), "beat": sum(e[0] > x for x in mem)}
        if gid == "ALL16":
            e = rec(summ(f"{ENS}/seed778/ALL16_none.json"))
            mem = [rec(summ(p)) for p in glob.glob(f"{ENS}/seed778/member_*.json")]
            mem = [x[0] for x in mem if x]
            if e:
                g["s778"] = {"e": e, "mean": round(st.mean(mem), 1) if mem else None, "max": max(mem) if mem else None,
                             "k": len(mem), "beat": sum(e[0] > x for x in mem)}
        if g["cond"] or g["t1"]:
            out.append(g)
    return out


# ---------------------------------------------------------------- build
def main():
    now = datetime.datetime.now()
    items, rhead = replays()
    cmds = {}
    for m in METHODS:
        for tag in m["tags"]:
            if tag not in cmds:
                cmds[tag] = metrics(tag, m["id"], m.get("ammo_trained", False))
        for k, lab in m.get("comp", []):         # comparison commanders always get a record
            for tag in m["tags"]:
                ct = k.format(k=seed_of(tag), hh=hh_tag(seed_of(tag)))
                if ct not in cmds:
                    cmds[ct] = metrics(ct, m["id"])
    # status: a JSBSim result is expected when a finished sibling in the same method has one
    owner = {}
    for m in METHODS:
        if m["view"] in ("addon", "plan", "ens"):
            continue
        jsb = any(cmds[t].get("t1", {}).get("3", {}).get("s") for t in m["tags"])
        for t in m["tags"]:
            if t not in owner:
                owner[t] = m
                cmds[t]["fam"] = m["id"]
                status(cmds[t], m, jsb)
    for t, c in cmds.items():
        if "st" not in c:
            status(c, {"id": c["fam"]}, False)
    for m in METHODS:
        if m.get("variants"):
            for t, lab in m["variants"].items():
                cmds[t]["variant"] = lab
        if m.get("comp"):
            m["comps"] = {t: comp_tags(m, t) for t in m["tags"]}
        if m.get("start"):
            for t in m["tags"]:
                cmds[t]["from"] = f"base_maspo_rllib_s{seed_of(t)}_30M"
    # replays
    pub_videos = []
    for t, c in cmds.items():
        rp = replay_of(items, t)
        if rp:
            path = rp.pop("path", None)
            c["rep"] = rp
            if path:
                pub_videos.append({"as": rp["v"], "path": path, "bytes": rp["b"]})
    # drop commanders that neither exist nor are planned
    shown = {t for m in METHODS for t in m["tags"]}
    for m in METHODS:
        m["tags"] = [t for t in m["tags"] if cmds[t]["st"] != "none"]
        for t in list(m.get("comps", {})):
            if t not in m["tags"]:
                del m["comps"][t]
    counts = {}
    for t in shown:
        s = cmds[t]["st"]
        counts[s] = counts.get(s, 0) + 1
    counts["replay_done"] = sum(1 for t in shown if cmds[t].get("rep", {}).get("st") == "done")
    counts["replay_failed"] = sum(1 for t in shown if cmds[t].get("rep", {}).get("st") == "failed")
    big = [t for t in shown if cmds[t].get("rep", {}).get("big")]
    counts["total"] = sum(1 for t in shown if cmds[t]["st"] != "none")
    pls = {}
    try:
        p = json.load(open(os.path.join(BASE, "report_v4", "plan_summary.json")))
        pls = {"main": p.get("main"), "rule": p.get("rule_opponent")}
        if (p.get("jsbsim", {}).get("main") or {}).get("k"):              # 11-21 planner JSBSim check totals
            pls["jsb"] = dict(p["jsbsim"]["main"], pending=p["jsbsim"].get("pending", []))
    except (OSError, ValueError):
        pass
    running = []
    for r in RUNNING:
        e = {"since": r["since"], "where": r["where"]}
        if r["cmd"]:
            e["name"] = r["cmd"][0]
            e["step"], e["target"], e["start"] = meta_step(r["cmd"][0]), r["cmd"][1], r["cmd"][2]
        else:
            e["job"] = r["job"][:80]
        running.append(e)
    queue = []
    for j in QUEUE:
        cc = job_commander(j)
        queue.append({"name": cc[0], "target": cc[1]} if cc else {"job": "기준 지휘관 교차 대전 (RLlib식 8개)"
                      if "job_ext_xp_base.sh" in j else j[:80]})
    meta = {"kind": "meta", "updated": now.strftime("%Y-%m-%d %H:%M"), "paper": PAPER, "cond_label": COND_LAB,
            "research": [{"id": rid, "label": lab, "desc": desc, "methods": [m["id"] for m in METHODS if m["research"] == rid]}
                         for rid, lab, desc in RESEARCH],
            "methods": {m["id"]: {k: v for k, v in m.items() if k not in ("variants", "comp")} for m in METHODS},
            "ens": ensemble(), "plan": pls, "running": running, "queue": queue, "counts": counts, "replay": rhead}
    order = []
    for m in METHODS:
        for t in m["tags"] + [ct for cs in m.get("comps", {}).values() for ct, _ in cs]:
            if t not in order:
                order.append(t)
    with open(os.path.join(HERE, "data.json"), "w") as f:
        f.write("[\n" + json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
        for t in order:
            f.write(",\n" + json.dumps(cmds[t], ensure_ascii=False, separators=(",", ":")))
        f.write("\n]\n")
    tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    open(os.path.join(HERE, "index.html"), "w", encoding="utf-8").write(tpl.replace("__BUILD__", meta["updated"]))
    # publish list: page, data, finished videos; batches under 64 MiB and 256 files per call
    pub = [{"as": "index.html", "path": os.path.join(HERE, "index.html")},
           {"as": "data.json", "path": os.path.join(HERE, "data.json")}]
    vids = sorted(pub_videos, key=lambda v: order.index(v["as"][7:-4]) if v["as"][7:-4] in order else 10 ** 6)
    json.dump(pub + [{"as": v["as"], "path": v["path"]} for v in vids],
              open(os.path.join(HERE, "publish_list.json"), "w"), indent=1)
    lim, batches, cur, size = 60 * 2 ** 20, [], list(pub), sum(os.path.getsize(p["path"]) for p in pub)
    for v in vids:
        if cur and (size + v["bytes"] > lim or len(cur) >= 250):
            batches.append(cur)
            cur, size = [], 0
        cur.append({"as": v["as"], "path": v["path"]})
        size += v["bytes"]
    if cur:
        batches.append(cur)
    json.dump(batches, open(os.path.join(HERE, "publish_batches.json"), "w"), indent=1)
    # report
    print(f"{counts['total']} commanders shown ({', '.join(f'{k} {v}' for k, v in sorted(counts.items()) if k not in ('total',))})")
    for rid, lab, _ in RESEARCH:
        print(f"== {lab}")
        for m in METHODS:
            if m["research"] != rid:
                continue
            sts = [cmds[t]["st"] for t in m["tags"]]
            summary = ", ".join(f"{s} {sts.count(s)}" for s in ("done", "eval", "train", "queued", "stopped") if sts.count(s))
            w = [cmds[t]["t1"]["3"]["j"][0] for t in m["tags"] if cmds[t].get("t1", {}).get("3", {}).get("j")]
            print(f"   {m['id']:10s} {len(m['tags']):3d} ({summary})" + (f"  3v3 JAX mean {st.mean(w):.1f}" if w else ""))
    unshown = sorted(k for k in items if k not in cmds and k not in {JSB_ALIAS.get(t) for t in cmds})
    if unshown:
        print(f"manifest items without a dashboard commander: {', '.join(unshown)}")
    vb = sum(v["bytes"] for v in vids)
    print(f"replays: {counts['replay_done']} ready ({vb / 2 ** 20:.0f} MiB), {counts['replay_failed']} failed; "
          f"publish: {len(pub) + len(vids)} files in {len(batches)} batch(es)")
    if big:
        print(f"WARNING {len(big)} replay(s) over {FILE_LIMIT // 2 ** 20} MiB left out (shown as pending): " + ", ".join(big))
    print(f"running {len(RUNNING)}, queued {len(QUEUE)}; data.json {os.path.getsize(os.path.join(HERE, 'data.json')) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
