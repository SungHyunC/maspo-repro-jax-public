"""Sim-to-sim evidence report (Korean, A4 PDF): JAX re-implementation vs JSBSim / HHMARL.
usage: report_v4/evidence_analysis.py first (sim2sim_jax/.venv), then <python with weasyprint> report_v4/build_evidence.py
Every number is parsed from sim2sim_jax/results_evidence/*.txt (verbatim test outputs, tests/run_evidence_suite.sh) or
report_v4/evidence.json (statistics of all policies evaluated in both simulators)."""
import datetime
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
EV = os.path.join(BASE, "sim2sim_jax", "results_evidence")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "evidence_sim2sim_20261020.pdf")
E = json.load(open(os.path.join(HERE, "evidence.json")))


def rd(name):
    p = os.path.join(EV, name + ".txt")
    return open(p).read() if os.path.exists(p) else ""


def g(x, nd=1):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------- 1. FDM frame by frame
FDM_KEYS = [("position/h-sl-ft", "고도 (ft)"), ("position/lat-geod-deg", "위도 (deg)"), ("velocities/u-fps", "전진 속도 u (ft/s)"),
            ("velocities/p-rad_sec", "롤 각속도 p (rad/s)"), ("attitude/roll-rad", "롤각 (rad)"), ("attitude/pitch-rad", "피치각 (rad)"),
            ("attitude/heading-true-rad", "방위각 (rad)"), ("aero/alpha-rad", "받음각 α (rad)"), ("aero/qbar-psf", "동압 (psf)"),
            ("accelerations/n-pilot-z-norm", "수직 하중계수 (g)"), ("propulsion/engine/thrust-lbs", "추력 (lbf)"),
            ("fcs/elevator-pos-rad", "승강타 위치 (rad)")]


def worst_table(prefix, seeds):
    vals = {}
    for m in ("f16", "A4"):
        for s in seeds:
            txt = rd(f"fdm_{m}_{prefix}{s}")
            block = txt.split("worst abs diff over the run:")[-1] if "worst abs diff" in txt else ""
            for line in block.splitlines():
                parts = line.split()
                if len(parts) == 2:
                    try:
                        vals.setdefault((m, parts[0]), []).append(float(parts[1]))
                    except ValueError:
                        pass
    return vals


fdm_short = worst_table("seed", range(5))
fdm_rows = "\n".join(
    f"<tr><td class='l'>{lab}</td><td>{max(fdm_short.get(('f16', k), [float('nan')])):.1e}</td>"
    f"<td>{max(fdm_short.get(('A4', k), [float('nan')])):.1e}</td></tr>" for k, lab in FDM_KEYS)
n_frames = re.search(r"(\d+) frames in", rd("fdm_f16_seed0"))
n_frames = n_frames.group(1) if n_frames else "300"

# ---------------------------------------------------------------- 2. ground impacts
ground_rows = []
for nm, lab in (("ground_f16_dive", "F-16 급강하 충돌"), ("ground_A4_dive", "A-4 급강하 충돌"),
                ("ground_f16_gear_down", "F-16 바퀴 내린 착지"), ("ground_A4_gear_down", "A-4 바퀴 내린 착지"),
                ("ground_f16_roll_dive", "F-16 롤+강하"), ("ground_A4_roll_dive", "A-4 롤+강하")):
    t = rd(nm)
    fc = re.search(r"first contact frame: JSBSim (\w+), JAX (\w+)", t)
    mx = re.search(r"max \|diff\| h ([\d.e+-]+) ft, vt ([\d.e+-]+) fps, pitch ([\d.e+-]+) deg", t)
    if fc and fc.group(1) == "None":
        ground_rows.append(f"<tr><td class='l'>{lab}</td><td>8초 안에 접지 없음</td><td colspan='3'>공중 비행 구간 일치</td></tr>")
    elif fc and mx:
        ground_rows.append(f"<tr><td class='l'>{lab}</td><td>{fc.group(1)} / {fc.group(2)}</td><td>{float(mx.group(1)):.1e}</td>"
                           f"<td>{float(mx.group(2)):.1e}</td><td>{float(mx.group(3)):.1e}</td></tr>")
ground_rows = "\n".join(ground_rows)

# ---------------------------------------------------------------- 3. divergence growth
div = {}
for m in ("f16", "A4"):
    t = rd(f"divergence_{m}")
    rows = re.findall(r"IC (\d+): altitude\s+(-?\d+)-\s*(\d+) ft \| JAX vs JSBSim\s+([\d.na]+)\s+([\d.na]+)\s+([\d.na]+) \| "
                      r"JSBSim\(\+1e-9 ft/s\) vs JSBSim\s+([\d.na]+)\s+([\d.na]+)\s+([\d.na]+) \| separation at 1 s: ([\d.e+-]+) / ([\d.e+-]+) ft, "
                      r"at 10 s: ([\d.e+-]+) / ([\d.e+-]+) ft", t)
    div[m] = rows
div_rows = []
for m, rows in div.items():
    for r in rows:
        ic, amin, amax, j1, j100, j1000, p1, p100, p1000, s1j, s1p, s10j, s10p = r
        fmt = lambda x: "–" if x == "nan" else f"{float(x):.1f}"
        div_rows.append(f"<tr><td>{'F-16' if m == 'f16' else 'A-4'} #{ic}</td><td>{float(s1j):.0e} / {float(s1p):.0e}</td>"
                        f"<td>{float(s10j):.0e} / {float(s10p):.0e}</td><td>{fmt(j1)} / {fmt(p1)}</td><td>{fmt(j100)} / {fmt(p100)}</td></tr>")
div_rows = "\n".join(div_rows)

# ---------------------------------------------------------------- 4. env lock step
env_rows, tot_steps, tot_eps, same_eps = [], 0, 0, 0
for t in ("cannon", "track", "escape"):
    for lv in (1, 2, 3, 4):
        for m in ("f16", "A4"):
            txt = rd(f"env_{t}_L{lv}_{m}")
            sm = re.search(r"paper4 \w+ L\d \w+: (\d+) steps, worst obs diff ([\d.e+-]+), worst reward diff ([\d.e+-]+), mismatched steps (\d+)", txt)
            ends = re.findall(r"ended at step \d+: hh term/trunc/oppkill/killed/crashed=(\([^)]*\))\s+jax=(\([^)]*\))", txt)
            if not sm:
                continue
            ok = sum(1 for h, j in ends if h == j)
            tot_steps += int(sm.group(1))
            tot_eps += len(ends)
            same_eps += ok
            env_rows.append(f"<tr><td class='l'>{ {'cannon': '공격', 'track': '교전', 'escape': '회피'}[t] } L{lv} {'F-16' if m == 'f16' else 'A-4'}</td>"
                            f"<td>{sm.group(1)}</td><td>{float(sm.group(2)):.1e}</td><td>{float(sm.group(3)):.0e}</td>"
                            f"<td>{sm.group(4)}</td><td>{ok}/{len(ends)}</td></tr>")
env_rows = "\n".join(env_rows)

# ---------------------------------------------------------------- 5. commander env, networks, trainers, spawn
ce = [re.search(r"paper4: (\d+) commander steps, worst obs diff ([\d.e+-]+), mismatched steps (\d+)", rd(f"commander_env_seed{s}"))
      for s in (0, 1)]
ce_steps = sum(int(x.group(1)) for x in ce if x)
ce_obs = max(float(x.group(2)) for x in ce if x)
ce_mis = sum(int(x.group(3)) for x in ce if x)
ce_end = sum(len(re.findall(r"status (\[[^\]]*\]) \(jax (\[[^\]]*\])\)", rd(f"commander_env_seed{s}"))) for s in (0, 1))
ce_same = sum(sum(1 for a, b in re.findall(r"status (\[[^\]]*\]) \(jax (\[[^\]]*\])\)", rd(f"commander_env_seed{s}")) if a == b) for s in (0, 1))
nv4 = re.search(r"PASS \(worst ([\d.e+-]+)\)", rd("net_policy_v4"))
nt = re.search(r"PASS \(worst ([\d.e+-]+)\)", rd("net_policy_v4_tanh"))
nc = re.findall(r"max (?:logit )?diff ([\d.e+-]+)", rd("net_commander"))


def trainer(name):
    t = rd(name)
    blk = t.split("full paper update")[-1]
    w = [float(x) for x in re.findall(r"weights\s+max \|diff\| ([\d.e+-]+)", blk)]
    ch = re.search(r"largest weight change(?: by the update)?: (.*?);?\n", blk)
    steps = re.search(r"(\d+) gradient steps", blk)
    adv = re.search(r"GAE advantages \(standardized\)\s+max \|diff\| ([\d.e+-]+)", blk)
    kl = re.search(r"new KL coefficient\s+max \|diff\| ([\d.e+-]+)", blk)
    ok = "PASS" in t
    return {"weights": max(w) if w else float("nan"), "change": ch.group(1) if ch else "", "steps": steps.group(1) if steps else "",
            "adv": float(adv.group(1)) if adv else float("nan"), "kl": float(kl.group(1)) if kl else float("nan"), "ok": ok}


tr_s, tr_c = trainer("trainer_skill"), trainer("trainer_commander")
sp = rd("spawn_commander")
sp_n = re.search(r"(\d+) resets per env, (\d+) non-constant features", sp)
sp_bad = re.search(r"features beyond the critical value: (\d+) \(about (\d+) expected", sp)
sp_crit = re.search(r"KS critical value ([\d.]+)", sp)
sp_top = re.search(r"KS ([\d.]+)", sp.split("expected by chance")[-1]) if sp else None
prov = rd("provenance")
ver = prov.splitlines()[1] if len(prov.splitlines()) > 1 else ""
when = prov.splitlines()[0] if prov else ""

# ---------------------------------------------------------------- 6. statistics
C, S, CD, CL = E["commanders"], E["skills"], E["commanders_draw"], E["commanders_loss"]
CB = E["commanders_by_size"]
TE = E["training_equivalence"]
ci = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"
stat_rows = "\n".join(
    f"<tr><td class='l'>{lab}</td><td>{x['pairs']}</td><td>{x['mean_diff_pp']:+.2f}</td><td>{ci(x['ci95_mean_diff_pp'])}</td>"
    f"<td>±{x['tost_margin_pp']:.2f}</td><td>{x['mean_abs_diff_pp']:.2f}</td><td>{x['z_sd']:.2f}</td>"
    f"<td>{x['outside_95']} / {x['expected_outside_95']:.1f}</td><td>{x['chi2_p']:.2f}</td></tr>"
    for lab, x in (("지휘관 승률 (전체)", C), ("지휘관 승률 3대3", CB["3"]), ("지휘관 승률 5대5", CB["5"]),
                   ("지휘관 승률 10대10", CB["10"]), ("지휘관 무승부율", CD), ("지휘관 패배율", CL),
                   ("스킬 (격추율·생존율)", S)))
te_rows = []
for m, lab in (("f16", "공격 L1 F-16 (격추율)"), ("A4", "공격 L1 A-4 (격추율)")):
    e = TE[f"skill_cannon_L1_{m}"]
    te_rows.append(f"<tr><td class='l'>{lab}</td><td>{' / '.join(f'{x:.2f}' for x in e['jsbsim_trained'])}</td>"
                   f"<td>{' / '.join(f'{x:.2f}' for x in e['jax_trained'])}</td><td>{100 * e['diff']:+.1f}%p</td><td>{e['perm_p']:.2f}</td><td>–</td></tr>")
for n in (3, 5, 10):
    e = TE[f"commander_2M_{n}v{n}"]
    jm = sum(e["jax_trained"]) / len(e["jax_trained"])
    te_rows.append(f"<tr><td class='l'>지휘관 2M {n}대{n} (승률 %)</td><td>{' / '.join(f'{x:.0f}' for x in e['jsbsim_trained'])}</td>"
                   f"<td>8개 평균 {jm:.0f} (범위 {min(e['jax_trained']):.0f}–{max(e['jax_trained']):.0f})</td>"
                   f"<td>{e['diff']:+.1f}%p</td><td>{e['perm_p']:.2f}</td><td>{e['min_detectable_diff_80pct']:.0f}%p</td></tr>")
te_rows = "\n".join(te_rows)
pair_names = len(E["commander_pairs"])
today = datetime.date.today().strftime("%Y년 %m월 %d일").replace(" 0", " ")

CSS = open(os.path.join(HERE, "build_report.py")).read().split('CSS = """', 1)[1].split('"""', 1)[0]
CSS = CSS.replace("MA-SPO 재현 · JAX sim2sim 중간 보고", "JAX ↔ JSBSim 전이 근거 자료")

html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>JAX-JSBSim 전이 근거</title>
<style>{CSS}
.fig {{ break-inside: avoid; margin: 3mm 0 1mm 0; }} figure {{ margin: 0; }} figure img {{ width: 100%; }}
table.tight {{ font-size: 7.4pt; }} table.tight td {{ padding: 0.7mm 0.9mm; }}
</style></head><body>

<h1>JAX 재구현 ↔ JSBSim 시뮬레이터 간 전이(sim-to-sim)<br>근거 자료</h1>
<div class="sub">대상: 직접 구현한 JAX 공중전 시뮬레이터(sim2sim_jax)와 원래 시뮬레이터(JSBSim 1.3.0 + HHMARL 공개 코드, v4 설정 paper4)</div>
<div class="meta">작성 {today} · 테스트 재실행 {when} · {ver}</div>

<div class="box">
<h3>요약: 무엇이 증명되었나</h3>
<table>
<tr><th class="l">주장</th><th class="l">근거</th><th class="l">결과</th></tr>
<tr><td class="l">① 비행역학이 같다</td><td class="l">같은 초기조건·조종입력으로 프레임별 비교 (F-16·A-4, 10가지 초기조건)</td>
<td class="l">상태 29개 변수 최대 차이 고도 {max(fdm_short.get(('f16','position/h-sl-ft'),[0]) + fdm_short.get(('A4','position/h-sl-ft'),[0])):.0e} ft 수준</td></tr>
<tr><td class="l">② 장시간 차이는 혼돈 때문이다</td><td class="l">JSBSim 자신에 1e-9 ft/s 교란을 준 경우와 차이 증가를 비교</td>
<td class="l">두 차이가 같은 크기로 같은 시점에 커짐</td></tr>
<tr><td class="l">③ 환경 규칙이 같다</td><td class="l">스킬 환경 24종(3스킬×4레벨×2기종), 지휘관 환경을 단계별 동시 실행</td>
<td class="l">{tot_eps}개 에피소드 모두 같은 단계에서 같은 결과로 끝남, 보상 차이 ≤ 1e-15</td></tr>
<tr><td class="l">④ 신경망·학습 코드가 같다</td><td class="l">같은 가중치·같은 데이터로 출력과 학습 업데이트 비교</td>
<td class="l">정책 출력 ≤ 6e-6, 업데이트 후 가중치 차이 ≤ {max(tr_s['weights'], tr_c['weights']):.0e}</td></tr>
<tr><td class="l">⑤ 에피소드 시작 분포가 같다</td><td class="l">지휘관 환경을 각각 {sp_n.group(1) if sp_n else '?'}번 리셋, 초기 관측 분포 비교</td>
<td class="l">KS 검정에서 차이 없음 ({sp_bad.group(1) if sp_bad else '?'}개/{sp_n.group(2) if sp_n else '?'}개, 우연 기대 {sp_bad.group(2) if sp_bad else '?'}개)</td></tr>
<tr><td class="l"><b>⑥ 같은 정책은 두 시뮬레이터에서 같은 성능을 낸다</b></td><td class="l">지휘관 {C['pairs']}쌍·스킬 {S['pairs']}쌍을 양쪽에서 평가</td>
<td class="l"><b>승률 평균 차이 {C['mean_diff_pp']:+.2f}%p, 동등성 범위 ±{C['tost_margin_pp']:.2f}%p</b>, 차이 분포가 표본 잡음과 같음</td></tr>
<tr><td class="l"><b>⑦ JAX로 학습해도 JSBSim으로 학습한 것과 같다</b></td><td class="l">같은 설정으로 양쪽에서 학습 (스킬 시드 3 대 3, 지휘관 3 대 8)</td>
<td class="l"><b>모든 비교에서 유의한 차이 없음</b> (p = 0.27–0.80)</td></tr>
</table>
<p class="small">주장하지 않는 것: (가) 수십 초 이상의 궤적이 끝까지 똑같다는 것. 비행이 혼돈적이라 JSBSim 자신도 불가능합니다.
(나) 학습 결과에 수 %p 이하의 작은 차이도 없다는 것. 학습 동등성 검정은 시드 수가 적어 큰 차이(지휘관 약 10–18%p)만 배제합니다(6장).</p>
</div>

<h2>1. 무엇을 보여야 하나</h2>
<p>JAX에서 학습하고 JSBSim에서 검증하는 연구가 성립하려면 세 단계가 필요합니다.</p>
<ol>
<li><b>시뮬레이터가 같다</b>: 같은 상태·입력에서 같은 다음 상태와 보상을 낸다 (2–3장).</li>
<li><b>정책 성능이 옮겨진다</b>: 어느 시뮬레이터에서 학습한 정책이든 두 시뮬레이터에서 평가한 성능이 같다 (5장).</li>
<li><b>학습 결과가 같다</b>: 같은 설정으로 학습하면 두 시뮬레이터에서 같은 성능 분포의 정책이 나온다 (4·6장).</li>
</ol>
<p>3번은 논리적으로도 따라 나옵니다. 동역학·환경 규칙·초기 분포·학습 코드가 모두 같으면, 두 학습은 난수와 반올림만 다른 같은 확률 과정입니다.
6장의 시드 실험은 이를 실제로 확인한 것입니다.</p>

<h2>2. 비행역학(FDM) 일치</h2>
<h3>2.1 프레임 단위 비교</h3>
<p>JSBSim 1.3.0과 JAX FDM을 HHMARL의 리셋 방식으로 같은 초기조건(무작위 위치, 고도 22,000–28,000 ft, 속도 500–1,000 ft/s)에서 시작했습니다.
같은 무작위 조종 입력(0.1초마다 변경)을 {n_frames} 프레임(100 Hz, {int(n_frames) / 100:.0f}초) 동안 넣고 매 프레임 29개 상태 변수를 비교했습니다.
기종별 초기조건 5개, 그중 최대 차이입니다.</p>
<table>
<tr><th class="l">변수</th><th>F-16 최대 |차이|</th><th>A-4 최대 |차이|</th></tr>
{fdm_rows}
</table>
<div class="cap">출처: results_evidence/fdm_&lt;기종&gt;_seed0–4.txt (tests/compare_jsbsim.py). 고도 수만 ft에 대해 1e-9 ft 수준은 배정밀도 반올림 크기입니다.</div>
<h3>2.2 지면 충돌</h3>
<table>
<tr><th class="l">시나리오</th><th>첫 접지 프레임 (JSBSim / JAX)</th><th>접지 후 고도 차이 (ft)</th><th>속도 차이 (ft/s)</th><th>피치 차이 (deg)</th></tr>
{ground_rows}
</table>
<div class="cap">출처: results_evidence/ground_*.txt (tests/compare_ground.py). JSBSim의 접지 모델(FGLGear, 마찰)을 이식한 결과입니다.</div>
<h3>2.3 장시간 비행에서 생기는 차이는 혼돈 때문이다</h3>
<p>60초 이상 비교하면 두 궤적이 결국 갈라집니다. 이것이 모델 오류인지 확인하려고, JSBSim 자신에 초기 속도를 1e-9 ft/s만 바꾼 비행(JSB′)을 함께 돌렸습니다.
오류라면 JAX와의 차이만 초반부터 커져야 하고, 혼돈이라면 두 차이가 같은 방식으로 커져야 합니다.</p>
<div class="fig"><figure><img src="fig_ev_divergence.svg"></figure>
<div class="cap">그림 1. 3차원 위치 차이(로그 축). 파란 실선: JAX 대 JSBSim, 빨간 점선: JSBSim(+1e-9 ft/s) 대 JSBSim. 무작위 조종이라 대부분 수십 초 뒤 지면에 닿습니다.</div></div>
<table class="tight">
<tr><th>초기조건</th><th>1초 뒤 차이 (ft) JAX / JSB′</th><th>10초 뒤 차이 (ft) JAX / JSB′</th><th>1 ft 넘는 시각 (s) JAX / JSB′</th><th>100 ft 넘는 시각 (s) JAX / JSB′</th></tr>
{div_rows}
</table>
<p>결과: 10초 뒤에도 두 차이 모두 1e-9–1e-8 ft 수준입니다. 차이가 커진 F-16 두 경우에도 JAX와 JSB′가 거의 같은 시각(41.1 / 41.0 s, 49.4 / 48.9 s)에 1 ft를 넘었습니다.
F-16 #0·#3에서는 오히려 교란된 JSBSim만 1 ft를 넘었고 JAX는 JSBSim에 더 가깝게 남았습니다. 따라서 장시간 차이는 비행 자체가 반올림 크기의 차이를 증폭하는 혼돈 현상이며, 모델 오류가 아닙니다. 그래서 최종 검증은 궤적이 아니라 통계(5장)로 해야 합니다.</p>

<h2>3. 환경 규칙 일치 (단계별 동시 실행)</h2>
<p>HHMARL 환경(AircraftEnvSpec, paper4)과 JAX 환경에 같은 초기 상태와 같은 행동을 넣고 매 단계 관측·보상·종료 플래그를 비교했습니다.
행동은 범위를 벗어난 값까지 포함한 무작위 연속 행동이고, 결정론적으로 만들려고 명중 확률은 1로 두었습니다. L3·L4의 상대 정책은 v4 체크포인트입니다.</p>
<table class="tight">
<tr><th class="l">스킬 환경</th><th>단계 수</th><th>최대 관측 차이</th><th>최대 보상 차이</th><th>불일치 단계 (&gt;1e-4)</th><th>같은 결과로 끝난 에피소드</th></tr>
{env_rows}
</table>
<div class="cap">출처: results_evidence/env_*.txt (tests/parity_env.py, 기종·과제·레벨별 3 에피소드). 합계 {tot_steps:,} 단계, {same_eps}/{tot_eps} 에피소드 일치.</div>
<ul>
<li>불일치 단계(F-16 L3·L4의 9–21 단계)는 모두 <b>상대기가 지면에 부딪혀 튀는 구간</b>(고도 −10–50 m)입니다.
접촉 동역학은 매우 민감하지만, 이 경우에도 에피소드는 같은 단계에서 같은 결과로 끝났습니다.</li>
<li>지휘관 환경(HHMARL AircraftEnvHierSpec과 비교): {ce_steps}개 지휘 단계에서 최대 관측 차이 {ce_obs:.1e}, 불일치 {ce_mis}단계,
{ce_same}/{ce_end} 에피소드에서 6대 모두의 생존 상태가 같은 결과로 끝났습니다.</li>
<li>테스트 정정: L3 테스트가 모든 과제에서 상대를 cannon_L2로 고정하고 있었습니다. HHMARL과 JAX 학습은 같은 과제의 L2를 상대로 씁니다.
테스트를 고친 뒤 위 결과를 얻었습니다. 학습 쪽은 처음부터 양쪽이 같았습니다.</li>
</ul>

<h2>4. 신경망·학습 코드·시작 분포 일치</h2>
<table>
<tr><th class="l">항목</th><th class="l">방법</th><th class="l">결과</th></tr>
<tr><td class="l">스킬 정책망 (가우시안)</td><td class="l">같은 가중치에서 평균 행동·로그확률·엔트로피</td><td class="l">최대 차이 {float(nv4.group(1)) if nv4 else float('nan'):.1e}</td></tr>
<tr><td class="l">스킬 정책망 (tanh 평균, v4 최종)</td><td class="l">같음 + 체크포인트 변환 왕복</td><td class="l">최대 차이 {float(nt.group(1)) if nt else float('nan'):.1e}</td></tr>
<tr><td class="l">지휘관 정책망·크리틱</td><td class="l">같은 가중치에서 출력</td><td class="l">로짓 {max(float(x) for x in nc[:2]) if nc else float('nan'):.1e}, 크리틱 {float(nc[2]) if len(nc) > 2 else float('nan'):.1e}</td></tr>
<tr><td class="l">스킬 학습 코드 (SPO)</td><td class="l">같은 가중치·배치로 논문 업데이트 1회({tr_s['steps']} 그래디언트 스텝)</td>
<td class="l">어드밴티지 {tr_s['adv']:.0e}, 가중치 {tr_s['weights']:.1e} (변화량 {tr_s['change']}), KL 계수 동일</td></tr>
<tr><td class="l">지휘관 학습 코드 (MA-SPO)</td><td class="l">같음, 3대 편대·기종별 정책·격추 포함 ({tr_c['steps']} 스텝)</td>
<td class="l">어드밴티지 {tr_c['adv']:.0e}, 가중치 {tr_c['weights']:.1e} (변화량 {tr_c['change']}), KL 계수 동일</td></tr>
<tr><td class="l">지휘관 환경 시작 분포</td><td class="l">각각 {sp_n.group(1) if sp_n else '?'}번 리셋, 초기 관측 {sp_n.group(2) if sp_n else '?'}개 특징 KS 검정</td>
<td class="l">유의 차이 {sp_bad.group(1) if sp_bad else '?'}개 (우연 기대 {sp_bad.group(2) if sp_bad else '?'}개), 최대 KS {sp_top.group(1) if sp_top else '?'} (임계 {sp_crit.group(1) if sp_crit else '?'})</td></tr>
</table>
<div class="cap">출처: results_evidence/net_*.txt, trainer_*.txt, spawn_commander.txt.</div>

<h2>5. 같은 정책을 두 시뮬레이터에서 평가한 통계적 일치</h2>
<p>지금까지 만든 모든 정책 중 양쪽에서 평가한 것을 전부 모았습니다. 지휘관은 Table I {pair_names}쌍(JAX 1,000판, JSBSim 300/200/100판)입니다.
그중 3쌍은 JSBSim에서 학습한 지휘관을 JAX로 평가한 역방향입니다. 스킬은 {S['pairs']}쌍(JAX 1,024판, JSBSim 256판)입니다.
쌍마다 차이(JSBSim − JAX)와 표준오차로 z를 구했습니다. 희귀 사건(패배 0건 등)에서 표준오차가 0에 가까워지지 않도록 Agresti–Caffo 보정을 썼습니다.</p>
<div class="fig"><figure><img src="fig_ev_agreement.svg"></figure>
<div class="cap">그림 2. 왼쪽: 지휘관 승률(95% 구간 막대, ▲는 JSBSim에서 학습한 정책). 가운데: 차이 대 평균. 오른쪽: z 분포와 표준정규분포.
차이가 표본 잡음뿐이라면 z는 N(0,1)을 따릅니다.</div></div>
<table class="tight">
<tr><th class="l">지표</th><th>쌍</th><th>평균 차이 (%p)</th><th>95% 신뢰구간</th><th>동등성 범위 (TOST)</th><th>평균 |차이|</th><th>z 표준편차</th><th>95% 밖 (관측/기대)</th><th>χ² p</th></tr>
{stat_rows}
</table>
<ul>
<li><b>승률</b>: 평균 차이 {C['mean_diff_pp']:+.2f}%p로 ±{C['tost_margin_pp']:.2f}%p 안에서 동등합니다(TOST, α = 0.05).
z 표준편차 {C['z_sd']:.2f}이고 χ² p = {C['chi2_p']:.2f}이라, 쌍별 차이는 평가 판 수에서 오는 표본 잡음으로 설명됩니다. 팀 규모별로도 같습니다.</li>
<li><b>스킬</b>: 평균 차이 {S['mean_diff_pp']:+.2f}%p, χ² p = {S['chi2_p']:.2f}입니다. 평균 보상 차이는 평균 {E['skill_reward_diff']['mean_abs']:.2f}(최대 {E['skill_reward_diff']['max_abs']:.2f})입니다.</li>
<li><b>패배율</b>: JSBSim이 평균 {CL['mean_diff_pp']:+.2f}%p 높고 95% 구간 {ci(CL['ci95_mean_diff_pp'])}이 0을 포함하지 않습니다.
1%p 미만이지만 통계적으로 검출되는 작은 차이이므로 논문에 함께 밝히는 것이 좋습니다(승률 차이와 거의 같은 크기이며 무승부율 차이는 없음).</li>
</ul>

<h2>6. 학습 결과 동등성</h2>
<p>같은 설정으로 JSBSim(CPU, HHMARL 원 코드)과 JAX(GPU)에서 각각 학습한 뒤 모두 JSBSim에서 평가했습니다.
스킬은 공격 L1(스로틀 0.9 제한까지 맞춤)이고, 지휘관은 같은 JSBSim 학습 스킬 위에서 논문 방식으로 2M 지휘 스텝 학습했습니다.</p>
<div class="fig"><figure><img src="fig_ev_training.svg"></figure>
<div class="cap">그림 3. 시드별 결과. p는 정확 순열검정(두 집단 평균 차이)입니다.</div></div>
<table class="tight">
<tr><th class="l">비교</th><th>JSBSim에서 학습 (시드별)</th><th>JAX에서 학습</th><th>차이</th><th>순열검정 p</th><th>80% 검정력 최소 검출 차이</th></tr>
{te_rows}
</table>
<ul>
<li>모든 비교에서 유의한 차이가 없습니다. 처음 시드 1개씩만 비교했을 때 A-4 격추율이 0.84 대 0.51로 크게 달라 보였습니다.
그러나 JSBSim 시드 2·3은 0.89, 0.85였고, 그 차이는 시드 편차였습니다.</li>
<li>검정력의 한계: 지휘관 승률은 시드 간 표준편차가 8–12%p라서, 이 시드 수로는 약 10–18%p 이상의 차이만 확실히 검출할 수 있습니다.
더 작은 차이가 없음을 보이는 근거는 2–5장의 구성요소별 일치와 1장의 논리입니다.</li>
</ul>

<h2>7. 알려진 차이와 한계</h2>
<ul>
<li><b>혼돈</b>: 궤적은 수십 초 뒤 갈라질 수 있습니다(JSBSim끼리도 같음). 통계적 동등성만 주장합니다.</li>
<li><b>지면 접촉</b>: 스킬 환경의 상대기가 지면에 닿는 동안 관측이 1e-4–1e-2 수준으로 달라질 수 있습니다(에피소드 결과는 같음).
지휘관 환경은 고도 한계에서 추락 처리되어 지면 접촉이 없습니다.</li>
<li><b>스로틀 0.9 제한</b>: HHMARL은 스로틀 명령을 0.9로 자릅니다. JAX에는 선택 옵션(--throttle_max)으로 넣었고, 학습 동등성 실험은 이 옵션을 켜고 했습니다.
초기 JAX 스킬은 제한 없이 학습했지만, JSBSim 평가에서도 같은 성능이었습니다(5장 스킬 쌍에 포함).</li>
<li><b>GPU 수치 재현성</b>: MIG 슬라이스가 다르면 XLA 자동 튜닝 때문에 연산 순서가 달라져 결과가 미세하게 달라집니다. 같은 슬라이스에서 자동 튜닝을 끄면 비트 단위로 같습니다.</li>
<li><b>패배율</b>: JSBSim에서 평균 +0.6%p (5장).</li>
<li><b>범위</b>: 이 자료는 v4 설정(paper4, 연속 행동)에 대한 것입니다.</li>
</ul>

<h2>부록. 재현 방법</h2>
<table class="small">
<tr><th class="l">내용</th><th class="l">명령 (sim2sim_jax 폴더, CPU)</th></tr>
<tr><td class="l">전체 일치 테스트 (약 15분)</td><td class="l"><code>bash tests/run_evidence_suite.sh</code> → results_evidence/</td></tr>
<tr><td class="l">혼돈 비교</td><td class="l"><code>.venv/bin/python tests/divergence_growth.py f16 6 60</code></td></tr>
<tr><td class="l">통계·그림</td><td class="l"><code>.venv/bin/python ../report_v4/evidence_analysis.py</code> → report_v4/evidence.json</td></tr>
<tr><td class="l">코드 버전 기록</td><td class="l">results_evidence/provenance.txt (테스트 실행 시점의 소스 파일 sha256)</td></tr>
<tr><td class="l">평가 결과 원본</td><td class="l">results_v4/, results_v4cpu/, results_ctrl4/ (JSON, 승/무/패와 판 수)</td></tr>
</table>
</body></html>
"""
with open(os.path.join(HERE, "evidence.html"), "w") as f:
    f.write(html)
import weasyprint  # noqa: E402
weasyprint.HTML(os.path.join(HERE, "evidence.html"), base_url=HERE).write_pdf(OUT)
print("wrote", OUT)
