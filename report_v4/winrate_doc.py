"""Korean write-up of the 3v3 win-rate work (user 11-01: "승률 올리는 방법도 써줘 3대3을 승률 올려봐야될것같아"):
methods, fairness rules, current results. Every number is read from report_v4/final.json (Table I seeds),
report_v4/shield_summary.json (stage 1) and report_v4/improve_summary.json (16 commanders, rule sweep, stage 2);
results that are not in yet print as '진행 중'. Run report_v4/shield_summary.py and report_v4/improve_summary.py first.
usage: python3 report_v4/winrate_doc.py [--out reports/3대3_승률향상_방법_20261101.md]"""
import argparse
import datetime
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RV = os.path.join(BASE, "report_v4")
PENDING = "진행 중"


def r1(x):
    return f"{round(round(x, 6), 1):.1f}"


def r0(x):
    return f"{round(round(x, 6)):.0f}"


def sgn(x):
    return ("+" if x >= 0 else "−") + r1(abs(x))


def neg(txt):
    return txt.replace("-", "−")


def h1(x):
    """one decimal with halves rounded up (11-22): the planner's JSBSim means are exact quarters (80.25), which r1 turns
    into 80.2 while the dashboard (JavaScript) and the hand-written report show 80.3"""
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def pfmt(p):
    """p of a test over seeds or commanders (11-22): 0.0078, 0.023, exact sixteenths as they are (0.0625, 0.375), 0.29"""
    if p is None:
        return "–"
    if p < 0.001:
        return "< 0.001"
    if p < 0.01:
        return f"{p:.2g}"
    if abs(p * 16 - round(p * 16)) < 1e-9:
        return f"{p:g}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "reports", "3대3_승률향상_방법_20261101.md"))
    a = ap.parse_args()
    fin = json.load(open(f"{RV}/final.json"))
    sh = json.load(open(f"{RV}/shield_summary.json"))
    im = json.load(open(f"{RV}/improve_summary.json")) if os.path.exists(f"{RV}/improve_summary.json") else {}
    ex = json.load(open(f"{RV}/ext_summary.json")) if os.path.exists(f"{RV}/ext_summary.json") else {}
    pl = json.load(open(f"{RV}/plan_summary.json")) if os.path.exists(f"{RV}/plan_summary.json") else {}   # 11-16
    fam, fi = fin["fam"], im.get("family", {})
    hh, rl = fam["HH"], fam["RL"]
    rl3 = [w[0] for w in rl["jax"]["3"]]
    hh3 = [w[0] for w in hh["jax"]["3"]]
    cmp3, cmpj = fin["cmp_rl_hh"]["jax"]["3"], fin["cmp_rl_hh"]["jsbsim"]["3"]
    cc, ts = fin["crash_corr"]["3"], fin["teamsize"]
    s1 = {k: v for k, v in sh["mean"].items()}
    st1 = {k.split("|")[0]: v for k, v in sh["commanders"].items() if k.endswith("|3")}
    none4 = sum(v["none"]["win"] for v in st1.values()) / len(st1)
    rule = sh["rule"]
    safe3 = [v["own"]["win"] for k, v in sh["safe"].items() if k.endswith("|3")]
    safeb3 = [v["both"]["win"] for k, v in sh["safe"].items() if k.endswith("|3")]
    d1b_unl = [v["3"][0] for k, v in fin["ammo"].items() if k.startswith("d1b_scratch_")]
    rtxt = neg(f"{cc['r']:.2f}")
    cr = [v["none"]["own_crash"] for v in im.get("commanders", {}).values() if "none" in v]
    crange = (f"전투당 {min(cr):.1f}~{max(cr):.1f}대가(지휘관 {len(cr)}개, 각 500전)" if len(cr) >= 8
              else "전투당 많게는 1대 넘게")
    crash_d = neg(f"{s1['shield_own|3']['own_crash']:+.2f}")

    def q_win(q, n=3):     # attrition model: P(win) when every duel is won with probability q
        from math import comb
        return 100 * sum(comb(n - 1 + k, k) * q ** n * (1 - q) ** k for k in range(n))

    def famcell(f, cond):
        e = fi.get(f"{f}|{cond}")
        if not e:
            return PENDING
        k = {"HH": 8, "RL": 8, "ALL": 16}[f]
        tail = "" if e["k"] == k else f" ({e['k']}/{k}개)"
        if cond == "none":
            return f"{r1(e['win'])}%{tail}"
        p = e.get("p")
        ptxt = "" if p is None else (f", p {p:.3f}" if p >= 0.001 else ", p < 0.001")
        return f"{r1(e['win'])}% ({sgn(e['d_win'])}%p, {e['improved']}/{e['k']} 상승{ptxt}){tail}"

    def jsbcell(f, cond="shield"):
        e = im.get("jsbsim_cond", {}).get(f"{f}|{cond}")
        if not e:
            return PENDING
        k = {"HH": 8, "RL": 8, "ALL": 16}[f]
        p = e.get("p")
        ptxt = "" if p is None else (f", p {p:.3f}" if p >= 0.001 else ", p < 0.001")
        return (f"{r1(e['none'])}% → {r1(e['shield'])}% ({sgn(e['d_win'])}%p, {e['improved']}/{e['k']} 상승{ptxt}; "
                f"우리 편 추락 {e['own_crash_none']:.2f} → {e['own_crash_shield']:.2f}/전투)"
                + ("" if e["k"] == k else f" ({e['k']}/{k}개)"))

    def s2stat():
        jx = os.path.join(BASE, "sim2sim_jax", "runs_hier_v4x")
        done = sum(os.path.isdir(f"{jx}/shield_rllib_s{i}_30M") for i in (1, 2, 3))
        run = sum(os.path.isdir(f"{jx}/shield_rllib_s{i}") for i in (1, 2, 3)) - done
        return f"완료 {done}, 학습 중 {run}, 대기 {3 - done - run}"

    def stat(cond):
        k = (fi.get(f"ALL|{cond}") or {}).get("k", 0)
        return "완료" if k == 16 else (f"{k}/16개 완료" if k else "대기")

    def crashcell(f, cond):
        e = fi.get(f"{f}|{cond}")
        return f"{e['own_crash']:.2f}" if e else "–"

    lines = []
    w = lines.append
    w("# 3대3 승률 올리기: 방법, 규칙, 현재 결과")
    w("")
    w(f"{datetime.date.today().isoformat()} 기준. 이 문서는 `report_v4/winrate_doc.py`가 결과 파일을 읽어 만든다. "
      f"아직 끝나지 않은 실험은 '{PENDING}'으로 나온다.")
    w("")
    w("## 한눈에 보기")
    w("")
    w(f"- **목표.** 논문 Table I의 평가 조건은 그대로 두고 우리 편만 바꿔서 3대3 승률을 논문 수준(90%) 이상으로 올린다. "
      "JAX에서 찾고 JSBSim에서 확인한다.")
    w(f"- **지금.** 논문 방식으로 학습한 지휘관 8개의 3대3 평균은 {r1(hh['jax_mean']['3'][0])}%, "
      f"RLlib 방식 8개는 {r1(rl['jax_mean']['3'][0])}%다(1000전, JAX). "
      f"JSBSim에서는 {r1(hh['jsbsim_mean']['3'][0])}%와 {r1(rl['jsbsim_mean']['3'][0])}%다. 논문은 90%다.")
    w(f"- **원인.** 가장 큰 원인은 자기 추락이다. 시드 {cc['n']}개에서 3대3 승률과 전투당 자기 추락 수의 상관은 "
      f"r = {rtxt}이고, 추락이 전투당 1회 줄면 승률이 약 {r0(-cc['slope'])}%p 오른다(회귀 기울기).")
    geo = im.get("geo", {})

    def prog(cond):
        e = fi.get(f"ALL|{cond}")
        if not e:
            return PENDING
        if e["k"] == 16:
            return famcell("ALL", cond)
        return f"{PENDING}({e['k']}/16개 완료, 지금까지 평균 {sgn(e['d_win'])}%p)"

    w(f"- **효과가 큰 방법.** 다시 학습하지 않고 우리 편만 바꾸는 두 가지다. (1) 추락 방지 장치(안전장치): 지휘관 4개에서 "
      f"평균 {sgn(s1['shield_own|3']['win'])}%p(각 500전), 16개 전체 {prog('shield_own')}. (2) 안전 공격 기술: 16개 전체 "
      f"{prog('safe_own')}.")
    ours = [c for c in ("shield_own", "safe_own", "safe_shield", "shield_fence", "safe_shield_fence", "hybrid",
                        "hybrid_shield", "shield_geo", "safe_shield_geo") if fi.get(f"ALL|{c}")]
    labs0 = {"shield_own": "안전장치", "safe_own": "안전 공격 기술", "safe_shield": "안전 공격 기술 + 안전장치",
             "shield_fence": "안전장치 + 경계 규칙", "safe_shield_fence": "안전 기술 + 안전장치 + 경계 규칙",
             "hybrid": "혼합 지휘관", "hybrid_shield": "혼합 지휘관 + 안전장치",
             "shield_geo": "안전장치 + 비행 단계 경계 장치", "safe_shield_geo": "안전 기술 + 안전장치 + 비행 단계 경계 장치"}
    for f0 in ("RL", "ALL"):
        kfull = {"RL": 8, "ALL": 16}[f0]
        cands = [c for c in ours if fi.get(f"{f0}|{c}") and fi[f"{f0}|{c}"]["k"] == kfull]
        if cands:
            b = max(cands, key=lambda c: fi[f"{f0}|{c}"]["win"])
            e = fi[f"{f0}|{b}"]
            jmap = {"shield_own": "shield", "safe_own": "safe", "safe_shield": "safe_shield", "hybrid_shield": "hybrid_shield",
                    "shield_geo": "shield_geo", "safe_shield_geo": "safe_shield_geo"}
            je = im.get("jsbsim_cond", {}).get(f"{f0}|{jmap.get(b, '')}")
            jtxt = (f" JSBSim에서도 같은 300전으로 {r1(je['none'])}% → {r1(je['shield'])}%({je['improved']}/{je['k']}개 상승)."
                    if je and je["k"] == kfull else "")
            w(f"- **가장 높은 조합({'RLlib 방식 지휘관' if f0 == 'RL' else '지휘관 전체'}).** {labs0[b]}: 지휘관 {e['k']}개 평균 "
              f"{r1(e['win'])}%(같은 지휘관을 바꾸지 않았을 때 {r1(e['win'] - e['d_win'])}%, {e['improved']}/{e['k']}개 상승)."
              f"{jtxt} 논문 3대3은 90%다.")
    def jaxdiff(done):
        jmap = {"shield": "shield_own", "safe": "safe_own", "safe_shield": "safe_shield", "hybrid_shield": "hybrid_shield",
                "shield_geo": "shield_geo", "safe_shield_geo": "safe_shield_geo"}
        dd = [abs(im["jsbsim_cond"][f"ALL|{c}"]["shield"] - fi[f"ALL|{jmap[c]}"]["win"]) for c, _ in done
              if fi.get(f"ALL|{jmap[c]}")]
        return f" 같은 조건의 JAX 평균(500전)과의 차이는 최대 {r1(max(dd))}%p다." if dd else ""

    jdone = [(c, lab) for c, lab in (("shield", "안전장치"), ("safe", "안전 공격 기술"), ("safe_shield", "안전 기술 + 안전장치"),
                                      ("hybrid_shield", "혼합 지휘관 + 안전장치"),
                                      ("safe_shield_geo", "안전 기술 + 안전장치 + 비행 경계 장치"))
             if (im.get("jsbsim_cond", {}).get(f"ALL|{c}") or {}).get("k") == 16]
    if jdone:
        jc0 = im["jsbsim_cond"]
        w("- **JSBSim 확인(지휘관 16개, 같은 300전).** " + "; ".join(
            f"{lab} {r1(jc0[f'ALL|{c}']['none'])}% → {r1(jc0[f'ALL|{c}']['shield'])}%({jc0[f'ALL|{c}']['improved']}/16개 상승)"
            for c, lab in jdone) + "." + jaxdiff(jdone))
    if (im.get("jsbsim_cond", {}).get("ALL|safe_shield") or {}).get("k") == 16:
        w("- **다음 순서.** 안전장치를 켜고 다시 학습한 지휘관 3개와 비교(학습 중) → 상대가 바뀌어도 이기는 지휘관"
          "(강건성, 아래 1절의 조건부 상대).")
    else:
        w("- **다음 순서.** 가장 좋은 조합을 JSBSim에서 확인 → 안전장치를 켜고 다시 학습한 지휘관 3개와 비교.")
    w(f"- **학습된 지휘관의 결정에도 여지가 있다.** 규칙 세 줄로 만든 지휘관이 {r1(rule['rule_own|3']['win'])}%, "
      f"여기에 안전장치를 더하면 {r1(rule['rule_own_shield|3']['win'])}%다. 같은 500전에서 학습된 지휘관 4개의 평균은 "
      f"{r1(none4)}%였다.")
    w("")
    w("## 1. 규칙: 무엇을 바꿔도 되나")
    w("")
    w("승률은 상대를 약하게 만들거나 시험 문제로 공부하면 쉽게 오른다. 그런 숫자는 의미가 없으므로 먼저 규칙을 정한다.")
    w("")
    w("| 구분 | 내용 |")
    w("|---|---|")
    w("| 그대로 두는 것 | 상대(스크립트 지휘관, 공격·접근·회피 70/20/10, 우리와 같은 저수준 기술), 기관포 10발, "
      "1000 지휘 스텝, 평가 에피소드(시드 777), 승패 판정 |")
    w("| 바꿔도 되는 것 | 우리 편 지휘관, 우리 편 저수준 기술, 우리 편 비행 안전장치, 학습 방법 |")
    w("| 하지 않는 것 | 상대 규칙 바꾸기, Table I 상대 분포로 학습하기(X), 상대의 탄약 소진과 자기 추락에 기대기(D1b), "
      "좋은 시드만 골라 보고하기 |")
    w("| 따로 표시하는 것 | 논문에 없는 장치(안전장치, 규칙)는 '논문 방법'과 섞지 않고 '추가 장치'로 따로 보고한다 |")
    w("")
    w("하지 않는 것의 이유는 다음과 같다.")
    w("")
    w(f"- **X(Table I 상대로 학습)**는 3대3 {r1(fam['X']['jax_mean']['3'][0])}%였지만, 시험에 나오는 상대 분포로 학습했으므로 "
      "공정한 비교가 아니다.")
    w(f"- **D1b**는 3대3 {r1(fam['D1b']['jax_mean']['3'][0])}%였지만, 상대가 10발을 다 쓰고 스스로 추락하기를 기다리는 전략이었다. "
      f"탄약 제한을 없애면 {r0(sum(d1b_unl) / len(d1b_unl))}%로 떨어졌다(시드 {len(d1b_unl)}개).")
    w(f"- **상대 규칙을 바꾸면** 결과가 크게 달라진다. 상대도 안전장치를 쓰면 우리 승률이 "
      f"{sgn(s1['shield_both|3']['win'])}%p(대부분 무승부)이고, 상대가 조건부로 공격하면 {sgn(s1['condopp|3']['win'])}%p다. "
      "지금 우리 승리의 상당 부분이 상대의 자기 추락에서 나온다는 뜻이다. 그래서 상대 규칙은 논문 그대로 두고, "
      "상대를 바꾼 결과는 강건성 확인용으로만 따로 보고한다.")
    w("")
    w("## 2. 왜 3대3이 가장 어려운가")
    w("")
    w(f"- **한 대의 무게.** 3대3에서는 한 대가 팀의 1/3이다. 한 번 추락하면 바로 수적 열세가 된다. 일대일 교환에서 이길 "
      f"확률을 q라 하면, 3대3 승률은 q = {ts['q_mean']['3']:.2f}(우리 평균)일 때 {r0(q_win(ts['q_mean']['3']))}%, "
      f"q = 0.75일 때 {r0(q_win(0.75))}%다. 논문의 90%에는 q ≈ {ts['q_paper']['3']:.2f}가 필요하다. "
      f"q를 0.05만 올려도 3대3 승률은 약 {r0(q_win(0.75) - q_win(0.70))}%p 오른다.")
    w(f"- **자기 추락.** 3대3에서 우리 편은 {crange} 스스로 떨어진다(고도 2.5 km 아래 또는 10 km 위). "
      f"이것이 시드 사이 승률 차이의 대부분을 설명한다(r = {rtxt}).")
    w(f"- **지휘관의 결정.** 규칙 지휘관(5 km 안에 적이 있으면 공격, 3 km 안에서 뒤를 잡히면 회피, 아니면 접근)이 "
      f"{r1(rule['rule_own|3']['win'])}%로, 같은 전투에서 학습된 지휘관 4개 평균({r1(none4)}%)보다 높다.")
    w(f"- **학습 코드.** RLlib 방식 업데이트가 논문 방식보다 3대3에서 {sgn(cmp3['diff'])}%p 높다"
      f"(8+8 시드, p = {cmp3['p']:.3f}; JSBSim {sgn(cmpj['diff'])}%p, p = {cmpj['p']:.2f}).")
    w("")
    w("## 3. 방법")
    w("")
    w("효과가 확인된 순서로 적는다. '재학습'은 지휘관을 다시 학습해야 하는지다.")
    w("")
    w("| # | 방법 | 바꾸는 것 | 재학습 | 지금까지의 결과(3대3) | 상태 |")
    w("|---|---|---|---|---|---|")
    w(f"| 1 | RLlib 방식 업데이트 | 학습 코드(정책별 미니배치·가치망) | 필요 | {sgn(cmp3['diff'])}%p (8+8 시드) | 완료 |")
    w(f"| 2 | 우리 편 안전장치 | 저수준 조종 출력(위험할 때만) | 없음 | 4개 {sgn(s1['shield_own|3']['win'])}%p; "
      f"16개 {famcell('ALL', 'shield_own')} | {stat('shield_own')} |")
    w(f"| 3 | 우리 편 안전 공격 기술 | 공격 기술(LF2-alt로 교체) | 없음 | 안전 기술로 학습한 3개 "
      f"{r0(min(safe3))}–{r0(max(safe3))}%; 기존 16개 {famcell('ALL', 'safe_own')} | {stat('safe_own')} |")
    w(f"| 4 | 2와 3을 함께 | 위 둘 | 없음 | {famcell('ALL', 'safe_shield')} | {stat('safe_shield')} |")
    w(f"| 5 | 경계 규칙 | 지도 가장자리에서 회피 대신 접근 | 없음 | 안전장치와 함께 {famcell('ALL', 'shield_fence')} | "
      f"{stat('shield_fence')} |")
    w(f"| 6 | 혼합 지휘관 | 지휘관 출력 일부를 규칙으로 덮어쓰기 | 없음 | 4 km 공격 제한만 {sgn(s1['gate4|3']['win'])}%p; "
      f"혼합 16개 {famcell('ALL', 'hybrid')} | {stat('hybrid')} |")
    w(f"| 7 | 안전장치를 켜고 다시 학습 | 학습 환경 | 필요(시드당 약 20시간) | {PENDING if not im.get('stage2') else '아래 5절'} | {s2stat()} |")
    w(f"| 8 | 규칙 지휘관(비교 기준) | 지휘관 전체 | 없음 | {r1(rule['rule_own|3']['win'])}%, 안전장치와 함께 "
      f"{r1(rule['rule_own_shield|3']['win'])}% | 비교 기준 |")
    w(f"| 9 | 검증으로 시드 고르기 | 보고 방식 | 없음 | RLlib 방식 8개 범위 {r1(min(rl3))}–{r1(max(rl3))}% | 계획 |")
    g_sg, g_ssg = geo.get("jax|ALL|shield_geo"), geo.get("jax|ALL|safe_shield_geo")
    w(f"| 10 | 비행 단계 경계 장치 | 저수준 조종 출력(지도 가장자리 근처에서만) | 없음 | "
      + (f"안전장치에 더하면 {sgn(g_sg['d_win'])}%p, 안전 기술 + 안전장치에 더하면 {sgn(g_ssg['d_win'])}%p → "
         f"{r1(g_ssg['win'])}% ({g_ssg['k']}개)" if g_sg and g_ssg else PENDING)
      + f" | {stat('safe_shield_geo')} |")
    w("")
    w("### 방법 1. RLlib 방식 업데이트")
    w("")
    w("Ray RLlib의 정책별 학습 방식처럼 정책마다 미니배치 256개, 정책별 가치망, 정책별 정규화를 쓰는 업데이트다. "
      "공개 코드(두 지휘관이 미니배치 하나와 가치망 하나를 같이 씀)보다 3대3에서 높다. 두 방식을 시드 8개씩으로 "
      "비교해 확인했다. 아래 방법들은 두 방식의 지휘관 16개 모두에서 시험한다.")
    w("")
    w("### 방법 2. 우리 편 안전장치(추락 방지)")
    w("")
    w("F-16의 Auto-GCAS(지상 충돌 자동 회피)와 같은 생각이다. 매 0.1초마다 6초 뒤 고도를 예측해서, 바닥(2.5 km)보다 "
      "300 m 위 또는 천장(10 km)보다 300 m 아래를 넘을 것 같으면 그 비행기의 조종을 잠시 넘겨받는다. 날개를 수평으로 "
      "되돌리고 기수를 들거나(바닥) 내리며(천장), 그동안은 쏘지 않는다. 다시 안전한 고도 범위로 돌아오면 원래 기술에 "
      "조종을 돌려준다. 지휘관과 기술의 가중치는 그대로이고, 상대는 이 장치를 쓰지 않는다.")
    w("")
    w(f"- 지휘관 4개(500전): 3대3 {sgn(s1['shield_own|3']['win'])}%p, 10대10 {sgn(s1['shield_own|10']['win'])}%p, "
      f"우리 편 추락 3대3 {crash_d}회/전투.")
    w(f"- 지휘관 16개: {famcell('ALL', 'shield_own')}.")
    w(f"- JSBSim 확인(같은 300전을 안전장치 없이/있이): {jsbcell('ALL')}.")
    w("- 논문에 없는 장치이므로 '논문 방법 + 안전장치'로 따로 보고한다.")
    w("")
    w("### 방법 3. 우리 편 안전 공격 기술")
    w("")
    w("공격 기술(기관포 기술)을 오래 비행해도 추락하지 않도록 다시 학습한 버전(LF2-alt: 300초 비행 + 고도 유지 보상)으로 "
      "우리 편만 바꾼다. 상대는 원래 기술을 쓴다.")
    w("")
    w(f"- 안전 기술로 학습한 지휘관 3개: 우리 편만 바꾸면 {', '.join(r1(x) + '%' for x in safe3)}; "
      f"양쪽 다 바꾸면 {', '.join(r1(x) + '%' for x in safeb3)}.")
    w(f"- 원래 기술로 학습한 지휘관 16개에 기술만 바꾸기: {famcell('ALL', 'safe_own')}.")
    w(f"- JSBSim 확인: {jsbcell('ALL', 'safe')}.")
    w("")
    w("### 방법 4. 안전 공격 기술과 안전장치를 함께")
    w("")
    w("방법 2와 3은 서로 다른 추락을 막는다. 안전 기술은 공격 중의 추락을, 안전장치는 모든 기술의 고도 이탈을 막는다. "
      "둘을 함께 켜면 더해지는지 본다.")
    w("")
    w(f"- 지휘관 16개: {famcell('ALL', 'safe_shield')}.")
    w(f"- JSBSim 확인: {jsbcell('ALL', 'safe_shield')}.")
    w("")
    w("### 방법 5. 경계 규칙(지도 가장자리에서 회피 금지)")
    w("")
    w("안전장치를 켜면 바닥·천장 추락은 거의 사라지고, 남은 자기 추락의 대부분은 지도 경계(중심에서 40 km)를 벗어나는 "
      "것이다. 추락 원인을 보면 이는 대부분 회피 기술 중에 일어난다. 회피 기술은 적에게서 멀어지도록 학습되었고, "
      "지휘관이 회피를 오래 고르면 지도 밖까지 날아간다. 그래서 중심에서 34 km를 넘은 기체는 회피 대신 접근을 하게 "
      "한다(접근 기술은 적 쪽으로, 대개 안쪽으로 돈다). 조종은 건드리지 않고 지휘관의 선택만 바꾼다.")
    w("")
    w(f"- 지휘관 16개: 안전장치 + 경계 규칙 {famcell('ALL', 'shield_fence')}; 안전 기술 + 안전장치 + 경계 규칙 "
      f"{famcell('ALL', 'safe_shield_fence')}.")
    def pair(c1, c0):
        cm = im.get("commanders", {})
        d = [v[c1]["win"] - v[c0]["win"] for v in cm.values() if c1 in v and c0 in v]
        return (sum(d) / len(d), sum(x > 0 for x in d), len(d)) if d else None
    pf, ps = pair("shield_fence", "shield_own"), pair("safe_shield_fence", "safe_shield")
    if pf:
        w(f"- 같은 지휘관끼리 비교한 경계 규칙의 몫: 안전장치에 더하면 {sgn(pf[0])}%p({pf[1]}/{pf[2]}개 상승)"
          + (f", 안전 기술 + 안전장치에 더하면 {sgn(ps[0])}%p({ps[1]}/{ps[2]}개 상승)." if ps else "."))
    dgf = im.get("diag", {})
    rows_f = [(t, v) for t, v in dgf.items() if "shield_fence" in v and "shield_own" in v]
    if rows_f:
        def kname(t):
            return (f"RLlib {t.split('_s')[1].split('_')[0]}번" if "rllib" in t else
                    f"논문 방식 {t.split('_s')[1].split('_')[0]}번")
        w("- 경계 이탈(전투당, 안전장치만 → 경계 규칙 추가)은 " + ", ".join(
            f"{kname(t)} {v['shield_own']['boundary']:.2f} → {v['shield_fence']['boundary']:.2f}" for t, v in rows_f)
          + "이다. 이탈이 많던 지휘관에서만 크게 줄었다.")
    w("- 남은 이탈은 대부분 접근 중에 일어난다(CPU 시험에서 확인). 접근 기술은 가장 가까운 적을 쫓는데, 그 적도 가장자리 "
      "밖으로 달아나고 있으면 같이 나간다.")
    w("- 비행 단계에서 지도 중심 쪽으로 선회시키는 장치가 더 확실하다. 기체마다 비행제어 특성이 달라 따로 맞춰야 해서 "
      "처음에는 다음 과제로 두었고, 11-09에 기체별로 조율해 방법 10으로 시험했다.")
    w("")
    w("### 방법 10. 비행 단계 경계 장치(11-09)")
    w("")
    w("방법 5는 지휘관의 선택만 바꿔서 경계 이탈이 남았다. 방법 10은 안전장치처럼 조종 출력을 직접 바꾼다. 20초 뒤 예상 "
      "위치(지금 위치 + 수평 속도 × 20초)가 지도 중심에서 37 km를 넘으면, 기체를 중심 쪽으로 기울여 선회시키고 고도와 "
      "속도를 지킨다. 예상 위치가 33 km 안으로 들어오고 2초가 지나면 기술에 조종을 돌려준다. 고도 안전장치가 함께 켜져 "
      "있으면 안전장치가 우선한다.")
    w("")
    w("- **기체별 조율(JAX FDM, 고도 3.5~9 km, 속도 500~1000 ft/s에서 180° 선회 시험).** F-16은 최대 경사 70°, A-4는 "
      "80°, 둘 다 190 m/s를 유지하도록 추력을 조절한다. F-16은 26~38초, A-4는 22~30초에 돈다. 처음 시험한 제어(추력 "
      "최대)는 F-16이 애프터버너로 가속해 회전 반경이 커지고 고도를 1~3.5 km 잃었다. 9 km에서는 공기가 희박해 선회 중 약 2.5 km를 "
      "잃지만 바닥(2.5 km)과는 멀다.")
    w("- **JSBSim과 같은 장치.** HHMARL 쪽에도 같은 법칙을 넣고 두 환경을 나란히 돌려 확인했다(110걸음 모두 일치, 장치를 "
      "빼면 110걸음 모두 어긋남).")
    for key, lab in (("jax|ALL|shield_geo", "안전장치에 더하면(JAX, 16개, 같은 500전)"),
                     ("jax|ALL|safe_shield_geo", "안전 기술 + 안전장치에 더하면(JAX, 16개, 같은 500전)"),
                     ("jsbsim|ALL|safe_shield_geo", "안전 기술 + 안전장치에 더하면(JSBSim, 같은 300전)"),
                     ("jsbsim|ALL|shield_geo", "안전장치에 더하면(JSBSim, 같은 300전)")):
        g = geo.get(key)
        if g:
            w(f"- **{lab}.** {r1(g['win_ref'])}% → {r1(g['win'])}%({sgn(g['d_win'])}%p, {g['improved']}개 상승·{g['worse']}개 하락"
              f"/{g['k']}개, 부호 뒤집기 p = {g['p']}). 우리 편 추락 {g['own_crash_ref']:.2f} → {g['own_crash']:.2f}대/전투, "
              f"패배 {r1(g['loss_ref'])}% → {r1(g['loss'])}%.")
    gh, gr = geo.get("jax|HH|shield_geo"), geo.get("jax|RL|shield_geo")
    if gh and gr:
        w(f"- 효과는 경계 이탈이 많던 지휘관에 몰려 있다. 논문 방식 8개는 {sgn(gh['d_win'])}%p(p = {gh['p']}), RLlib 방식 8개는 "
          f"{sgn(gr['d_win'])}%p(p = {gr['p']})다. RLlib 방식은 원래 이탈이 적었다.")
    rows_g = [(t, v) for t, v in im.get("diag", {}).items() if "shield_geo" in v and "shield_own" in v]
    if rows_g:
        def kname2(t):
            return (f"RLlib {t.split('_s')[1].split('_')[0]}번" if "rllib" in t else
                    f"논문 방식 {t.split('_s')[1].split('_')[0]}번")
        w("- 경계 이탈(전투당, 안전장치만 → 경계 장치 추가): " + ", ".join(
            f"{kname2(t)} {v['shield_own']['boundary']:.2f} → {v['shield_geo']['boundary']:.2f}" for t, v in rows_g)
          + ". 승률은 " + ", ".join(f"{kname2(t)} {r1(v['shield_own']['win'])}% → {r1(v['shield_geo']['win'])}%"
                                    for t, v in rows_g) + ".")
    w("- 구한 기체가 늘어 무승부가 약간 늘었다(패배가 무승부로 바뀐 전투가 있다).")
    w("")
    w("### 방법 6. 혼합 지휘관")
    w("")
    w("학습된 지휘관의 결정을 두 가지 규칙으로만 덮어쓴다. (1) 적이 3 km 안에서 우리를 정면으로 겨누고(30° 이내) 우리가 "
      "적을 등지고 있으면(90° 넘음) 회피한다. (2) 가장 가까운 적이 4 km 밖이면 공격 대신 접근한다. 나머지는 지휘관이 "
      "고른 대로 한다.")
    w("")
    w(f"- 지휘관 4개: 4 km 제한만 {sgn(s1['gate4|3']['win'])}%p, 안전장치와 4 km 제한 {sgn(s1['shield_own_gate4|3']['win'])}%p"
      f"(안전장치만 {sgn(s1['shield_own|3']['win'])}%p보다 작음: 둘이 더해지지 않음).")
    w(f"- 지휘관 16개: 혼합 {famcell('ALL', 'hybrid')}, 혼합 + 안전장치 {famcell('ALL', 'hybrid_shield')}.")
    w(f"- JSBSim 확인(혼합 + 안전장치): {jsbcell('ALL', 'hybrid_shield')}.")
    hs, so = fi.get("ALL|hybrid_shield"), fi.get("ALL|shield_own")
    if hs and so:
        w(f"- 혼합 지휘관을 더하면 우리 편 추락이 오히려 늘었다(안전장치만 {so['own_crash']:.2f} → 혼합 + 안전장치 "
          f"{hs['own_crash']:.2f}대/전투). 위협받을 때 회피를 더 고르게 되고, 회피 기술이 지도 밖으로 나가는 일이 늘기 때문이다"
          "(방법 5의 경계 이탈과 같은 원인).")
    w("")
    w("### 방법 7. 안전장치를 켜고 다시 학습")
    w("")
    w("방법 2는 지휘관이 안전장치를 모르는 상태에서 켠 것이다. 안전장치가 있는 상태로 처음부터 학습하면 지휘관이 "
      "이를 믿고 더 공격적으로 싸우는 법을 배울 수 있다. RLlib 방식, 3000만 스텝, 시드 3개로 학습하고, 다 끝나면 "
      "안전장치 없이, 조건부 상대에 대해, 혼합 지휘관과 함께 평가한다.")
    w("")
    jx = os.path.join(BASE, "sim2sim_jax", "results_v4")
    base5 = [json.load(open(f"{jx}/table1_jax_x_base_maspo_rllib_s{i}_5M_3v3.json"))["summary"]["win"] * 100
             for i in range(1, 9) if os.path.exists(f"{jx}/table1_jax_x_base_maspo_rllib_s{i}_5M_3v3.json")]
    st5 = [(n, e["table1_shield"]["5M|3"]["win"]) for n, e in sorted(im.get("stage2", {}).items())
           if "5M|3" in e.get("table1_shield", {})]
    if st5 and base5:
        w(f"- 중간 결과(5M 스텝, 3대3 1000전): 안전장치를 켜고 학습한 지휘관 {', '.join(f'{r1(v)}%' for _, v in st5)}"
          f"(안전장치 켜고 평가). 같은 단계에서 안전장치 없이 학습한 RLlib 방식 {len(base5)}개는 {r1(min(base5))}~"
          f"{r1(max(base5))}%(평균 {r1(sum(base5) / len(base5))}%, 안전장치 없이 평가). 평가 조건이 달라 직접 비교는 "
          "30M에서 한다.")
    for name, e in sorted(im.get("stage2", {}).items()):
        t1 = e.get("table1_shield", {})
        if "30M|3" in t1:
            ns = e.get("noshield", {})
            w(f"- {name.replace('shield_rllib_s', '시드 ')} 30M(Table I 1000전): 안전장치 켜고 "
              + "/".join(r0(t1[f"30M|{n}"]["win"]) for n in (3, 5, 10) if f"30M|{n}" in t1) + "%(3/5/10대)"
              + (f", 끄고 " + "/".join(r0(ns[n]["win"]) for n in ("3", "5", "10") if n in ns) + "%" if ns else "")
              + (f", 조건부 상대 + 안전장치 {r0(e['condopp_shield']['3']['win'])}%" if "condopp_shield" in e else "")
              + (f", 혼합 지휘관 + 안전장치 {r0(e['hybrid_shield']['3']['win'])}%" if "hybrid_shield" in e else "") + ".")
    s2f = {c: fi.get(f"S2|{c}") for c in ("none", "shield_own", "safe_shield", "condopp_shield")}
    rlf = {c: fi.get(f"RL|{c}") for c in ("none", "shield_own", "safe_shield", "condopp_shield")}
    if s2f["shield_own"] and rlf["shield_own"]:
        cmp = [(lab, s2f[c], rlf[c]) for c, lab in (("shield_own", "안전장치 켜고"), ("none", "안전장치 끄고"),
                                                   ("safe_shield", "안전 기술 + 안전장치"),
                                                   ("condopp_shield", "조건부 상대 + 안전장치")) if s2f[c] and rlf[c]]
        w(f"- 같은 500전으로 비교(안전장치로 학습 {s2f['shield_own']['k']}개 대 기존 RLlib 방식 8개): "
          + "; ".join(f"{lab} {r1(a_['win'])}% 대 {r1(b_['win'])}%" for lab, a_, b_ in cmp) + ".")
        d_on = s2f["shield_own"]["win"] - rlf["shield_own"]["win"]
        inrange = (", 기존 RLlib 방식 8개의 범위 안" if rlf["shield_own"]["min_win"] <= s2f["shield_own"]["min_win"]
                   and s2f["shield_own"]["max_win"] <= rlf["shield_own"]["max_win"] else "")
        d_off = (s2f["none"]["win"] - rlf["none"]["win"]) if s2f["none"] and rlf["none"] else None
        w(f"- 해석(시드 {s2f['shield_own']['k']}개): 학습 때부터 안전장치를 켜도 3대3이 더 오르지 않았다"
          f"({sgn(d_on)}%p{inrange})."
          + (f" 대신 안전장치 없이 평가하면 {sgn(d_off)}%p로, 지휘관이 안전장치에 기대게 된다." if d_off is not None and d_off < -3
             else ""))
    w("")
    w("### 방법 8. 규칙 지휘관(비교 기준)")
    w("")
    w("학습하지 않은 규칙 지휘관은 '논문 방법의 개선'이 아니다. 대신 학습된 지휘관이 넘어야 할 기준선으로 쓴다. "
      "공격 거리(3~8 km)와 회피 거리(2~5 km)를 바꿔 가며 어느 조합이 가장 좋은지 본다(아래 5절).")
    w("")
    w("### 방법 9. 검증으로 시드 고르기")
    w("")
    w(f"같은 설정이라도 시드에 따라 3대3 승률이 {r1(min(rl3))}%에서 {r1(max(rl3))}%까지 다르다. 실제로 쓸 지휘관 하나를 "
      "고르는 것은 정당하지만, Table I 에피소드로 고르면 안 된다. 다른 시드의 검증 에피소드로 고르고, Table I 에피소드로 "
      "보고하며, 8개 평균도 함께 적는다.")
    w("")
    E = pl.get("ensemble", {})
    if E.get("prob|none"):
        en, e778, esg = E["prob|none"], E.get("prob|none|778"), E.get("prob|safe_shield_geo")
        w("### 방법 11. 지휘관 앙상블(11-12)")
        w("")
        w("지휘관 16개(공개 코드 방식 8개, RLlib 방식 8개)의 선택 확률을 평균해 행동 하나를 고른다. 다시 학습하지 않는다.")
        w("")
        w(f"- 같은 500전, 장치 없음: {r1(en['win'])}%(구성원 평균 {r1(en['members_mean'])}%, 가장 좋은 구성원 "
          f"{r1(en['members_max'])}%)." + (f" 새 전투 묶음(778): {r1(e778['win'])}%(구성원 평균 {r1(e778['members_mean'])}%, "
                                           f"{e778['members']}개 중 {e778['members_below']}개보다 높음)." if e778 else ""))
        if esg:
            w(f"- 안전 기술 + 안전장치 + 비행 경계 장치와 함께: {r1(esg['win'])}%(구성원 평균 {r1(esg['members_mean'])}%, "
              f"가장 좋은 구성원 {r1(esg['members_max'])}%).")
        w("- 해석: 평균 지휘관보다 확실히 낫다. 다만 장치가 없을 때는 가장 좋은 지휘관 하나를 넘지 못한다.")
        w("")
    M = pl.get("main")
    if M:
        RO = pl.get("rule_opponent") or {}
        ck = {c["check"]: c for c in pl.get("checks", [])}
        cw = lambda k: f"{r0(ck[k]['off']['win'])} → {r0(ck[k]['plan']['win'])}%" if k in ck else None
        w("### 방법 12. 시험 시점 계획: 시뮬레이션 미리 보기(11-12)")
        w("")
        w("결정할 때마다 기체를 한 대씩 정한다. 행동 세 가지를 같은 난수로 8번씩 15초 앞까지 JAX 시뮬레이터로 돌려 보고, "
          "짝지은 개선이 표준오차보다 클 때만 지휘관의 선택을 바꾼다. 학습된 가치(critic)는 쓰지 않는다. 상대 지휘관은 학습 때의 "
          "무작위 조합(40/40/20)으로 가정하고, 시험 상대(70/20/10)는 쓰지 않는다. 지휘관은 다시 학습하지 않는다.")
        w("")
        w(f"- Table I 3대3(100전씩): 지휘관 {M['k']}개 평균 {r1(M['off'])}% → {r1(M['plan'])}%, {M['up']}/{M['k']}개 상승"
          f"(부호 검정 p = {M['p_sign']:.0e}). RLlib 방식 {r1(M['rllib_off'])} → {r1(M['rllib_plan'])}%, 공개 코드 방식 "
          f"{r1(M['public_off'])} → {r1(M['public_plan'])}%.")
        w(f"- 이기는 방식: 전투당 격추(자멸 제외) {r1(M['kills_off'] - M['opp_crash_off'])} → "
          f"{r1(M['kills_plan'] - M['opp_crash_plan'])}대, 상대 자멸 {r1(M['opp_crash_off'])} → {r1(M['opp_crash_plan'])}대. "
          f"결정은 {r1(M['changed'])}%만 바뀐다.")
        b778 = [c for c in pl.get("checks", []) if c["check"] == "battle set 778"]
        rob = ([("새 전투 묶음", ", ".join(f"{r0(c['off']['win'])} → {r0(c['plan']['win'])}%" for c in b778))] if b778 else [])
        rob += [(lab, cw(k)) for k, lab in (("wrong hit probability (0.5, true 0.8)", "명중률을 잘못 알 때"),
                                           ("wrong opponent skills (JSBSim-trained)", "상대 조종을 잘못 알 때"),
                                           ("unlimited ammo", "탄약 무제한"), ("MA-PPO commander", "MA-PPO 지휘관"),
                                           ("safe skills + shield + geofence", "안전 장치와 함께")) if cw(k)]
        w("- 강건성: " + (f"규칙 상대(계획기는 모름) {r0(RO['off'])} → {r0(RO['plan'])}%(지휘관 {RO['k']}개); " if RO.get("k") else "")
          + "; ".join(f"{lab} {v}" for lab, v in rob) + ".")
        w(f"- 쓰는 정보: 모든 기체의 상태 전체와 비행 물리 모델(시뮬레이터 자체). 그래서 '모델 기반 시험 시점 계획'으로 따로 "
          f"보고한다. 계산량은 1g GPU 조각에서 100전에 약 {r1(M['wall_h'])}시간이다.")
        JB = pl.get("jsbsim") or {}      # 11-21 the planner in JSBSim battles (plan_summary.py jsbsim block)
        JM, JV = JB.get("main") or {}, JB.get("validation") or {}
        if JM.get("k"):
            k, kt = JM["k"], JM["k_total"]
            kl = lambda c: c.replace("RLlib s", "RLlib ").replace("public s", "공개 코드 ")
            left = [(f, [c.split(" s")[1] for c in JB.get("pending", []) if c.startswith(f + " s")])
                    for f in ("RLlib", "public")]
            left = ", ".join(f"{kl(f + ' s')}{'·'.join(n)}" for f, n in left if n)
            # 11-22: a commander that won all but n battles without the planner, the n all won with it, cannot get a
            # McNemar p below 2 / 2^n: report it apart instead of letting it set the bound for everyone
            rs_ = JB.get("per_commander") or []
            cap = lambda r: (r["wins_lost"] == 0 and r["mcnemar_p"] >= 0.05
                             and r["wins_gained"] == round(r["paired"] * (1 - r["off"]["win"] / 100)))
            capped, rest = [r for r in rs_ if cap(r)], [r for r in rs_ if not cap(r)]
            mcn = ((f"지휘관별 짝 비교(McNemar)의 p는 {k}개 중 {len(rest)}개가 {max(r['mcnemar_p'] for r in rest):.2g} 이하이고, "
                    f"두 실행을 독립 표본으로 읽어도(Fisher) {max(r['fisher_p'] for r in rest):.2g} 이하다. " if rest else "")
                   + "".join(f"{kl(r['commander'])}의 경우 계획 없이도 {r0(r['off']['win'])}전을 이겨 바뀔 수 있는 전투가 "
                             f"{r['wins_gained']}전뿐이었다. {r['wins_gained']}전을 모두 이겼지만 p는 {pfmt(r['mcnemar_p'])}보다 "
                             f"작아질 수 없다. " for r in capped))
            w(f"- **JSBSim 확인(" + (f"지휘관 {k}/{kt}, 잠정" if k < kt else f"지휘관 {k}개 모두, 최종") + ").** 결정마다 JSBSim의 모든 기체 상태를 "
              "JAX로 복사해 미리 보기를 계산하고, 고른 행동을 JSBSim에서 비행한다. 지휘관마다 Table I 3대3의 같은 100전"
              f"(100000~100099번)을 계획 없이 한 번, 미리 보기로 한 번 돌렸다. 평균 {h1(JM['off'])}% → {h1(JM['plan'])}%, "
              f"{JM['up']}/{k}개 상승(같은 지휘관의 JAX 결과는 {h1(JM['jax_off'])} → {h1(JM['jax_plan'])}%). "
              + mcn
              + (f"지휘관 단위 부호 검정: p = {pfmt(JM['p_sign'])}({JM['up']}/{k}개 상승; 지휘관 {k}개로는 p가 "
                 f"{pfmt(JM['p_sign_min'])}보다 작아질 수 없다). 최종 판정은 {kt}개가 끝난 뒤에 한다." if k < kt else
                 f"지휘관 단위 부호 검정: p = {JM['p_sign']:.0e}({JM['up']}/{k}개 상승"
                 + (f"; 지휘관 {k}개로는 p가 이보다 작아질 수 없다)." if k in (JM["up"], JM.get("down")) else ").")))
            w("  - 지휘관별(승률 %, 계획 없음 → 미리 보기): " + ", ".join(
                f"{kl(r['commander'])} {r0(r['off']['win'])} → {r0(r['plan']['win'])}" for r in JB["per_commander"])
              + (f". 남은 지휘관(실행 중이거나 대기열): {left}." if left else "."))
            w(f"  - 이기는 방식: 전투당 우리 추락 {JM['own_crash_off']:.2f} → {JM['own_crash_plan']:.2f}대, 격추 "
              f"{JM['shot_off']:.2f} → {JM['shot_plan']:.2f}대, 적 자멸 {JM['opp_crash_off']:.2f} → {JM['opp_crash_plan']:.2f}대. "
              f"결정은 {r1(JM['changed'])}%만 바뀐다. 100전에 약 {r1(JM['wall_h'])}시간(1g GPU 조각).")
            ck3 = JV.get("check_rllib_s3_300") or {}
            if JM.get("off_runs"):       # 11-22: every planner-off run so far, also those waiting for the planned run
                wt = JM.get("off_runs_waiting") or []
                same = ((f"저장된 JSBSim Table I 전투를 그대로 재현했다(" + ("지금까지 " if k < kt else "")
                         + f"계획 없음 실행 {JM['off_runs']}개, "
                         f"{JM['off_runs_identical']:,}/{JM['off_runs_paired']:,}전"
                         + (f"; 이 중 {len(wt)}개는 미리 보기 실행을 기다린다" if wt else "") + ")")
                        if JM.get("off_runs_all_identical") else
                        f"저장된 JSBSim Table I 전투와 {JM['off_runs_identical']:,}/{JM['off_runs_paired']:,}전이 같았다")
            else:
                same = (f"저장된 JSBSim Table I 전투를 그대로 재현했다(지휘관 {JM['identical_k']}개, {JM['identical']}/"
                        f"{JM['identical_paired']}전)" if JM.get("all_identical") else
                        f"저장된 JSBSim Table I 전투와 {JM['identical']}/{JM['identical_paired']}전이 같았다")
            w(f"  - 검증: 계획 없음 실행은 {same}. 복사한 상태로 계산한 지휘관 관측은 HHMARL 관측과 "
              f"{JV['obs_diff_max']:.0e} 안으로 같다(지휘관 결정 {JV['obs_diff_n']:,}번)."
              + (f" JAX로 옮긴 지휘관은 torch 지휘관과 같은 행동을 고른다(RLlib 3의 {ck3['battles']}전 확인에서 기체 결정 "
                 f"{ck3['decisions']:,}번 모두)." if ck3.get("decisions") and ck3.get("cmd_mismatch") == 0 else "")
              + (f" 미리 보기 실행(GPU)에서는 지휘관 자신의 선택이 torch와 기체 결정의 "
                 f"{100 * JV['plan_cmd_mismatch'] / JV['plan_decisions']:.2f}%에서 달랐다(CPU 실행에서는 "
                 f"{JV['off_decisions']:,}번 중 {JV['off_cmd_mismatch']}번)." if JV.get("plan_cmd_mismatch") else ""))
        else:
            w(f"- JSBSim 확인: {PENDING}.")
        w("- 실패한 설정: 학습된 가치를 쓴 짧은 미리 보기(1.5초, 6초)는 결정을 45~66% 바꾸며 승률을 떨어뜨렸다.")
        w("")
    w("### 아직 시도하지 않은 후보")
    w("")
    w("- **지휘관 수준의 고도 안전.** 위험한 고도에서는 공격 기술을 고르지 못하게 하거나 기술을 일찍 끝낸다(행동 가리기).")
    if not E.get("prob|none"):
        w("- **여러 시드의 앙상블.** 지휘관 여러 개의 선택 확률을 평균한다.")
    w("")
    w("### 연구 확장(11-09부터, 다시 학습)")
    w("")
    w("RLlib 방식 MA-SPO에서 한 가지씩만 바꿨다. 다양한 상대(B1)와 긴 전투 학습은 학습된 기준 지휘관(30M)에서 출발해 10M "
      "걸음을 더 학습하고, 같은 시드의 대조군과 짝지어 비교한다. 관측 보강(B2)과 목표 선택(B4)은 처음부터 30M 걸음 학습하고, "
      "같은 시드 번호의 기준 지휘관과 비교한다(짝지은 대조군이 아니다).")
    w("")
    pr, ar, pcm, ss = (ex.get(k0, {}) for k0 in ("paired", "arms", "per_commander", "same_seed"))

    def seeds_done(arm):  # finished seeds of an arm, '1~3' or '1·4·5' (Table I 10v10 is the last stage evaluation)
        ks = sorted(int(re.search(r"_s(\d+)_", t).group(1)) for t, m in pcm.get(arm, {}).items() if "T1_10" in m)
        if not ks:
            return "없음"
        return f"{ks[0]}~{ks[-1]}" if ks == list(range(ks[0], ks[-1] + 1)) else "·".join(map(str, ks))

    w("- **다양한 상대(B1).** 전투마다 상대 종류를 ⅓씩 뽑는다: 무작위 스크립트 조합(Table I의 70/20/10 근처, L1 거리 "
      "0.3 안은 뽑지 않음), 공격·회피 거리가 무작위인 규칙 지휘관(시험에 쓰는 5 km / 3 km 근처는 뽑지 않음), 이전 지휘관 "
      "8개(HH 1~4, RL 1~4; 5~8번은 교차 대전 시험용으로 남김).")
    sc = ex.get("scratch", {})
    w("  - 처음에는 논문 설정 그대로(150초 전투, 격추 보상) 처음부터 학습했다. 학습 중 격추가 늘지 않았고 Table I 3대3이 "
      + ", ".join(f"{k.replace('ext_poolobs_s1_', '관측 보강 포함 ').replace('ext_pool_s1_', '상대만 ')} {r1(v['win'])}%"
                  for k, v in sc.items())
      + "였다(같은 단계의 기준 지휘관 58~80%). 강한 상대가 ⅔라서 싸우는 법을 배우기 전에 피하는 쪽으로 굳었고, 달아나는 상대를 "
      "쫓다 지도 밖으로 나가는 추락이 많았다. 그래서 10M에서 멈췄다.")
    w(f"  - 그래서 학습된 기준 지휘관(RLlib 방식, 30M; 다양한 상대는 시드 {seeds_done('ftpool')}, 대조군은 시드 "
      f"{seeds_done('ftctrl')})에서 출발해 10M 걸음을 더 학습했다. 같은 지휘관을 논문 상대로 "
      "같은 만큼 더 학습한 대조군과 시드별로 짝지어 비교하므로, 추가 학습량이 아니라 상대 풀의 효과만 남는다. 학습 초기 기록에서 "
      "기준 지휘관은 150초 한 판에 스크립트 상대에게 0.15대, 규칙 상대에게 0.50대, 이전 지휘관에게 0.66대를 잃었다. 줄여야 할 "
      "약점이 이것이다.")

    def pd(arm, key):     # paired by seed: mean difference, seeds up, exact sign-flip p
        v = pr.get(f"{arm}|{key}")
        return (f"{sgn(v['d'])}%p({v['up']}/{v['k']}개 상승" + (f", p = {pfmt(v['p'])}" if v.get("p") is not None else "") + ")") if v else PENDING
    if pr.get("ftpool|T1_3"):
        w(f"  - 결과(150초 설정, 시드 {pr['ftpool|T1_3']['k']}개 짝): Table I 3대3 {pd('ftpool', 'T1_3')}, 규칙 상대 "
          f"{pd('ftpool', 'IMP_condopp')}, 교차 대전 {pd('ftpool', 'XP_heldout')}. 효과가 없다.")
    # 11-20: the battle-length pair, B2 and B4 read from ext_summary.json (no hard-coded verdicts); 11-22: final wording once
    # every seed of an arm is in, B2 / B4 against the baseline of the same seed number (ext_summary.json same_seed)
    bs = ar.get("base", {})

    def ndone(arm):      # finished commanders of an arm (Table I 10v10 is the last stage evaluation)
        return sum("T1_10" in m for m in pcm.get(arm, {}).values())

    def ntot(arm):       # commanders of an arm (report_v4/ext_summary.py ARMS)
        return len(pcm.get(arm, {}))

    def minp(k):         # smallest two-sided sign / sign-flip p with k seeds
        return pfmt(2 / 2 ** k)

    lb = pr.get("ftctrlh|T1_3")
    if lb:
        k, kt = lb["k"], ntot("ftctrlh") or 8
        sd3 = []           # per seed at Table I 3v3: long battles minus the 150-s control
        for i in range(1, kt + 1):
            c0 = pcm.get("ftctrl", {}).get(f"ext_ftctrl_s{i}_40M", {})
            h0 = pcm.get("ftctrlh", {}).get(f"ext_ftctrlh_s{i}_40M", {})
            if "T1_3" in c0 and "T1_3" in h0:
                sd3.append((h0["T1_3"]["win"] - c0["T1_3"]["win"], i))
        least = sorted(sd3)[:2] if len(sd3) > 3 else []
        w(f"  - 긴 전투 학습: 학습 전투를 Table I와 같은 1000걸음으로 늘리고, 승패 보상을 주고, 기체당 사격 횟수를 전투마다 "
          f"5~1000회 중에서 뽑는다. 같은 양을 논문 설정(150초)으로 더 학습한 대조군과 시드별로 짝지어 비교한다(시드 {k}개"
          + (", 최종" if k >= kt else f"/{kt}개, 잠정") + "). "
          f"장치 없이: Table I 3대3 {pd('ftctrlh', 'T1_3')}, 5대5 {pd('ftctrlh', 'T1_5')}, 10대10 {pd('ftctrlh', 'T1_10')}, "
          f"JSBSim 3대3 {pd('ftctrlh', 'JSB_3')}, 5대5 {pd('ftctrlh', 'JSB_5')}, 10대10 {pd('ftctrlh', 'JSB_10')}, "
          f"규칙 상대 {pd('ftctrlh', 'IMP_condopp')}, 교차 대전 {pd('ftctrlh', 'XP_heldout')}."
          + (" 3대3에서 가장 적게 오른 시드: " + ", ".join(f"시드 {i} {sgn(x)}%p" for x, i in least) + "." if least else ""))
        def mc(arm, f):    # Table I 3v3 per-battle counts, means over the paired seeds only
            e = pr.get(f"ftctrlh|T1_3|{f}")
            return None if not e or "mean" not in e else e["mean"] if arm == "ftctrlh" else e["mean_ref"]
        oc = pr.get("ftctrlh|T1_3|own_crash")
        if oc and all(mc(a0, f0) is not None for a0 in ("ftctrl", "ftctrlh") for f0 in ("own_crash", "shot", "opp_crash")):
            w(f"  - 이기는 방식(Table I 3대3, 전투당): 우리 추락 {mc('ftctrl', 'own_crash'):.2f} → {mc('ftctrlh', 'own_crash'):.2f}대"
              f"({oc['k'] - oc['up']}/{oc['k']}개 감소), 우리가 격추한 적 {mc('ftctrl', 'shot'):.2f} → {mc('ftctrlh', 'shot'):.2f}대, "
              f"적 자멸 {mc('ftctrl', 'opp_crash'):.2f} → {mc('ftctrlh', 'opp_crash'):.2f}대. "
              + ("이득은 주로 덜 추락해서 생긴다. 적을 더 많이 격추하지는 않는다."
                 if mc("ftctrlh", "own_crash") < mc("ftctrl", "own_crash") and mc("ftctrlh", "shot") <= mc("ftctrl", "shot") else ""))
        w(f"  - 장치와 함께: 안전장치 {pd('ftctrlh', 'IMP_shield_own')}, 안전 기술 + 안전장치 {pd('ftctrlh', 'IMP_safe_shield')}, "
          f"안전 기술 + 안전장치 + 비행 경계 장치 {pd('ftctrlh', 'IMP_safe_shield_geo')}, 규칙 상대 + 안전장치 "
          f"{pd('ftctrlh', 'IMP_condopp_shield')}. 탄약 무제한 3대3 {pd('ftctrlh', 'AMMO_3')}, 10대10 {pd('ftctrlh', 'AMMO_10')}. "
          f"처음 보는 교전형 상대(교전 70%) 3대3 {pd('ftctrlh', 'FR_engage_3v3')}, 5대5 {pd('ftctrlh', 'FR_engage_5v5')}.")
        s0, c0 = ss.get("ftctrlh|T1_3"), ss.get("ftctrl|T1_3")
        if s0 and c0:
            w(f"  - 시작점(같은 시드의 30M 기준 지휘관)과 비교(Table I 3대3): 긴 전투 {sgn(s0['d'])}%p({s0['up']}/{s0['k']}개 상승, "
              f"p = {pfmt(s0['p'])}), 150초 대조군 {sgn(c0['d'])}%p({c0['up']}/{c0['k']}개 상승, p = {pfmt(c0['p'])})."
              + (" 짝 비교의 차이 중 일부는 150초 대조군이 시작점보다 낮아진 데서 온다." if c0["d"] < 0 < s0["d"] else ""))
        a3, dv = lb, pr.get("ftctrlh|IMP_safe_shield_geo")
        verdict = ("장치 없이 쓰면 오른다" if a3["d"] > 0 and 2 * a3["up"] > a3["k"] else "장치 없이 써도 오르지 않는다")
        if dv:
            verdict += (". 장치를 모두 켜면 이득이 없다" if dv["d"] <= 0 else ". 장치를 모두 켜도 이득이 남는다")
        w(f"  - {'최종 판정' if k >= kt else '지금 판정'}: {verdict}." + (f" 시드 {k}/{kt}개 결과라 잠정이다." if k < kt else "")
          + f" p는 시드별 짝 차이의 부호 뒤집기 검정(정확, 양쪽)이다. 시드 {k}개로는 p가 {minp(k)}보다 작아질 수 없다.")
        if pr.get("ftpoolh|T1_3"):
            w(f"  - 긴 전투에 다양한 상대를 더하면(긴 전투 대조군과 짝, 시드 {pr['ftpoolh|T1_3']['k']}개): Table I 3대3 "
              f"{pd('ftpoolh', 'T1_3')}, 규칙 상대 {pd('ftpoolh', 'IMP_condopp')}, 교차 대전 {pd('ftpoolh', 'XP_heldout')}. "
              f"시드 {pr['ftpoolh|T1_3']['k']}개로는 p가 {minp(pr['ftpoolh|T1_3']['k'])}보다 작아질 수 없다.")

    def vs_base(arm, key, lab):   # one arm's mean against all 8 RLlib-style baselines (exact permutation p)
        e, b = ar.get(arm, {}).get(key), bs.get(key)
        if not (e and b):
            return f"{lab} {PENDING}"
        rng = f"{r1(b['min'])}~{r1(b['max'])}%" + ("" if b["k"] == 8 else f", 측정된 기준 {b['k']}개")
        return (f"{lab} {r1(e['win'])}%(기준 {r1(b['win'])}%, 범위 {rng}"
                + (f", p = {pfmt(e['p'])}" if e.get("p") is not None else "") + ")")

    def ssd(arm, key, lab):       # against the baseline of the same seed number (exact sign test over seeds)
        v = ss.get(f"{arm}|{key}")
        if not v:
            return f"{lab} {PENDING}"
        return (f"{lab} {r1(v['mean'])}%(같은 시드 기준 {r1(v['mean_ref'])}%, {sgn(v['d'])}%p, {v['k']}개 중 {v['up']}개 높음"
                + (f", p = {pfmt(v['p_sign'])}" if v.get("p_sign") is not None else "") + ")")

    def per_seed(arm):            # Table I 3v3 per seed against the same-seed baseline
        v = ss.get(f"{arm}|T1_3")
        if not v:
            return ""
        low = v["down"]
        return ("같은 시드 번호의 기준 지휘관과 비교(Table I 3대3): "
                + (f"{v['k']}개 모두 낮다(" if low == v["k"] else f"{v['k']}개 중 {low}개가 낮다(")
                + ", ".join(f"시드 {s0} {sgn(a0 - b0)}" for s0, a0, b0 in zip(v["seeds"], v["vals"], v["ref"])) + "%p).")

    def xpline(arm):              # cross-play against the held-out commanders, against the baselines measured
        v = [m["XP_heldout"]["win"] for m in pcm.get(arm, {}).values() if "XP_heldout" in m]
        b = [m["XP_heldout"]["win"] for m in pcm.get("base", {}).values() if "XP_heldout" in m]
        if not (v and b):
            return ""
        s0 = ss.get(f"{arm}|XP_heldout")
        if s0 and s0["k"] == len(v):   # every seed's own baseline measured (11-23): same-seed comparison
            return ssd(arm, "XP_heldout", "교차 대전(시험용 학습 지휘관 상대):") + "."
        rel = "모두 낮다" if max(v) < min(b) else ("모두 높다" if min(v) > max(b) else "겹친다")
        tail = "." if len(b) == 8 else f"(기준 8개 중 {len(b)}개만 측정됨)."
        f1 = lambda x: f"{x:.1f}"   # as the English page; r1 would turn the exact tie 53.65 into 53.6
        return (f"교차 대전(시험용 학습 지휘관 상대): {len(v)}개가 {f1(min(v))}~{f1(max(v))}%로, 측정된 기준 {len(b)}개"
                f"({f1(min(b))}~{f1(max(b))}%)보다 {rel}" if rel != "겹친다" else
                f"교차 대전(시험용 학습 지휘관 상대): {len(v)}개가 {f1(min(v))}~{f1(max(v))}%, 측정된 기준 {len(b)}개는 "
                f"{f1(min(b))}~{f1(max(b))}%다") + tail

    def verdict_ko(arm):          # Table I 3v3 against the same-seed baselines, and the share of measures below them
        t = ss.get(f"{arm}|T1_3")
        ms = [v for key, v in ss.items() if key.startswith(arm + "|") and "|CURVE" not in key and v["k"] >= 3]
        low = sum(v["d"] < 0 for v in ms)
        s = "Table I 3대3에서 오른다" if t["d"] > 0 and 2 * t["up"] > t["k"] else "Table I 3대3에서 이득이 없다"
        if ms and 3 * low >= 2 * len(ms):
            s += f". 같은 시드 기준보다 낮은 평가가 {len(ms)}개 중 {low}개다"
        return s

    def arm_block(arm, keys):
        n_, t_ = ndone(arm), ntot(arm)
        v3 = ss.get(f"{arm}|T1_3")
        w(f"  - 시드 {n_}/{t_}개 결과(" + ("최종" if n_ >= t_ else "잠정") + "), 같은 시드 번호의 기준 지휘관과 비교: "
          + "; ".join(ssd(arm, k0, lab) for k0, lab in keys) + ".")
        w(f"  - {per_seed(arm)}")
        xl = xpline(arm)
        if xl:
            w(f"  - {xl}")
        w(f"  - 기준 8개 전체와 비교(순열검정): {vs_base(arm, 'T1_3', 'Table I 3대3')}.")
        w(f"  - {'최종 판정' if n_ >= t_ else '지금 판정(잠정)'}: {verdict_ko(arm)}. 처음부터 따로 학습했으므로 짝지은 대조군이 "
          f"아니라 같은 시드끼리의 비교다. p는 시드에 대한 정확 부호 검정(양쪽)이다. 시드 {v3['k']}개로는 "
          f"{minp(v3['k'])}보다 작아질 수 없다." + ("" if n_ >= t_ else " 남은 시드는 학습 중이거나 대기 중이다."))

    w("- **지휘관 관측 보강(B2).** 아군·적 생존 비율, 내 남은 탄약, 팀 남은 탄약, 6초 뒤 고도 여유, 지도 가장자리까지 "
      f"여유를 지휘관 관측에 더한다. 논문 상대로 처음부터 학습, 시드 {ntot('obs') or 5}개.")
    if ss.get("obs|T1_3"):
        arm_block("obs", (("T1_3", "Table I 3대3"), ("T1_10", "10대10"), ("IMP_none", "같은 500전 장치 없이"),
                          ("IMP_condopp", "규칙 상대"), ("JSB_3", "JSBSim 3대3"),
                          ("IMP_safe_shield_geo", "안전 기술 + 안전장치 + 비행 경계 장치")))
        ob = ar.get("obs", {})
        if (ob.get("IMP_none", {}).get("own_crash") is not None and bs.get("IMP_none", {}).get("own_crash") is not None
                and ob["IMP_none"]["own_crash"] > bs["IMP_none"]["own_crash"]):
            w(f"  - 장치 없이 우리 추락이 전투당 {ob['IMP_none']['own_crash']:.2f}대로 기준 8개({bs['IMP_none']['own_crash']:.2f}대)보다 많다.")
    w("- **목표 선택(B4).** 지휘관이 행동과 함께 가장 가까운 적과 두 번째로 가까운 적 중 목표를 고르고, 기술은 고른 적을 "
      f"보고 비행한다. 시드 {ntot('tgt') or 5}개.")
    if ss.get("tgt|T1_3"):
        arm_block("tgt", (("T1_3", "Table I 3대3"), ("JSB_3", "JSBSim 3대3"), ("IMP_condopp", "규칙 상대"),
                          ("MIX_3", "학습 상대 조합(40/40/20) 3대3"), ("IMP_safe_shield_geo", "안전 기술 + 안전장치 + 비행 경계 장치")))
    w("- **평가.** Table I(JAX, JSBSim), 같은 500전에서 안전장치·안전 기술·경계 장치 조합, 조건부 상대(시험용 5 km / 3 km), "
      "처음 보는 조건, 탄약 무제한(탄약 소진을 노리는 꼼수 확인), 시험용으로 남긴 지휘관과의 교차 대전. "
      "결과는 `report_v4/ext_summary.py`가 모은다.")
    w("")
    w("## 4. 진행 상황")
    w("")
    done = lambda f, c: (fi.get(f"{f}|{c}") or {}).get("k", 0)
    w(f"- 개선 평가 A(논문 방식 지휘관 8개 × 7조건, 3대3 500전): 'none' {done('HH', 'none')}/8, "
      f"안전장치 {done('HH', 'shield_own')}/8, 안전 기술 {done('HH', 'safe_own')}/8, 혼합 {done('HH', 'hybrid')}/8.")
    w(f"- 개선 평가 B(RLlib 방식 8개 × 7조건 + 규칙 sweep 12개 + 추락 원인 8개): 'none' {done('RL', 'none')}/8, "
      f"규칙 sweep {sum(1 for k in im.get('rule', {}) if '|' in k) - (1 if '5|3' in im.get('rule', {}) else 0)}/12, "
      f"추락 원인 {sum(len(v) for v in im.get('diag', {}).values())}/8.")
    w(f"- 안전기술 + 안전장치(16개): {done('ALL', 'safe_shield')}/16.")
    w(f"- 안전장치로 다시 학습(시드 3개): {s2stat()}.")
    jk = lambda c: (im.get("jsbsim_cond", {}).get(f"ALL|{c}") or {}).get("k", 0)
    w(f"- JSBSim 확인(16개 × 300전, CPU 코어 8개, 한 번에 하나씩): 안전장치 {jk('shield')}/16, 혼합 + 안전장치 "
      f"{jk('hybrid_shield')}/16, 안전 기술 {jk('safe')}/16, 안전 기술 + 안전장치 {jk('safe_shield')}/16, 규칙 + 안전장치 "
      f"{1 if im.get('jsbsim_rule_shield') else 0}/1, 안전장치 + 비행 경계 장치 {jk('shield_geo')}/16, 안전 기술 + 안전장치 + "
      f"비행 경계 장치 {jk('safe_shield_geo')}/16.")
    w("")
    w("## 5. 결과 표")
    w("")
    w("각 지휘관마다 같은 500전(시드 777)으로 조건만 바꿨다. 괄호 안은 같은 지휘관의 'none'과의 차이 평균, 오른 지휘관 수, "
      "부호 뒤집기 순열검정 p다.")
    w("")
    w("| 조건 | 논문 방식 8개 | RLlib 방식 8개 | 전체 16개 | 우리 편 추락/전투 (16개) |")
    w("|---|---|---|---|---|")
    labs = {"none": "바꾸지 않음", "shield_own": "안전장치(우리 편)", "safe_own": "안전 공격 기술(우리 편)",
            "safe_shield": "안전 공격 기술 + 안전장치", "shield_fence": "안전장치 + 경계 규칙",
            "safe_shield_fence": "안전 기술 + 안전장치 + 경계 규칙", "hybrid": "혼합 지휘관",
            "hybrid_shield": "혼합 지휘관 + 안전장치", "condopp": "조건부 공격 상대(강건성)",
            "condopp_shield": "조건부 공격 상대 + 우리 편 안전장치", "shield_geo": "안전장치 + 비행 경계 장치",
            "safe_shield_geo": "안전 기술 + 안전장치 + 비행 경계 장치"}
    for c, lab in labs.items():
        w(f"| {lab} | {famcell('HH', c)} | {famcell('RL', c)} | {famcell('ALL', c)} | {crashcell('ALL', c)} |")
    w("")
    rr = im.get("rule", {})
    if any("|" in k for k in rr):
        w("규칙 지휘관(3대3, 500전, 승/무/패 %):")
        w("")
        w("| 공격 거리 \\ 회피 거리 | 2 km | 3 km | 5 km |")
        w("|---|---|---|---|")
        for att in (3, 4, 5, 6, 8):
            cells = [rr.get(f"{att}|{d}") for d in (2, 3, 5)]
            w(f"| {att} km | " + " | ".join(f"{r0(c['win'])}/{r0(c['draw'])}/{r0(c['loss'])}" if c else PENDING
                                            for c in cells) + " |")
        w("")
    jc = im.get("jsbsim_cond", {})
    if jc:
        w("JSBSim 확인(지휘관마다 저장된 JSBSim Table I와 같은 300전을 바꾼 뒤 다시 돌림, 3대3):")
        w("")
        w("| 조건 | 논문 방식 8개 | RLlib 방식 8개 | 전체 16개 |")
        w("|---|---|---|---|")
        for c, lab in (("shield", "안전장치"), ("hybrid_shield", "혼합 지휘관 + 안전장치"), ("safe", "안전 공격 기술"),
                       ("safe_shield", "안전 공격 기술 + 안전장치"), ("shield_geo", "안전장치 + 비행 경계 장치"),
                       ("safe_shield_geo", "안전 기술 + 안전장치 + 비행 경계 장치")):
            if any(f"{f}|{c}" in jc for f in ("HH", "RL", "ALL")):
                w(f"| {lab} | {jsbcell('HH', c)} | {jsbcell('RL', c)} | {jsbcell('ALL', c)} |")
        rj = im.get("jsbsim_rule_shield")
        if rj:
            w(f"| 규칙 지휘관 + 안전장치 | – | – | {r1(rj['win'])}% (승/무/패 {r0(rj['win'])}/{r0(rj['draw'])}/{r0(rj['loss'])}) |")
        w("")
    dg = im.get("diag", {})
    if dg:
        w("추락 원인(우리 편, 전투당):")
        w("")
        w("| 지휘관 | 조건 | 승률 | 추락 | 바닥 | 천장 | 경계 | 과부하 |")
        w("|---|---|---|---|---|---|---|---|")
        for t, v in dg.items():
            for c, d in v.items():
                w(f"| {t} | {dict(none='없음', shield_own='안전장치', shield_fence='안전장치 + 경계 규칙', shield_geo='안전장치 + 비행 경계 장치')[c]} | {r1(d['win'])}% | {d['crashes']:.2f} | "
                  f"{d['floor']:.2f} | {d['ceiling']:.2f} | {d['boundary']:.2f} | {d['overload']:.2f} |")
        w("")
    s2 = im.get("stage2", {})
    if s2:
        w("안전장치를 켜고 학습한 지휘관(Table I, 1000전, 안전장치 켬):")
        w("")
        for name, e in s2.items():
            t1 = e.get("table1_shield", {})
            w(f"- {name}: " + (", ".join(f"{k.replace('|', ' ')}v{k.split('|')[1]} {r1(v['win'])}%" for k, v in t1.items())
                                 or PENDING)
              + "".join(f"; {c} " + "/".join(r1(v["win"]) for v in e[c].values())
                        for c in ("noshield", "condopp_shield", "hybrid_shield") if c in e))
        w("")
    w("## 6. 한계")
    w("")
    w("- 지휘관마다 500전 한 번씩이라 지휘관 하나의 승률은 ±4%p(95%) 정도 흔들린다. 그래서 지휘관 16개의 평균 차이와 "
      "오른 지휘관 수를 함께 본다.")
    w("- JSBSim 확인이 끝나지 않은 조건은 JAX 결과만 있다. 확인 전까지는 잠정 결과로 둔다.")
    w("- 안전장치와 안전 기술은 우리 편만 쓴다. 논문 방법과 비교할 때는 '추가 장치'로 따로 적는다.")
    co, cs = fi.get("ALL|condopp"), fi.get("ALL|condopp_shield")
    if co and cs:
        w(f"- 상대가 조건부로 공격하면 승률이 크게 떨어진다(지휘관 16개 {sgn(co['d_win'])}%p). 우리 편 안전장치를 켜면 낙폭이 "
          f"{sgn(cs['d_win'])}%p로 줄어든다(우리 편 추락 {co['own_crash']:.2f} → {cs['own_crash']:.2f}대/전투). 남은 낙폭은 지휘관이 "
          "Table I 상대에 맞춰져 있기 때문으로 보인다. 이 강건성 문제는 3대3 승률과 따로 다룬다.")
    else:
        w(f"- 상대가 조건부로 공격하면 승률이 크게 떨어진다(지휘관 4개 {sgn(s1['condopp|3']['win'])}%p). 지금 지휘관들은 "
          "Table I 상대에 맞춰져 있다. 이 강건성 문제는 3대3 승률과 따로 다룬다.")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
