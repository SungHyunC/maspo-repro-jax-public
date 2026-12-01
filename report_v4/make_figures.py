"""Figures and summary numbers of the v4 report (2026-10-19), read from the result files.
usage: sim2sim_jax/.venv/bin/python report_v4/make_figures.py
writes report_v4/fig_*.svg (used by build_report.py) and fig_*.pdf, and report_v4/numbers.json"""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JX = os.path.join(BASE, "sim2sim_jax")
OUT = os.path.join(BASE, "report_v4")
R4, RC = os.path.join(JX, "results_v4"), os.path.join(JX, "results_v4cpu")
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "svg.fonttype": "path"})
for f in font_manager.fontManager.ttflist:          # the .ttc registers its first face name; use it
    if f.fname.endswith("NotoSansCJK-Regular.ttc"):
        plt.rcParams["font.family"] = f.name
        break


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def summ(path):
    try:
        return json.load(open(path)).get("summary")
    except (OSError, ValueError):
        return None


def table1(res_dir, sim, name):
    out = {}
    for n in (3, 5, 10):
        s = summ(os.path.join(res_dir, f"table1_{sim}_{name}_{n}v{n}.json"))
        if s:
            out[n] = (100 * s["win"], 100 * s["draw"], 100 * s["loss"], s.get("episodes"))
    return out


def log(path):
    try:
        return [json.loads(l) for l in open(path)]
    except OSError:
        return []


def smooth(ys, w=7):
    return [sum(ys[max(0, i - w // 2): i + w // 2 + 1]) / len(ys[max(0, i - w // 2): i + w // 2 + 1])
            for i in range(len(ys))]


numbers = {}

# ---------------------------------------------------------------- Fig. 0: the two pipelines
fig, ax = plt.subplots(figsize=(9.2, 3.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 44)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, weight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, text="", color="#333333", style="-|>", ls="-", tx=0, ty=0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11, color=color, lw=1.2,
                                 linestyle=ls))
    if text:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, ha="center", va="center", fontsize=7.2, color=color)


ax.text(0, 40.5, "CPU · JSBSim (HHMARL 공개 코드, 논문 시뮬레이터)", fontsize=8.6, weight="bold", color="#555555")
ax.text(0, 3.0, "GPU · JAX 재구현 (sim2sim_jax, 직접 구현)", fontsize=8.6, weight="bold", color="#1f5fa0")
box(1, 28, 26, 10, "스킬 24개 학습\n(3스킬 × 2기종 × L1–L4)\n약 94시간", "#eeeeee")
box(37, 28, 26, 10, "지휘관 학습 30M\n약 6일 (추정, 미실행)", "#f6f6f6", ec="#999999")
box(73, 28, 26, 10, "Table I · 결투 평가\n(JSBSim)", "#fff4d6", bold=True)
box(1, 7, 26, 10, "스킬 24개 학습\n약 20시간", "#dbe9f7")
box(37, 7, 26, 10, "지휘관 학습 30M\n약 21시간", "#dbe9f7")
box(73, 7, 26, 10, "Table I 평가\n(JAX, 1000판)", "#dbe9f7")
arrow(27.8, 33, 36.2, 33, color="#999999", ls="--")
arrow(63.8, 33, 72.2, 33, color="#999999", ls="--")
arrow(27.8, 12, 36.2, 12)
arrow(63.8, 12, 72.2, 12)
arrow(56, 17.8, 76, 27.2, "학습한 정책을 내보내\nJSBSim에서 평가 (검증)", color="#c0392b", tx=-13, ty=2.5)
arrow(14, 27.2, 42, 17.8, "CPU에서 학습한 스킬로\nGPU 지휘관 학습", color="#2e7d32", tx=-16, ty=0)
save(fig, "fig_pipeline")

# ---------------------------------------------------------------- Fig. 1: L2 collapse and its fixes
variants = [("runs_v4_collapsed", "① 연속 행동 그대로 (평균·표준편차 제한 없음, 스케줄 레벨마다 재시작)", "#d62728"),
            ("runs_v4_tc_L2_collapsed", "② 수정 1: tanh 평균 + 표준편차 ≤ 1", "#ff7f0e"),
            ("runs_v4_cont_L2L4", "③ 수정 1+2: 학습률·엔트로피 스케줄을 레벨 간 이어감", "#7f7f7f"),
            ("runs_v4", "④ 수정 1+2+3: 학습률은 이어가고 엔트로피만 레벨마다 재시작 (최종)", "#2ca02c")]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
for d, label, c in variants:
    for ax, (task, key, title) in zip(axes, (("cannon_L2_f16", "agent_crashed", "공격 스킬 F-16 L2: 추락률"),
                                              ("cannon_L2_f16", "opp_killed", "공격 스킬 F-16 L2: 격추율"),
                                              ("escape_L2_f16", "agent_crashed", "회피 스킬 F-16 L2: 추락률"))):
        r = log(os.path.join(JX, d, task, "train_log.jsonl"))
        if not r:
            continue
        ax.plot([x["step"] / 1e6 for x in r], smooth([x[key] for x in r]), color=c, lw=1.3,
                label=label if task == "cannon_L2_f16" and key == "agent_crashed" else None)
        ax.set_title(title)
        ax.set_xlabel("L2 학습 스텝 (M)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
fig.legend(loc="lower center", ncol=2, fontsize=7.2, frameon=False)
fig.tight_layout(rect=(0, 0.16, 1, 1))
save(fig, "fig_l2_fixes")

# ---------------------------------------------------------------- Fig. 2: sim2sim agreement
pairs = [("maspo_2M", "maspo_2M", R4), ("mamars_2M", "mamars_2M", R4), ("mappo_2M", "mappo_2M", R4),
         ("maspo", "maspo", R4), ("mamars", "mamars", R4),
         ("x_x2_aggr_h1000_win10_5M", "x_x2_5M", R4), ("x_x4_aggr_h1000_win10_draw5_5M", "x_x4_5M", R4),
         ("x_x6_ftA30_35M", "x_x6_35M", R4), ("x_x8_ftA30_s2_35M", "x_x8_35M", R4),
         ("x_x10_ftA30_s3_35M", "x_x10_35M", R4), ("x_x7_ftMARS30_35M", "x_x7_35M", R4),
         ("x_x13_ftMARS30_s2_35M", "x_x13_35M", R4), ("x_x14_ftMARS30_s3_35M", "x_x14_35M", R4),
         ("x_v1_ftA30_mixed_35M", "x_v1_35M", R4), ("x_v1_ftA30_mixed_s2_35M", "x_v1_s2_35M", R4),
         ("x_v1_ftA30_mixed_s3_35M", "x_v1_s3_35M", R4),
         ("cmars_ft_35M", "cpu_cmars_ft_35M", RC), ("cmars_ftmix_35M", "cpu_cmars_ftmix_35M", RC),
         ("cspo_s2_ft_35M", "cpu_cspo_s2_ft_35M", RC), ("cspo_x4_15M", "cpu_cspo_x4_15M", RC),
         ("cspo_x4_25M", "cpu_cspo_x4_25M", RC), ("cspo_s2_ftmix_35M", "cpu_cspo_s2_ftmix_35M", RC),
         ("cspo_ftmix_35M", "cpu_cspo_ftmix_35M", RC), ("cspo_ft_35M", "cpu_cspo_ft_35M", RC),
         ("cspo_30M", "cpu_cspo_30M", RC), ("cspo_s2_30M", "cpu_cspo_s2_30M", RC), ("cmars_30M", "cpu_cmars_30M", RC)]
cmd_pts = []
for jn, sn, rd in pairs:
    a, b = table1(rd, "jax", jn), table1(rd, "jsbsim", sn)
    for n in (3, 5, 10):
        if n in a and n in b:
            wa, wb = a[n][0] / 100, b[n][0] / 100
            se = math.sqrt(wa * (1 - wa) / a[n][3] + wb * (1 - wb) / b[n][3])
            cmd_pts.append((a[n][0], b[n][0], n, (wb - wa) / se if se else 0.0, jn))
skill_pts = []
for f in sorted(glob.glob(os.path.join(R4, "check_*_jax.json"))):
    sa, sb = summ(f), summ(f.replace("_jax.json", "_jsbsim.json"))
    if sa and sb:
        skill_pts.append((sa["mean_return"], sb["mean_return"], "cpu" if "check_cpu_" in f else "jax"))
d_cmd = [y - x for x, y, *_ in cmd_pts]
d_sk = [y - x for x, y, _ in skill_pts]
numbers["sim2sim_commander"] = {
    "pairs": len(cmd_pts), "mean_abs_diff_pp": sum(map(abs, d_cmd)) / len(d_cmd),
    "mean_signed_diff_pp": sum(d_cmd) / len(d_cmd), "max_abs_diff_pp": max(map(abs, d_cmd)),
    "outside_95ci": sum(1 for p in cmd_pts if abs(p[3]) > 1.96),
    "largest": sorted(((round(abs(y - x), 1), jn, n) for x, y, n, _, jn in cmd_pts), reverse=True)[:3]}
numbers["sim2sim_skill"] = {"pairs": len(skill_pts), "mean_abs_diff_reward": sum(map(abs, d_sk)) / len(d_sk),
                            "max_abs_diff_reward": max(map(abs, d_sk))}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
for src, mk, lab in (("jax", "o", "JAX에서 학습한 스킬"), ("cpu", "^", "JSBSim(CPU)에서 학습한 스킬")):
    p = [(x, y) for x, y, s in skill_pts if s == src]
    axes[0].scatter([x for x, _ in p], [y for _, y in p], s=14, marker=mk, alpha=0.75, label=f"{lab} ({len(p)}개)")
lo = min(min(x, y) for x, y, _ in skill_pts) - 1
hi = max(max(x, y) for x, y, _ in skill_pts) + 1
axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
axes[0].set_xlabel("JAX에서 평가한 평균 보상")
axes[0].set_ylabel("JSBSim에서 평가한 평균 보상")
axes[0].set_title("스킬 24종 × 2 (같은 정책, 두 시뮬레이터)")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3)
for n, c in ((3, "#1f77b4"), (5, "#ff7f0e"), (10, "#2ca02c")):
    p = [(x, y) for x, y, m, *_ in cmd_pts if m == n]
    axes[1].scatter([x for x, _ in p], [y for _, y in p], s=16, color=c, alpha=0.8, label=f"{n}대{n} ({len(p)}쌍)")
axes[1].plot([0, 100], [0, 100], "k--", lw=0.8)
axes[1].set_xlim(30, 102)
axes[1].set_ylim(30, 102)
axes[1].set_xlabel("JAX에서 평가한 승률 (%, 1000판)")
axes[1].set_ylabel("JSBSim에서 평가한 승률 (%, 100–300판)")
axes[1].set_title("지휘관 Table I 승률")
axes[1].legend(fontsize=7, loc="lower right")
axes[1].text(32, 97, f"{len(cmd_pts)}쌍: 평균 |차이| {numbers['sim2sim_commander']['mean_abs_diff_pp']:.1f}%p\n"
             f"평균 차이(JSBSim−JAX) {numbers['sim2sim_commander']['mean_signed_diff_pp']:+.1f}%p",
             fontsize=7.2, va="top")
axes[1].grid(alpha=0.3)
fig.tight_layout()
save(fig, "fig_sim2sim")


# ---------------------------------------------------------------- Fig. 3: Table I comparison (all v4 bars in JAX)
def seeds(rd, sim, names):
    vals = {n: [] for n in (3, 5, 10)}
    for nm in names:
        t = table1(rd, sim, nm)
        for n in vals:
            if n in t:
                vals[n].append(t[n][0])
    return vals


paper = {3: [90], 5: [87], 10: [83]}
groups = [("논문 MA-SPO (보고값)", paper, "#444444", ""),
          ("이전 v3 (이산 행동, CPU, 2M)", {3: [37], 5: [30], 10: [21]}, "#bbbbbb", ""),
          ("v4 논문 방식 30M (기준선, 시드 1개)", seeds(R4, "jax", ["maspo"]), "#1f77b4", ""),
          ("v4 기준선 + 5M 추가 학습, 논문 규칙\n(혼합형 상대로 학습, 시드 3개 평균)",
           seeds(R4, "jax", ["x_v1_ftA30_mixed_35M", "x_v1_ftA30_mixed_s2_35M", "x_v1_ftA30_mixed_s3_35M"]),
           "#2ca02c", ""),
          ("v4 기준선 + 5M 추가 학습, 평가 상대로 학습\n(공정 비교 아님, 시드 3개 평균)",
           seeds(R4, "jax", ["x_x6_ftA30_35M", "x_x8_ftA30_s2_35M", "x_x10_ftA30_s3_35M"]), "#d62728", "//")]
fig, ax = plt.subplots(figsize=(8.8, 3.9))
w = 0.16
for i, (lab, vals, c, hatch) in enumerate(groups):
    xs = [j + (i - 2) * w for j in range(3)]
    ys = [sum(vals[n]) / len(vals[n]) if vals[n] else 0 for n in (3, 5, 10)]
    err = [[y - min(vals[n]) for y, n in zip(ys, (3, 5, 10))], [max(vals[n]) - y for y, n in zip(ys, (3, 5, 10))]]
    multi = all(len(vals[n]) > 1 for n in (3, 5, 10))
    ax.bar(xs, ys, width=w, color=c, label=lab, hatch=hatch, edgecolor="white" if hatch else None,
           yerr=err if multi else None, capsize=2.5, error_kw={"lw": 0.8})
    for x, y, n in zip(xs, ys, (3, 5, 10)):
        top = max(vals[n]) if multi else y
        ax.text(x, top + 1.2, f"{y:.0f}", ha="center", fontsize=6.8)
ax.set_xticks(range(3))
ax.set_xticklabels(["3대3", "5대5", "10대10"])
ax.set_ylabel("승률 (%)")
ax.set_ylim(0, 108)
ax.legend(fontsize=6.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "fig_table1")
numbers["table1_groups"] = {lab.replace("\n", " "): {str(n): v for n, v in vals.items()} for lab, vals, _, _ in groups}

# ---------------------------------------------------------------- Fig. 4: speed
fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.8))
lab = ["CPU (JSBSim)\n작업 6개가 32코어 공유", "GPU 1g 슬라이스\n(A100의 1/7)", "GPU 3g 슬라이스\n(A100의 3/7)"]
vals = [350, 2600, 3500]
axes[0].bar(lab, vals, color=["#7f7f7f", "#1f77b4", "#2ca02c"])
for i, v in enumerate(vals):
    axes[0].text(i, v + 60, f"{v:,}", ha="center", fontsize=8)
axes[0].set_title("스킬 학습 속도 (작업 1개당 스텝/초)")
axes[0].set_ylim(0, 4100)
axes[0].tick_params(axis="x", labelsize=7)
lab2 = ["스킬 24개 (L1–L4)", "지휘관 1개 (30M 스텝)"]
# 12-01: commander 30M = 143-151 h on CPU (public code, v4 setting, 2M-step runs extrapolated), 21.1 h on a 1g slice
cpu_h, gpu_h = [93.5, 147], [19.5, 21.1]
x = range(2)
b = axes[1].bar([i - 0.18 for i in x], cpu_h, width=0.36, color="#7f7f7f", label="CPU 32코어 (JSBSim)")
b[1].set_hatch("//")
b[1].set_facecolor("#c8c8c8")
axes[1].bar([i + 0.18 for i in x], gpu_h, width=0.36, color="#1f77b4", label="GPU MIG 슬라이스 (JAX)")
axes[1].text(-0.18, cpu_h[0] + 4, "94h", ha="center", fontsize=7.5)
axes[1].text(0.82, cpu_h[1] + 4, "약 147h\n(추정)", ha="center", fontsize=7.5)
axes[1].text(0.18, gpu_h[0] + 4, "20h", ha="center", fontsize=7.5)
axes[1].text(1.18, gpu_h[1] + 4, "21h", ha="center", fontsize=7.5)
axes[1].set_xticks(list(x))
axes[1].set_xticklabels(lab2)
axes[1].set_ylim(0, 185)
axes[1].set_title("걸린 시간 (시간)")
axes[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
save(fig, "fig_speed")

json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: numbers[k] for k in ("sim2sim_commander", "sim2sim_skill")}, indent=1, ensure_ascii=False))
