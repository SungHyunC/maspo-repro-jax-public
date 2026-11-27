"""Korean long-form explainer of the whole MA-SPO reproduction (user 11-17: "지금 하는것들 싹 정리해서 ... 처음보는 사람도
이해할 수 있게"; then "흰색배경으로도 하나 만들어주고 수식들은 실제 논문에서 쓰는 글꼴로 ... 추가설명도 넣어줘").
Assembles parts/*.html into out/index.html (follows the viewer's light / dark theme) and out_white/index.html (always white),
renders the equations with real LaTeX (latex + dvisvgm, Computer Modern as in the papers; glyph ids prefixed per equation,
fill -> currentColor), numbers them and puts a plain-Korean reading note under each, draws the PPO/SPO objective plot, and
copies the reused Korean figures to <out>/figs/. Placeholders in the parts: {{EQ:name}}, {{FIG:file|caption}}, {{SPOPLOT}}.
usage: python3 report_v4/explainer/build_explainer.py   (needs latex and dvisvgm on PATH)"""
import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUTS = {"auto": os.path.join(HERE, "out"), "white": os.path.join(HERE, "out_white")}
CACHE = os.path.join(HERE, "eqcache")
FIGSRC = [os.path.join(HERE, "figs_extra"), os.path.join(ROOT, "thesis", "png_cache"), os.path.join(ROOT, "thesis", "fig"),
          os.path.join(ROOT, "report_v4", "friend")]
SCALE = 1.45          # LaTeX 10 pt glyphs -> about 19 px on the page

# name: (LaTeX body in display style, plain-Korean reading note)
EQS = {
    "obj": (r"J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_{t=0}^{T}\gamma^{t}\,r_t\right]",
            "정책 π<sub>θ</sub>로 전투를 한 판 치르며 받은 보상 r을 시간 순서대로 더하되, 먼 미래의 보상일수록 γ(0.995)를 여러 번 "
            "곱해 조금씩 깎아서 더한다. 이 합의 평균 J를 가장 크게 만드는 신경망 가중치 θ를 찾는 것이 학습이다."),
    "gae": (r"\hat{A}_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^{l}\,\delta_{t+l},\qquad \delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)",
            "δ<sub>t</sub>는 '실제로 받은 보상 + 다음 상태의 예상 가치'가 '지금 상태의 예상 가치'보다 얼마나 큰지, 즉 예상보다 "
            "얼마나 좋았는지다. 이점 Â<sub>t</sub>는 이 δ를 앞으로의 시점까지 (γλ)를 곱해 가며 더한 값이다. 양수면 그 행동이 "
            "평소보다 좋았다는 뜻이고, 학습은 그런 행동을 더 자주 하게 만든다."),
    "ratio": (r"\rho_t(\theta)=\frac{\pi_\theta(a_t\,|\,o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\,|\,o_t)}",
              "같은 관측 o<sub>t</sub>에서 같은 행동 a<sub>t</sub>를 고를 확률이, 표본을 모을 때의 정책(θ<sub>old</sub>)에 "
              "비해 지금 고치고 있는 정책(θ)에서 몇 배가 되었는지다. 1이면 그대로, 1.25면 25% 더 자주 고르게 바뀐 것이다."),
    "ppo": (r"L^{\mathrm{PPO}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\ \mathrm{clip}(\rho_t,\,1-\epsilon,\,1+\epsilon)\,\hat{A}_t\right)\right]",
            "보통은 ρ·Â를 키운다. 좋은 행동(Â &gt; 0)은 더 자주, 나쁜 행동은 덜 고르게 하는 것이다. 그런데 ρ가 [1−ε, 1+ε] "
            "밖으로 나가면 잘린(clip) 값을 쓰게 해서, 더 바꿔도 이득이 없게 만든다. min은 이득을 낙관적으로 부풀리지 않기 위한 장치다."),
    "spo": (r"L^{\mathrm{SPO}}(\theta)=\mathbb{E}_t\left[\rho_t\hat{A}_t-\frac{|\hat{A}_t|}{2\epsilon}\left(\rho_t-1\right)^{2}\right]",
            "첫 항 ρ·Â는 PPO와 같다. 둘째 항은 ρ가 1에서 멀어질수록 제곱으로 커지는 벌점이고, 이점의 크기 |Â|에 비례한다. "
            "잘라내는 대신 '멀리 갈수록 당겨 오는 고무줄'을 단 셈이다."),
    "spo_opt": (r"\frac{\partial}{\partial\rho_t}\left[\rho_t\hat{A}_t-\frac{|\hat{A}_t|}{2\epsilon}(\rho_t-1)^2\right]=0\ \Rightarrow\ \rho_t^{*}=1+\epsilon\,\mathrm{sign}(\hat{A}_t)",
                "표본 하나만 보면 이 목적함수는 ρ = 1 + ε(좋은 행동) 또는 1 − ε(나쁜 행동)에서 가장 크다. 그래서 정책은 신뢰 영역의 "
                "경계까지는 움직이지만 그 너머로 끌려 나가지 않는다."),
    "mars": (r"L^{\mathrm{MARS}}(\theta)=\mathbb{E}_t\left[\rho_t\hat{A}_t-\alpha_t\left(\rho_t+\frac{1}{\rho_t}-2\right)\right],\qquad \alpha_t=\frac{\hat{A}_t}{1-r_{\mathrm{target}}^{-2}}",
             "벌점 ρ + 1/ρ − 2는 ρ = 2일 때와 ρ = 1/2일 때 크기가 같다. '확률을 2배로 늘리기'와 '절반으로 줄이기'를 똑같이 "
             "다룬다는 뜻이다. α<sub>t</sub>는 목표 비율 r<sub>target</sub>에서 최적이 되도록 정한 계수다."),
    "loss": (r"\mathcal{L}(\theta,\phi)=-L^{\pi}(\theta)-\kappa_e\,\mathcal{H}\left[\pi_\theta\right]+\beta\,D_{\mathrm{KL}}\left(\pi_{\theta_{\mathrm{old}}}\,\|\,\pi_\theta\right)+\kappa_v\min\left(\left(V_\phi(s_t)-\hat{R}_t\right)^{2},\,c_v\right)",
             "실제로 줄이는 값이다. 정책 목적 L<sup>π</sup>는 크게(그래서 앞에 −), 엔트로피 𝓗도 크게(탐색 유지), 정책 변화 "
             "D<sub>KL</sub>은 작게, critic의 예측 오차는 작게(단 c<sub>v</sub>에서 자름). κ<sub>e</sub>, β, κ<sub>v</sub>는 "
             "각 항의 무게다."),
    "skill_pol": (r"a_t\sim\mathcal{N}\!\left(\tanh\mu_\theta(o_t),\ \mathrm{diag}\,\sigma_\theta^{2}\right),\qquad \log\sigma_\theta\leq 0,\qquad u_t=\mathrm{clip}(a_t,-1,1)",
                  "스킬은 다섯 개 조종값마다 '평균'과 '퍼짐'을 정한 정규분포 𝒩에서 값을 뽑는다. 평균은 tanh로 −1~1 안에 두고, "
                  "퍼짐 σ는 1 이하(log σ ≤ 0)로 제한한다. 환경은 뽑힌 값 a를 −1~1로 잘라(u) 조종면 명령으로 쓴다. 평가 때는 "
                  "뽑지 않고 평균을 그대로 쓴다."),
    "cmd_pol": (r"\pi_h(k\,|\,o)=\frac{\exp z_k(o)}{\sum_{j=1}^{3}\exp z_j(o)},\qquad k\in\{\text{attack},\ \text{engage},\ \text{defend}\}",
                "지휘관 신경망은 세 스킬(공격 attack, 추적 engage, 회피 defend)마다 점수 z를 내고, 이를 합이 1인 확률로 바꾼다"
                "(softmax). 학습 때는 이 확률대로 뽑고, 평가 때는 확률이 가장 큰 스킬을 고른다."),
    "r_att": (r"r^{\mathrm{att}}_t=\mathbf{1}[\text{kill}]\,(4.5\cos\omega_t+5.5)+0.05\sqrt{b_a\,b_r\,b_d}",
              "𝟏[kill]은 격추하면 1, 아니면 0이다. 격추하면 4.5 cos ω<sub>t</sub> + 5.5점을 받는다: 적 정후방(ω<sub>t</sub> = 0)에서 "
              "쏘면 10점, 정면(180°)에서 쏘면 1점. 매 순간에는 세 자세 점수의 기하평균에 0.05를 곱한 작은 점수를 받는다."),
    "b_terms": (r"b_a=\exp\!\left(-\left(\frac{\omega_a}{10^\circ}\right)^{2}\right),\quad b_r=\exp\!\left(-\left(\frac{\varphi}{25^\circ}\right)^{2}\right),\quad b_d=\exp\!\left(-\left(\frac{\max(0,\,d-3.5)}{10}\right)^{2}\right)",
                "세 점수는 모두 0~1이다. 기수가 적에게서 10° 벗어나면 b<sub>a</sub> ≈ 0.37, 롤각이 25°면 b<sub>r</sub> ≈ 0.37, "
                "사거리 3.5 km보다 10 km 멀면 b<sub>d</sub> ≈ 0.37이다. 사거리 안이면 b<sub>d</sub> = 1이다."),
    "r_eng": (r"r^{\mathrm{eng}}_t=0.05\sqrt{b_a\,b_t\,b_r\,b_d},\qquad b_t=\exp\!\left(-\left(\frac{\omega_t}{10^\circ}\right)^{4}\right)",
              "추적 스킬은 격추 보상 없이 자세 점수만 받는다. b<sub>t</sub>는 내가 적의 정후방(ω<sub>t</sub> ≈ 0)에 있을 때만 "
              "1에 가깝고, 10°를 넘으면 4제곱 때문에 급히 0으로 떨어진다."),
    "r_def": (r"r^{\mathrm{def}}_t=\Phi_d(s_{t+1})-\Phi_d(s_t),\qquad \Phi_d(s)=d/D_{\mathrm{map}}",
              "회피 스킬은 적과의 거리 d(맵 크기 D<sub>map</sub>으로 나눔)가 늘어난 만큼 점수를 받는다. 거리를 벌리면 +, "
              "좁혀지면 −다."),
    "r_cmd": (r"r^{h}_t=\mathbf{1}[\text{kill}]\,(2\cos\omega_t+3)-5\cdot\mathbf{1}[\text{lost}]",
              "지휘관은 자기 기체가 적을 격추하면 2 cos ω<sub>t</sub> + 3점(정후방 5점, 정면 1점), 자기 기체를 잃으면(격추당하든 "
              "추락하든, 𝟏[lost] = 1) −5점을 받는다. 승리 자체나 상대의 자멸에는 점수가 없다."),
    "r_team": (r"r^{h}_t\ \leftarrow\ r^{h}_t+10\cdot\mathbf{1}[\text{win}]-10\cdot\mathbf{1}[\text{loss}]-5\cdot\mathbf{1}[\text{draw}]",
               "우리가 시험한 추가 보상이다. 상대 전원을 없애면 +10, 우리가 전멸하면 −10, 시간이 다 되도록 끝나지 않으면 −5를 "
               "지휘관 보상에 더한다."),
    "pbrs": (r"F(s,s')=\gamma\,\Phi(s')-\Phi(s)",
             "상태마다 점수(퍼텐셜) Φ를 정해 두고, 상태 s에서 s′로 옮겨 갈 때 그 차이만큼 보상 F를 더 준다. 이렇게 '차이'로 "
             "주면 장기적으로 어떤 정책이 최선인지는 바뀌지 않는다는 것이 증명되어 있다(Ng 등, 1999)."),
    "phi_alt": (r"\Phi(h)=-w\left[\frac{\max(0,\,h_{\mathrm{lo}}-h)}{h_{\mathrm{lo}}-h_{\min}}+\frac{\max(0,\,h-h_{\mathrm{hi}})}{h_{\max}-h_{\mathrm{hi}}}\right]",
                "고도 h가 안전 구간(h<sub>lo</sub> = 4 km ~ h<sub>hi</sub> = 8.5 km) 안이면 0이다. 바닥(h<sub>min</sub> = 2.5 km)이나 "
                "천장(h<sub>max</sub> = 10 km)에 가까워질수록 −w(= −5)까지 내려간다. 그래서 한계로 다가가는 만큼 보상이 깎인다."),
    "bt": (r"P(i\succ j)=\frac{p_i}{p_i+p_j},\qquad \mathrm{Elo}_i=400\,\log_{10}p_i",
           "지휘관마다 강함 p를 하나씩 두고, i가 j를 이길 확률을 p<sub>i</sub>/(p<sub>i</sub>+p<sub>j</sub>)로 본다. 모든 맞대결 "
           "결과에 가장 잘 맞는 p를 찾고 체스 점수처럼 Elo로 바꾼다. Elo가 100 높으면 이길 확률이 약 64%다."),
    "tost": (r"H_0:\ |\mu_{\mathrm{JAX}}-\mu_{\mathrm{JSBSim}}|\geq\Delta\qquad\text{vs.}\qquad H_1:\ |\mu_{\mathrm{JAX}}-\mu_{\mathrm{JSBSim}}|<\Delta",
             "'두 시뮬레이터가 같다'를 보이려면 '차이가 Δ 이상이다'(H<sub>0</sub>)를 기각해야 한다. 승률 차이의 신뢰구간이 "
             "−Δ ~ +Δ 안에 완전히 들어오면 동등하다(H<sub>1</sub>)고 판단한다."),
    "shield": (r"\hat{h}_{t+6}=h_t+6\,\dot{h}_t,\qquad \hat{h}_{t+6}\notin[\,2.8,\ 9.7\,]\ \text{km}\ \Rightarrow\ \text{recovery}",
               "지금 고도 h와 상승 속도 ḣ로 6초 뒤 고도를 예측한다. 그 값이 2.8~9.7 km(추락 한계 2.5·10 km에서 0.3 km 여유) "
               "밖이면 그 기체의 조종을 빼앗아 회복 기동(recovery)을 한다."),
    "fence": (r"\hat{\mathbf{p}}_{t+20}=\mathbf{p}_t+20\,\mathbf{v}^{\mathrm{hor}}_t,\qquad \|\hat{\mathbf{p}}_{t+20}\|>37\ \text{km}\ \Rightarrow\ \text{turn in};\quad <33\ \text{km}\ \Rightarrow\ \text{release}",
              "지금 수평 위치 p와 수평 속도 v로 20초 뒤 위치를 예측한다. 중심에서 37 km를 넘으면 중심 쪽으로 선회시키고(turn in), "
              "33 km 안으로 들어오면 놓아준다(release). 지도 경계는 40 km다."),
    "plan": (r"G_k(a)=\sum_{t=0}^{H-1}\gamma^{t}\,r_t^{(k)}(a),\qquad \Delta(a)=\frac{1}{K}\sum_{k=1}^{K}\left[G_k(a)-G_k(a_0)\right]",
             "행동 a를 하고 H 결정(15초) 동안 시뮬레이션해 얻은 할인 보상 합이 G<sub>k</sub>(a)다(k번째 반복). 같은 난수로 "
             "'지휘관의 원래 선택 a<sub>0</sub>'을 시뮬레이션한 결과와 빼고, K번(8번) 평균한 것이 개선 Δ(a)다."),
    "plan_rule": (r"a^{*}=\arg\max_a\Delta(a),\qquad a^{*}\ \text{replaces}\ a_0\ \text{only if}\ \Delta(a^{*})>z\cdot\mathrm{SE}\left[G(a^{*})-G(a_0)\right]",
                  "가장 개선이 큰 행동 a*를 찾되, 그 개선이 우연히 생길 수 있는 크기(표준오차 SE의 z배, z = 1)보다 클 때만 "
                  "지휘관의 선택 a<sub>0</sub>을 바꾼다. 확실하지 않으면 지휘관을 믿는다."),
    "ens": (r"\bar{\pi}(k\,|\,o)=\frac{1}{M}\sum_{m=1}^{M}\pi_m(k\,|\,o),\qquad k^{*}=\arg\max_k\bar{\pi}(k\,|\,o)",
            "지휘관 M개(16개)가 각 스킬 k에 준 확률을 평균하고, 평균 확률이 가장 큰 스킬 k*를 고른다. 여러 전문가 의견의 "
            "평균을 따르는 것과 같다."),
    "sign": (r"p=\min\left(1,\ 2\sum_{i=0}^{\min(u,\,n-u)}\binom{n}{i}2^{-n}\right)",
             "짝 n개 가운데 u개가 올랐을 때, '오르나 내리나 반반'이라면 이만큼 한쪽으로 치우칠 확률이다. 16개가 모두 오르면 "
             "p = 2 × (1/2)<sup>16</sup> ≈ 3×10<sup>−5</sup>이다."),
}

TEX = r"""\documentclass[preview,border=1.5pt]{standalone}
\usepackage{amsmath,amssymb}
\begin{document}
\mbox{$\displaystyle %s$}
\end{document}
"""


def eq_svg(name, body):
    """Real LaTeX -> SVG (glyphs as paths), cached by content; ids prefixed with the equation name."""
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1((TEX + body).encode()).hexdigest()[:12]
    cpath = os.path.join(CACHE, f"{name}_{key}.svg")
    if not os.path.exists(cpath):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "e.tex"), "w").write(TEX % body)
            r = subprocess.run(["latex", "-interaction=nonstopmode", "e.tex"], cwd=d, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(os.path.join(d, "e.dvi")):
                raise SystemExit(f"latex failed for {name}:\n" + r.stdout[-1500:])
            subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "-o", "e.svg", "e.dvi"], cwd=d,
                           capture_output=True, check=True)
            shutil.copy(os.path.join(d, "e.svg"), cpath)
    s = open(cpath).read()
    s = s[s.index("<svg"):]
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"id='([^']+)'", lambda m: f"id='{name}-{m.group(1)}'", s)
    s = re.sub(r"href='#([^']+)'", lambda m: f"href='#{name}-{m.group(1)}'", s)
    m = re.search(r"width='([\d.]+)pt' height='([\d.]+)pt'", s)
    w = float(m.group(1)) * 1.333 * SCALE
    s = re.sub(r"width='[\d.]+pt' height='[\d.]+pt'", f"aria-hidden='true' style='width:{w:.0f}px;fill:currentColor'", s, count=1)
    return s


def spo_plot():
    """Objective per sample as a function of rho for A = +1 and A = -1 (eps 0.25): PPO clipped vs SPO penalty."""
    eps = 0.25
    W, H, L, R, T, B = 640, 300, 52, 16, 18, 40
    xs = [0.5 + i * 0.005 for i in range(201)]                    # rho 0.5 .. 1.5
    ymin, ymax = -1.6, 1.6
    X = lambda r: L + (r - 0.5) / 1.0 * (W - L - R)
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * (H - T - B)

    def line(f, cls):
        pts = " ".join(f"{X(r):.1f},{Y(max(ymin, min(ymax, f(r)))):.1f}" for r in xs)
        return f'<polyline class="{cls}" points="{pts}"/>'
    ppo = lambda A: (lambda r: min(r * A, max(1 - eps, min(1 + eps, r)) * A))
    spo = lambda A: (lambda r: r * A - abs(A) / (2 * eps) * (r - 1) ** 2)
    g = []
    for v in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5):
        g.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for r in (0.5, 0.75, 1.0, 1.25, 1.5):
        g.append(f'<line class="grid" y1="{T}" y2="{H - B}" x1="{X(r):.1f}" x2="{X(r):.1f}"/>'
                 f'<text class="tick" x="{X(r):.1f}" y="{H - B + 18}" text-anchor="middle">{r:g}</text>')
    marks = (f'<line class="trust" x1="{X(1 - eps):.1f}" x2="{X(1 - eps):.1f}" y1="{T}" y2="{H - B}"/>'
             f'<line class="trust" x1="{X(1 + eps):.1f}" x2="{X(1 + eps):.1f}" y1="{T}" y2="{H - B}"/>')
    lab = (f'<text class="lab ppo-t" x="{X(1.47):.1f}" y="{Y(1.25) - 8:.1f}" text-anchor="end">PPO, Â=+1</text>'
           f'<text class="lab spo-t" x="{X(1.47):.1f}" y="{Y(0.79) + 18:.1f}" text-anchor="end">SPO, Â=+1</text>'
           f'<text class="lab ppo-t" x="{X(0.53):.1f}" y="{Y(-0.75) - 8:.1f}">PPO, Â=−1</text>'
           f'<text class="lab spo-t" x="{X(0.53):.1f}" y="{Y(-1.25) + 18:.1f}">SPO, Â=−1</text>'
           f'<text class="tick" x="{(L + W - R) / 2:.0f}" y="{H - 6}" text-anchor="middle">확률 비 ρ (새 정책 / 수집 당시 정책)</text>')
    return (f'<svg class="plot" viewBox="0 0 {W} {H}" role="img" aria-label="PPO는 신뢰 영역 밖에서 기울기가 0이 되고 SPO는 1±ε에서 '
            f'최대가 되는 2차 벌점을 준다">{"".join(g)}{marks}'
            f'{line(ppo(1), "ppo")}{line(ppo(-1), "ppo")}{line(spo(1), "spo")}{line(spo(-1), "spo")}{lab}</svg>')


def fig_plate(spec, outs):
    name, cap = (spec.split("|", 1) + [""])[:2]
    src = next((os.path.join(d, name) for d in FIGSRC if os.path.exists(os.path.join(d, name))), None)
    if src is None:
        raise SystemExit(f"missing figure {name}")
    for o in outs:
        os.makedirs(os.path.join(o, "figs"), exist_ok=True)
        shutil.copy(src, os.path.join(o, "figs", name))
    return (f'<figure class="plate"><div class="scroll"><img src="figs/{name}" alt="{cap}" loading="lazy"></div>'
            f'<figcaption>{cap}</figcaption></figure>')


def white(page):
    """The same page, always white: light colour scheme for every viewer theme, light values of every light-dark()."""
    page = re.sub(r"light-dark\(([^,()]+),([^,()]+)\)", r"\1", page)
    page = page.replace("color-scheme:light dark", "color-scheme:light").replace(
        ":root[data-theme=dark]{color-scheme:dark}", ":root[data-theme=dark]{color-scheme:light}")
    return page.replace("<title>MA-SPO 재현 연구 해설</title>", "<title>MA-SPO 해설 흰 배경</title>", 1)


def main():
    outs = list(OUTS.values())
    head = open(os.path.join(HERE, "head.html"), encoding="utf-8").read()
    body = "\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(HERE, "parts", "p*.html"))))
    count = [0]

    def eq(m):
        k = m.group(1)
        tex, note = EQS[k]
        count[0] += 1
        return (f'<div class="eqb"><div class="eqrow"><div class="eq scroll">{eq_svg(k, tex)}</div>'
                f'<span class="eqn">({count[0]})</span></div><p class="eqnote"><b>식 읽는 법.</b> {note}</p></div>')
    body = re.sub(r"\{\{EQ:(\w+)\}\}", eq, body)
    body = re.sub(r"\{\{FIG:([^}]+)\}\}", lambda m: fig_plate(m.group(1), outs), body)
    body = body.replace("{{SPOPLOT}}", spo_plot())
    page = head.replace("<!--BODY-->", body)
    left = re.findall(r"\{\{[^}]*\}\}", page)
    for kind, o in OUTS.items():
        os.makedirs(o, exist_ok=True)
        open(os.path.join(o, "index.html"), "w", encoding="utf-8").write(page if kind == "auto" else white(page))
    nfig = len(os.listdir(os.path.join(OUTS["auto"], "figs")))
    print(f"index.html {len(page) // 1024} KB (+ white), {count[0]} equations, {nfig} figures, unresolved {left}")


if __name__ == "__main__":
    main()
