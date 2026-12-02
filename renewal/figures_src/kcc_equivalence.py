"""Build the KCC figure, print derived statistics, and optionally export review aggregates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from style import C, DATA, grid, plt, save, setup


MARGIN = 1.0  # percentage points
SIZES = ("3v3", "5v5", "10v10")
N_RESAMPLES = 20000


def paired_estimates(pairs):
    difference = pairs.jsbsim_win_pct - pairs.jax_win_pct
    mean = difference.mean()
    cluster_residuals = (difference - mean).groupby(pairs.commander).sum()
    clusters = len(cluster_residuals)
    se = np.linalg.norm(cluster_residuals) / len(pairs) * np.sqrt(clusters / (clusters - 1))
    half_width = stats.norm.ppf(0.95) * se
    tost = stats.norm.sf((MARGIN - abs(mean)) / se)
    return mean, half_width, tost


def summarize(pairs, cohort):
    summaries = []
    for size in ("pooled", *SIZES):
        group = pairs if size == "pooled" else pairs[pairs["size"] == size]
        difference = group.jsbsim_win_pct - group.jax_win_pct
        by_commander = difference.groupby(group.commander)
        if by_commander.size().nunique() != 1:
            raise ValueError("Aggregate export requires equal size coverage for each commander")
        commander_means = by_commander.mean()
        mean, half_width, tost = paired_estimates(group)
        summaries.append({
            "cohort": cohort,
            "size": size,
            "n_commanders": len(commander_means),
            "n_pairs": len(group),
            "sum_commander_mean_pp": commander_means.sum(),
            "sum_squared_commander_mean_pp2": (commander_means ** 2).sum(),
            "mean_pp": mean,
            "ci90_lower_pp": mean - half_width,
            "ci90_upper_pp": mean + half_width,
            "tost_p_margin_1pp": tost,
        })
    return summaries


def dispersion_diagnostic(pairs):
    """Conditional binomial null given each policy's total wins across simulators."""
    rng = np.random.default_rng(20261202)
    jax_n = pairs.jax_battles.to_numpy()
    jsb_n = pairs.jsbsim_battles.to_numpy()
    jax_wins = np.rint(jax_n * pairs.jax_win_pct / 100).to_numpy(dtype=int)
    jsb_wins = np.rint(jsb_n * pairs.jsbsim_win_pct / 100).to_numpy(dtype=int)
    total_wins = jsb_wins + jax_wins
    total_n = jsb_n + jax_n

    def statistic(wins_jax, wins_jsb):
        p_jax = (wins_jax + 1) / (jax_n + 2)
        p_jsb = (wins_jsb + 1) / (jsb_n + 2)
        var = p_jax * (1 - p_jax) / (jax_n + 2) + p_jsb * (1 - p_jsb) / (jsb_n + 2)
        return ((p_jsb - p_jax) ** 2 / var).sum(axis=-1)

    observed = statistic(jax_wins, jsb_wins)
    shape = (N_RESAMPLES, len(pairs))
    null_jsb = rng.hypergeometric(total_wins, total_n - total_wins, jsb_n, size=shape)
    null = statistic(total_wins - null_jsb, null_jsb)
    lower_tail = (1 + np.count_nonzero(null <= observed)) / (N_RESAMPLES + 1)
    upper_critical = np.quantile(null, 0.95)
    print(f"10v10 dispersion: observed {observed:.2f}; conditional lower-tail p={lower_tail:.4f}")

    pooled = total_wins / total_n
    for sd_pp in (0.5, 1.0):
        shift = rng.normal(0, sd_pp / 100, size=shape)
        p_jax = np.clip(pooled - shift * jsb_n / total_n, 0, 1)
        p_jsb = np.clip(pooled + shift * jax_n / total_n, 0, 1)
        simulated = statistic(rng.binomial(jax_n, p_jax), rng.binomial(jsb_n, p_jsb))
        print(f"  Upper-tail design sensitivity at SD {sd_pp:.1f} pp: {np.mean(simulated > upper_critical):.3f}")


def training_intervals():
    runs = pd.read_csv(Path(DATA) / "s2s_training_equivalence.csv")
    for name, group in runs.groupby("experiment", sort=False):
        jax = group.loc[group.trained_in == "jax", "value"]
        jsb = group.loc[group.trained_in == "jsbsim", "value"]
        test = stats.ttest_ind(jax, jsb, equal_var=False)
        lower, upper = test.confidence_interval(confidence_level=0.90)
        print(f"{name}: JAX - JSBSim {jax.mean() - jsb.mean():+.3f}; 90% CI [{lower:+.3f}, {upper:+.3f}]")


def make_figure(summaries):
    setup("ko")
    plt.rcParams.update({
        "font.size": 9.25, "axes.labelsize": 9.25, "axes.titlesize": 9.5,
        "xtick.labelsize": 9.25, "ytick.labelsize": 9.25, "legend.fontsize": 9.25,
        "legend.handlelength": 2.1,
    })
    figure, (flight, interval) = plt.subplots(2, 1, figsize=(3.56, 3.42))
    divergence = pd.read_csv(Path(DATA) / "s2s_divergence.csv")
    comparison_series = (
        ("JSBSim vs JSBSim (+1e-9 ft/s)", "jsbsim", (0, (4, 2)), "JSBSim 미소 교란 기준선"),
        ("JAX vs JSBSim", "jax", "-", "JAX와 JSBSim"),
    )
    for name, color, linestyle, label in comparison_series:
        series = divergence[divergence.series == name]
        trajectories = series.pivot(index="t_s", columns=["airframe", "run"], values="sep_running_max_ft")
        flight.plot(trajectories.index, trajectories, color=C[color], ls=linestyle, lw=0.65, alpha=0.58)
        median = 10 ** np.log10(trajectories).median(axis=1)
        flight.plot(median.index, median, color=C[color], ls=linestyle, lw=1.8, label=label)
    flight.set_title("(a) 궤적 발산")
    flight.set(xlim=(0, 60), ylim=(1e-12, 1e5), yscale="log", xlabel="시간 (초)", ylabel="누적 최대 위치 차 (ft)")
    flight.set_yticks([1e-12, 1e-8, 1e-4, 1, 1e4], ["1e−12", "1e−8", "1e−4", "1", "1e4"])
    flight.legend(loc="upper left")
    grid(flight, "y")

    interval.set_title("(b) 평균 차이와 90% 신뢰구간")
    interval.axvspan(-MARGIN, MARGIN, color=C["grid"], alpha=0.65)
    for limit in (-MARGIN, MARGIN):
        interval.axvline(limit, color=C["muted"], ls="--", lw=0.7)
    for limit in (-0.5, 0.5):
        interval.axvline(limit, color=C["muted"], ls=":", lw=0.8)
    interval.axvline(0, color=C["muted"], lw=0.6)
    for row, summary in enumerate(summaries):
        mean = summary["mean_pp"]
        half_width = summary["ci90_upper_pp"] - mean
        interval.errorbar(mean, row, xerr=half_width, fmt="o", color=C["ink"], capsize=2, lw=1.1)
    interval.set_yticks(range(4), ["전체", "3대3", "5대5", "10대10"])
    interval.set(xlim=(-1.23, 1.23), ylim=(3.55, -0.55), xlabel="JSBSim − JAX 승률 차이 (%p)")
    interval.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "+0.5", "+1"])
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, help="Write anonymous Step 4 aggregates to this CSV")
    args = parser.parse_args()

    pairs = pd.read_csv(Path(DATA) / "s2s_pairs.csv")
    all_policies = summarize(pairs, "all_policies")
    baseline = summarize(pairs[pairs.baseline == 1], "baseline_only")
    raw = np.array([row["tost_p_margin_1pp"] for row in all_policies[1:]])
    order = raw.argsort()
    holm = np.empty_like(raw)
    holm[order] = np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1))
    for row in (*all_policies, *baseline):
        print("{cohort}/{size}: {mean_pp:+.4f}; 90% CI [{ci90_lower_pp:+.4f}, {ci90_upper_pp:+.4f}]; "
              "TOST p={tost_p_margin_1pp:.5g}".format(**row))
    print(f"TOST p (Holm, 3v3/5v5/10v10): {holm}")
    if args.evidence:
        pd.DataFrame(all_policies + baseline).to_csv(args.evidence, index=False, float_format="%.12g")
    dispersion_diagnostic(pairs[pairs["size"] == SIZES[-1]])
    training_intervals()
    print(save(make_figure(all_policies), "kcc_equivalence", "ko", "single"))
