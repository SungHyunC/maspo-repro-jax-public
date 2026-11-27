import sys, json
for l in sys.stdin:
    try:
        r = json.loads(l)
    except Exception:
        print(l.rstrip()); continue
    print(f"{r['sim']:6s} {'stoch' if r['stochastic'] else 'greedy':6s} n={r['episodes']:5d} kill {r['opp_killed']:.3f}±{r['opp_killed_95ci']:.3f} "
          f"killed {r['agent_killed']:.3f} crash {r['agent_crashed']:.3f} timeout {r['timeout']:.3f} len {r['mean_length']:.0f} "
          f"ret {r['mean_return']:.2f} ({r['wall_s']:.0f}s)")
