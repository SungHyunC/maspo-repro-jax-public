"""HHMARL-style vs RLlib-style commander update, 8 seeds each (paper protocol MA-SPO 30M): Table I in JAX (1000 ep) and
JSBSim (300/200/100 ep), plus held-out (mixed), fresh (4v4) and unlimited-ammo results per seed. Welch t and an exact
permutation test on the seed means (8 vs 8 -> 12,870 splits). usage: python3 report_v4/seed_compare.py"""
import itertools, json, math, os, statistics as st
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim2sim_jax', 'results_v4')
RUNS = {'HHMARL': ['maspo'] + [f'base_maspo_s{i}_30M' for i in range(2, 9)],
        'RLlib': [f'base_maspo_rllib_s{i}_30M' for i in range(1, 9)]}
PAPER = (90, 87, 83)


def f_jax(run, n):
    return f'{R}/table1_jax_{run}_{n}v{n}.json' if run == 'maspo' else f'{R}/table1_jax_x_{run}_{n}v{n}.json'


def f_jsb(run, n):
    return f'{R}/table1_jsbsim_{run}_{n}v{n}.json' if run == 'maspo' else f'{R}/table1_jsbsim_x_{run}_{n}v{n}.json'


def win(f):
    try:
        return 100 * json.load(open(f))['summary']['win']
    except (OSError, KeyError, ValueError):
        return None


def perm_p(a, b):
    """two-sided exact permutation p of the mean difference"""
    allv = a + b
    obs = abs(st.mean(a) - st.mean(b))
    cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), len(a)):
        x = [allv[i] for i in idx]
        y = [allv[i] for i in range(len(allv)) if i not in idx]
        tot += 1
        cnt += abs(st.mean(x) - st.mean(y)) >= obs - 1e-9
    return cnt / tot


for sim, ff in (('JAX', f_jax), ('JSBSim', f_jsb)):
    print(f'== {sim} Table I win % (3v3 / 5v5 / 10v10), paper {PAPER}')
    vals = {}
    for g, runs in RUNS.items():
        vals[g] = [[win(ff(r, n)) for r in runs] for n in (3, 5, 10)]
        for k, n in enumerate((3, 5, 10)):
            v = vals[g][k]
            ok = [x for x in v if x is not None]
            sd = st.stdev(ok) if len(ok) > 1 else 0
            print(f'  {g:7s} {n:2d}v{n:<2d} seeds {[None if x is None else round(x) for x in v]}  mean {st.mean(ok) if ok else float("nan"):5.1f}  sd {sd:4.1f}')
    for k, n in enumerate((3, 5, 10)):
        a = [x for x in vals['RLlib'][k] if x is not None]
        b = [x for x in vals['HHMARL'][k] if x is not None]
        if len(a) >= 2 and len(b) >= 2:
            se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
            t = (st.mean(a) - st.mean(b)) / se if se > 0 else float('inf')
            print(f'  RLlib - HHMARL {n:2d}v{n:<2d}: {st.mean(a) - st.mean(b):+5.1f} pp  Welch t {t:+.2f}  permutation p {perm_p(a, b):.3f}  (n {len(a)} vs {len(b)})')

print('== other conditions (JAX win %, per seed)')
for label, pat in (('held-out mixed 3v3', 'table1mixed_jax_{r}_3v3.json'),
                   ('fresh aggressive 4v4', 'fresh_jax_{r}_aggr_4v4.json'),
                   ('unlimited ammo 3v3', 'ammo1000_jax_{r}_3v3.json')):
    for g, runs in RUNS.items():
        v = [win(f'{R}/' + pat.format(r=r)) for r in runs]
        ok = [x for x in v if x is not None]
        print(f'  {label:22s} {g:7s} {[None if x is None else round(x) for x in v]}  mean {st.mean(ok) if ok else float("nan"):5.1f}')
