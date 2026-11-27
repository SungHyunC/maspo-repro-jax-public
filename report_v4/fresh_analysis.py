"""Overfitting check (10-22): commanders on evaluation conditions never looked at during development (JAX, 1000
episodes each, tests/job_fresh_eval.sh) next to their Table I numbers. Families: A = paper protocol 30M,
C0 = paper protocol +5M (budget control), X = +5M fine-tuned against the Table I opponent itself (aggressive 70/20/10,
h1000, win/draw reward), V1 = +5M against the paper's training mix (40/40/20, h1000, win/draw reward),
D1b-FT = +5M with diversified opponents (attack share <= 0.5), D1b = diversified opponents from scratch 30M.
usage: python3 report_v4/fresh_analysis.py [--json out.json]"""
import json, math, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim2sim_jax', 'results_v4')
FAM = {'A': ['maspo'],
       'C0': ['fair_c0_s1_35M', 'fair_c0_s2_35M', 'fair_c0_s3_35M'],
       'X': ['x6_ftA30_35M', 'x8_ftA30_s2_35M', 'x10_ftA30_s3_35M'],
       'V1': ['v1_ftA30_mixed_35M', 'v1_ftA30_mixed_s2_35M', 'v1_ftA30_mixed_s3_35M'],
       'D1b-FT': ['d1b_s1_35M', 'd1b_s2_35M', 'd1b_s3_35M'],
       'D1b': ['d1b_scratch_s1_30M', 'd1b_scratch_s2_30M', 'd1b_scratch_s3_30M']}
SEEN = ['T1_3v3', 'T1_5v5', 'T1_10v10']
FRESH = ['aggr_4v4', 'aggr_7v7', 'attack90_3v3', 'attack90_5v5', 'engage_3v3', 'engage_5v5', 'aggr_3v3_h2000']


def path(tag, cond):
    if cond.startswith('T1_'):
        n = cond[3:]
        return f'{R}/table1_jax_{tag}_{n}.json' if tag == 'maspo' else f'{R}/table1_jax_x_{tag}_{n}.json'
    return f'{R}/fresh_jax_{tag}_{cond}.json'


def load(tag, cond):
    try:
        s = json.load(open(path(tag, cond)))['summary']
    except (OSError, ValueError, KeyError):
        return None
    return {k: s[k] for k in ('win', 'draw', 'loss', 'episodes')}


def ac_diff(w1, n1, w2, n2):
    """Agresti-Caffo 95 % CI of p1 - p2 (pooled episodes, seeds treated as one sample)."""
    p1, p2 = (w1 + 1) / (n1 + 2), (w2 + 1) / (n2 + 2)
    se = math.sqrt(p1 * (1 - p1) / (n1 + 2) + p2 * (1 - p2) / (n2 + 2))
    d = w1 / n1 - w2 / n2
    return d, d - 1.96 * se, d + 1.96 * se


def main():
    conds = SEEN + FRESH
    tab = {f: {c: [load(t, c) for t in tags] for c in conds} for f, tags in FAM.items()}
    out = {'families': FAM, 'conditions': conds, 'cells': {}}
    print(f"{'family':8s}" + ''.join(f'{c:>16s}' for c in conds))
    for f in FAM:
        row = ''
        for c in conds:
            rs = [r for r in tab[f][c] if r]
            if not rs:
                row += f"{'-':>16s}"
                continue
            w = [100 * r['win'] for r in rs]
            m = sum(w) / len(w)
            sd = (sum((x - m) ** 2 for x in w) / (len(w) - 1)) ** 0.5 if len(w) > 1 else 0
            lo = sum(100 * r['loss'] for r in rs) / len(rs)
            out['cells'][f'{f}|{c}'] = {'win_seeds': w, 'win_mean': m, 'win_sd': sd, 'loss_mean': lo, 'n_seeds': len(rs)}
            row += f"{m:7.1f}±{sd:4.1f}{'' if len(rs) == len(FAM[f]) else '*':1s}/{lo:3.0f}".rjust(16)
        print(f'{f:8s}' + row)
    print('cell = win mean ± sd over seeds / loss mean (%), * = not all seeds finished')
    # D1b vs the paper-protocol controls and vs X on every condition (pooled episodes)
    print('\nwin difference, pooled episodes, 95 % CI (Agresti-Caffo):')
    for a, b in (('D1b', 'C0'), ('D1b', 'A'), ('D1b', 'X'), ('X', 'C0'), ('D1b-FT', 'C0')):
        line = f'{a:>6s} - {b:<3s}'
        for c in conds:
            ra = [r for r in tab[a][c] if r]
            rb = [r for r in tab[b][c] if r]
            if len(ra) < len(FAM[a]) or len(rb) < len(FAM[b]):
                line += f"{'-':>16s}"
                continue
            wa, na = sum(r['win'] * r['episodes'] for r in ra), sum(r['episodes'] for r in ra)
            wb, nb = sum(r['win'] * r['episodes'] for r in rb), sum(r['episodes'] for r in rb)
            d, l, h = ac_diff(wa, na, wb, nb)
            out['cells'][f'{a}-{b}|{c}'] = {'diff': 100 * d, 'lo': 100 * l, 'hi': 100 * h}
            line += f'{100 * d:+6.1f}[{100 * l:+.0f},{100 * h:+.0f}]'.rjust(16)
        print(line)
    # generalisation gap: mean over fresh conditions minus mean over Table I, per family
    print('\nmean win: Table I (3 sizes) vs fresh conditions (7), per family')
    for f in FAM:
        s = [out['cells'].get(f'{f}|{c}', {}).get('win_mean') for c in SEEN]
        r = [out['cells'].get(f'{f}|{c}', {}).get('win_mean') for c in FRESH]
        if None in s or None in r:
            print(f'{f:8s} incomplete')
            continue
        print(f'{f:8s} Table I {sum(s) / 3:5.1f}   fresh {sum(r) / 7:5.1f}   gap {sum(r) / 7 - sum(s) / 3:+5.1f}')
        out['cells'][f'{f}|gap'] = {'table1': sum(s) / 3, 'fresh': sum(r) / 7}
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
