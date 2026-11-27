"""C3 cross-play analysis (10-27): merges the shards of tests/crossplay_jax.py and summarizes the round robin.

Per unordered pair {A, B} the score of A is the mean of its points over both side assignments (win 1, draw 1/2,
loss 0): A as blue against B and A as red against B (blue = B). The self-play diagonal measures the side bias
(blue points - 1/2). Strengths: Bradley-Terry with draws as half wins (MM iterations over all ordered battles),
reported as Elo-like ratings (400 log10 scale, mean 0). Family scores: the mean score of one family's members
against another family's (e.g. HHMARL-style vs RLlib-style MA-SPO), with a permutation test over the members.
usage: python report_v4/crossplay_analysis.py [results glob] [out json]
"""
import glob
import itertools
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pat = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/sim2sim_jax/results_v4/crossplay/xp_3v3_*of*.json"
out_path = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/report_v4/crossplay.json"
FAMILY = lambda nm: nm.rstrip("0123456789")                    # HH3 -> HH, D1b2 -> D1b

pairs, cfg = {}, None
for f in sorted(glob.glob(pat)):
    d = json.load(open(f))
    cfg = cfg or d["config"]
    pairs.update(d["pairs"])
names = list(cfg["participants"]) if cfg else []
ep = cfg["episodes"] if cfg else 0
n_expected = len(names) ** 2
pts = lambda r: r["win"] + 0.5 * r["draw"]                        # blue's points per battle


def score(a, b):
    """A's mean points against B over both side assignments (None if a side is missing)."""
    ab, ba = pairs.get(f"{a}|{b}"), pairs.get(f"{b}|{a}")
    if ab is None or ba is None:
        return None
    return 0.5 * (pts(ab) + (1.0 - pts(ba)))


S = {a: {b: score(a, b) for b in names if b != a} for a in names}
side_bias = {a: round(pts(pairs[f"{a}|{a}"]) - 0.5, 4) for a in names if f"{a}|{a}" in pairs}
avg = {a: (round(sum(v for v in S[a].values() if v is not None) / sum(v is not None for v in S[a].values()), 4)
           if any(v is not None for v in S[a].values()) else None) for a in names}

# Bradley-Terry with draws as half wins: w[a][b] = A's points over all battles against B (both sides)
w = {a: {b: 0.0 for b in names} for a in names}
for a, b in itertools.permutations(names, 2):
    r = pairs.get(f"{a}|{b}")
    if r is None:
        continue
    w[a][b] += pts(r) * ep                                           # a as blue
    w[b][a] += (1.0 - pts(r)) * ep                                   # b as red
p = {a: 1.0 for a in names}
for _ in range(2000):
    new = {}
    for a in names:
        num = sum(w[a][b] for b in names if b != a)
        den = sum((w[a][b] + w[b][a]) / (p[a] + p[b]) for b in names if b != a and (w[a][b] + w[b][a]) > 0)
        new[a] = max(num, 1e-9) / den if den > 0 else p[a]
    g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
    p = {a: v / g for a, v in new.items()}
elo = {a: round(400 * math.log10(p[a]), 1) for a in names}

# family-vs-family mean scores and a permutation test over the members (HH vs RL: 5 x 5)
fams = {}
for a in names:
    fams.setdefault(FAMILY(a), []).append(a)


def fam_score(fa, fb):
    v = [S[a][b] for a in fams[fa] for b in fams[fb] if a != b and S[a].get(b) is not None]
    return (sum(v) / len(v)) if v else None


fam_mat = {fa: {fb: (round(fam_score(fa, fb), 4) if fam_score(fa, fb) is not None else None) for fb in fams} for fa in fams}


def perm_test(fa, fb, rounds=20000, seed=0):
    """two-sided permutation test of 'members of fa score 1/2 against members of fb' via the members' mean Elo gap."""
    A, B = fams[fa], fams[fb]
    obs = sum(elo[x] for x in A) / len(A) - sum(elo[x] for x in B) / len(B)
    pool = A + B
    rng = random.Random(seed)
    hit = 0
    for _ in range(rounds):
        rng.shuffle(pool)
        d = sum(elo[x] for x in pool[:len(A)]) / len(A) - sum(elo[x] for x in pool[len(A):]) / len(B)
        hit += abs(d) >= abs(obs) - 1e-12
    return round(obs, 1), round(hit / rounds, 4)


tests = {f"{fa}_vs_{fb}": perm_test(fa, fb) for fa, fb in (("HH", "RL"), ("HH", "D1b"), ("RL", "D1b"), ("HH", "X"))
         if fa in fams and fb in fams}

# intransitive triples among participants with clear pairwise results (score outside 0.5 +- margin)
margin = 0.05
beats = lambda a, b: S[a].get(b) is not None and S[a][b] > 0.5 + margin
cycles = [(a, b, c) for a, b, c in itertools.permutations(names, 3) if a < b and a < c and beats(a, b) and beats(b, c)
          and beats(c, a)]

res = {"config": cfg, "pairs_done": len(pairs), "pairs_expected": n_expected, "episodes_per_ordered_pair": ep,
       "score": {a: {b: (round(v, 4) if v is not None else None) for b, v in S[a].items()} for a in names},
       "avg_score": avg, "bt_elo": elo, "side_bias_selfplay": side_bias, "family_scores": fam_mat,
       "family_tests_elo_gap_p": tests, "intransitive_triples": cycles, "families": fams}
json.dump(res, open(out_path, "w"), indent=1)
print(f"pairs {len(pairs)}/{n_expected}, {ep} battles per ordered pair")
for a in sorted(names, key=lambda x: -elo[x]):
    sc = f"{avg[a]:.3f}" if avg[a] is not None else "  –  "
    print(f"  {a:6s} Elo {elo[a]:7.1f}  mean score {sc}  self-play side bias {side_bias.get(a, float('nan')):+.3f}")
print("family scores (row vs column):")
for fa in fams:
    print("  ", fa, {fb: v for fb, v in fam_mat[fa].items()})
print("tests (mean Elo gap, p):", tests)
print("intransitive triples:", cycles[:20], "..." if len(cycles) > 20 else "")
