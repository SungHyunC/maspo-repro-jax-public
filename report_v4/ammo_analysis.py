"""N2 follow-up (10-23): Table I with 10 cannon bursts per aircraft (HHMARL default, every Table I so far) vs practically
unlimited (1000, both teams), JAX, aggressive 70/20/10 opponents, horizon 1000, 1000 episodes per cell.
usage: python3 report_v4/ammo_analysis.py"""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim2sim_jax', 'results_v4')
FAM = {'attack rule': ['attack_rule'], 'A (paper 30M)': ['maspo'],
       'C0 (paper +5M)': ['fair_c0_s1_35M', 'fair_c0_s2_35M', 'fair_c0_s3_35M'],
       'X (Table I opp +5M)': ['x6_ftA30_35M', 'x8_ftA30_s2_35M', 'x10_ftA30_s3_35M'],
       'D1b scratch 30M': ['d1b_scratch_s1_30M', 'd1b_scratch_s2_30M', 'd1b_scratch_s3_30M']}


def ten(tag, n):
    if tag == 'attack_rule':
        f = f'{R}/measure_attack_base_{n}v{n}.json' if n != 5 else None
    elif tag == 'maspo':
        f = f'{R}/table1_jax_maspo_{n}v{n}.json'
    else:
        f = f'{R}/table1_jax_x_{tag}_{n}v{n}.json'
    try:
        return json.load(open(f))['summary']
    except (TypeError, OSError):
        return None


def unl(tag, n):
    try:
        return json.load(open(f'{R}/ammo1000_jax_{tag}_{n}v{n}.json'))['summary']
    except OSError:
        return None


def cell(ss, key='win'):
    ss = [s for s in ss if s]
    if not ss:
        return '   -   '
    v = [100 * s[key] for s in ss]
    m = sum(v) / len(v)
    return f'{m:5.1f}' + (f' ({min(v):.0f}-{max(v):.0f})' if len(v) > 1 else '        ')


print(f"{'commander':22s}" + ''.join(f'{f"{n}v{n} 10 bursts":>20s}{f"{n}v{n} unlimited":>20s}' for n in (3, 5, 10)))
for f, tags in FAM.items():
    row = f'{f:22s}'
    for n in (3, 5, 10):
        row += f'{cell([ten(t, n) for t in tags]):>20s}{cell([unl(t, n) for t in tags]):>20s}'
    print(row)
print('win %, mean over seeds (min-max); paper MA-SPO 90 / 87 / 83')
print('\nloss % (mean):')
for f, tags in FAM.items():
    print(f'{f:22s}' + ''.join(f'{cell([ten(t, n) for t in tags], "loss"):>20s}{cell([unl(t, n) for t in tags], "loss"):>20s}' for n in (3, 5, 10)))
