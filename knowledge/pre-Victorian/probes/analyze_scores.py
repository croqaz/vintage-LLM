"""AUC + operating points per vintage model. Usage: python analyze_scores.py /tmp/pv2/scores_*.jsonl
(same protocol as ../Bart-Filters/RESULTS.md; clean old = heldout-Piston, heldout-Sprocket, piston_valid)."""

import glob
import json
import os
import sys
from collections import defaultdict


def auc(pos, neg):
    # prob that a random pos > random neg (ties 0.5)
    allv = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    # rank-based
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    sp = sum(ranks[k] for k, (x, l) in enumerate(allv) if l == 1)
    n1 = len(pos)
    n0 = len(neg)
    return (sp - n1 * (n1 + 1) / 2) / (n1 * n0)


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float('nan')
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


OLD = {'as1850.jsonl', 'heldout-Piston-n-Prose.jsonl', 'heldout-Sprocket-n-Say.jsonl', 'piston_valid.jsonl'}
CLEAN_OLD = {'heldout-Piston-n-Prose.jsonl', 'heldout-Sprocket-n-Say.jsonl', 'piston_valid.jsonl'}
for path in sorted(sys.argv[1:] or glob.glob('/tmp/pv2/scores_*.jsonl')):
    name = os.path.basename(path).replace('scores_', '').replace('.jsonl', '')
    by = defaultdict(list)
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        by[r['file']].append(r)
    print(f'\n################ {name}   ({len(rows)} docs)')
    print(f'{"set":34} {"n":>5} {"v_bpb p50":>10} {"m_bpb p50":>10} {"contrast p10/p50/p90":>24}')
    for f in sorted(by):
        c = [r['contrast'] for r in by[f]]
        print(
            f'{f:34} {len(c):5d} {q([r["v_bpb"] for r in by[f]], 0.5):10.2f} {q([r["m_bpb"] for r in by[f]], 0.5):10.2f}   {q(c, 0.1):6.2f}/{q(c, 0.5):6.2f}/{q(c, 0.9):6.2f}'
        )
    old_all = [r for f in OLD for r in by.get(f, [])]
    clean_old = [r for f in CLEAN_OLD for r in by.get(f, [])]
    groups = {
        'smoltalk convs': [r for f in by if f.startswith('smoltalk') and not f.endswith('_turns.jsonl') for r in by[f]],
        'user turns': [r for f in by if f.endswith('_turns.jsonl') for r in by[f] if r.get('role') == 'user'],
        'assistant turns': [r for f in by if f.endswith('_turns.jsonl') for r in by[f] if r.get('role') == 'assistant'],
        'TinyStories': by.get('tinystories.jsonl', []),
    }
    print('\nAUC (modern > old, vs all 1,600 old docs):')
    print(f'{"signal":26}' + ''.join(f'{g:>18}' for g in groups))
    for sig in ['v_bpb', 'contrast', 'fert_contrast', 'peaks_per_100w']:
        print(f'{sig:26}' + ''.join(f'{auc([r[sig] for r in grp], [r[sig] for r in old_all]):18.3f}' for grp in groups.values()))
    # operating points: threshold keeping >=99.9% and >=99% of CLEAN old
    co = sorted(r['contrast'] for r in clean_old)
    for keep in (0.999, 0.99):
        thr = co[int(len(co) * keep)] if int(len(co) * keep) < len(co) else co[-1]
        print(f'\nthreshold keeping >={keep:.1%} of clean old: contrast >= {thr:.3f}  -> DROP rates:')
        for f in sorted(by):
            c = [r['contrast'] for r in by[f]]
            print(f'   {f:34} {100 * sum(x >= thr for x in c) / len(c):6.1f}%')
    # length buckets AUC for contrast
    print('\ncontrast AUC by length bucket (all modern vs old):')
    mods = [r for f in by if f.startswith('smoltalk') or f == 'tinystories.jsonl' for r in by[f]]
    for lo, hi in [(0, 30), (30, 60), (60, 120), (120, 250), (250, 100000)]:
        p = [r['contrast'] for r in mods if lo <= r['n_words'] < hi]
        n = [r['contrast'] for r in old_all if lo <= r['n_words'] < hi]
        if p and n:
            print(f'   {lo:4d}-{hi if hi < 100000 else "inf":>4} words  AUC {auc(p, n):.3f}  (n {len(p)}/{len(n)})')
    # what gets dropped in as1850 at the 99.9 threshold
    thr = co[int(len(co) * 0.999)]
    print(f'\nas1850 drops at thr {thr:.3f}:')
    for r in sorted(by['as1850.jsonl'], key=lambda r: -r['contrast']):
        if r['contrast'] >= thr:
            print(f'   c={r["contrast"]:.2f} v={r["v_bpb"]:.2f} ocr={r["ocr_frac"]:.2f} :: {r["text"][:90]!r}')
    print(f'\nheldout-Piston + piston_valid drops at thr {thr:.3f} (top 8):')
    k = 0
    for r in sorted(by['heldout-Piston-n-Prose.jsonl'] + by['piston_valid.jsonl'], key=lambda r: -r['contrast']):
        if r['contrast'] >= thr and k < 8:
            print(f'   c={r["contrast"]:.2f} :: {r["text"][:100]!r}')
            k += 1
