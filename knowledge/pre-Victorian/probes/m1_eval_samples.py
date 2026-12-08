"""M1 end-to-end evaluation on the pilot samples (../Bart-Filters/samples): per file, per mode, drop rates and the
main score distributions, using the detector package rather than the pilot scripts.
Usage (GPU, ~2 min): python m1_eval_samples.py [--out /tmp/m1/scored.jsonl]
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from detector.decide import decide  # noqa: E402
from detector.score import Config, Detector  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/tmp/m1/scored.jsonl')
ap.add_argument('--samples', default=os.path.join(HERE, '..', 'Bart-Filters', 'samples'))
ap.add_argument('--vintage', default=None)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
cfg = Config(mode='strict')
if a.vintage:
    cfg.vintage = a.vintage
det = Detector(cfg)
rows = []
t0 = time.time()
for path in sorted(glob.glob(os.path.join(a.samples, '*.jsonl'))):
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if len(r.get('text', '').split()) >= 5]
    name = os.path.basename(path)
    for i in range(0, len(recs), 256):
        for r, rs in zip(recs[i : i + 256], det.score_records(recs[i : i + 256])):
            d = {
                'file': name,
                'role': r.get('role'),
                'style': rs.style_max,
                'anach': rs.anachronism_score,
                'n_words': rs.n_words,
                'ocr': min(u.ocr.get('quality', 1.0) for u in rs.units),
                'contrib': rs.contributors[:5],
                'text': r['text'][:100],
            }
            for mode in ('strict', 'concepts', 'archive'):
                det.cfg.mode = mode
                if mode == 'archive':  # archive has its own weighting rules: re-weigh, then re-aggregate
                    for u in rs.units:
                        det._weigh(u)
                    rs_mode = det.aggregate(rs.units)
                else:
                    rs_mode = rs
                d['drop_' + mode] = not decide(rs_mode, det.cfg)[0]
                if mode == 'archive':
                    d['anach_archive'] = rs_mode.anachronism_score
            det.cfg.mode = 'strict'
            for u in rs.units:
                det._weigh(u)
            rows.append(d)
    print(f'  {name}: {len(recs)} docs, {time.time() - t0:.0f}s', file=sys.stderr)
with open(a.out, 'w') as f:
    for d in rows:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
print(f'\n{len(rows)} docs in {time.time() - t0:.0f}s -> {a.out}\n')
by = defaultdict(list)
for d in rows:
    by[d['file']].append(d)


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float('nan')


print(f'{"set":34} {"n":>5} {"style p10/p50/p90":>22} {"anach p50/p90/max":>20} {"drop strict":>12} {"concepts":>9} {"archive":>8}')
for f, ds in sorted(by.items()):
    st = [d['style'] for d in ds if d['style'] is not None]
    an = [d['anach'] for d in ds]
    print(
        f'{f:34} {len(ds):5d}  {q(st, 0.1):+.2f}/{q(st, 0.5):+.2f}/{q(st, 0.9):+.2f}    {q(an, 0.5):5.1f}/{q(an, 0.9):5.1f}/{max(an):5.1f}   '
        f'{100 * sum(d["drop_strict"] for d in ds) / len(ds):9.1f}% {100 * sum(d["drop_concepts"] for d in ds) / len(ds):8.1f}% {100 * sum(d["drop_archive"] for d in ds) / len(ds):7.1f}%'
    )
OLD = {'as1850.jsonl', 'heldout-Piston-n-Prose.jsonl', 'heldout-Sprocket-n-Say.jsonl', 'piston_valid.jsonl'}
print('\nTop anachronism contributors in OLD sets (false positives to review):')
c = Counter()
for d in rows:
    if d['file'] in OLD:
        for label, v in d['contrib']:
            if v > 0:
                c[label] += 1
print('  ', c.most_common(30))
print('\nOLD documents dropped in concepts mode:')
for d in rows:
    if d['file'] in OLD and d['drop_concepts']:
        print(f'   [{d["file"][:12]}] anach {d["anach"]:.1f} ocr {d["ocr"]:.2f} {d["contrib"][:3]} :: {d["text"][:80]!r}')
print('\nTop anachronism contributors in smoltalk:')
c = Counter()
for d in rows:
    if d['file'].startswith('smoltalk'):
        for label, v in d['contrib']:
            if v > 0:
                c[label] += 1
print('  ', c.most_common(40))
