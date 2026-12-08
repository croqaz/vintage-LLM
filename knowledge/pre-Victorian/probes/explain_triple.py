"""Word-level explanations and the anachronism triple test per scorer, from contrast_pilot_v2 outputs (2026-09-16).
Triple test: a word is an anachronism iff delta >= 8 bits AND modern bits <= 7 AND lowercase alphabetic AND
not attested pre-1900 in entry-dates (UNDATED or modern_dominant). CPU, ~30 s.
Usage: python explain_triple.py /tmp/pv2/scores_75M.jsonl [more score files]
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ed = {}
for line in open(os.path.join(HERE, '..', 'LINKS', 'Vintage-words', 'dates', 'entry-dates.jsonl')):
    d = json.loads(line)
    ed[d['w']] = d


def status(w):
    d = ed.get(w.lower().strip('.,;:!?"\'()[]'))
    if not d:
        return 'UNDATED'
    if 'modern_dominant' in d.get('flags', []):
        return 'modern_dom'
    return f'attested {d["entry"]}{d["conf"]} ({sum(d["bk"][6:])} books 1800+)'


OLD = {'as1850.jsonl', 'heldout-Piston-n-Prose.jsonl', 'heldout-Sprocket-n-Say.jsonl', 'piston_valid.jsonl'}
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    name = os.path.basename(path)
    random.seed(7)
    print(f'\n################ {name}: sample explanations (top-3 words with delta >= 8)')
    for f in ['smoltalk_everyday_turns.jsonl', 'smoltalk_magpie.jsonl', 'heldout-Piston-n-Prose.jsonl', 'as1850.jsonl']:
        for r in random.sample([r for r in rows if r['file'] == f], 3):
            print(f'  [{f[:16]}] c={r["contrast"]:+.2f} :: {r["text"][:70]!r}')
            for w, dlt, v, m in [t for t in r['top_words'] if t[1] >= 8][:3]:
                print(f'        {w!r:22} d{dlt:5.1f} (v {v:5.1f} / m {m:5.1f})  {status(w)}')
    by = defaultdict(list)
    finds = Counter()
    old_fp = Counter()
    for r in rows:
        fl = []
        for w, dlt, v, m in r['top_words']:
            w2 = w.lower().strip('.,;:!?"\'()[]')
            if dlt >= 8 and m <= 7 and w[:1].islower() and w2.isalpha() and status(w) in ('UNDATED', 'modern_dom'):
                fl.append(w2)
        by[r['file']].append(bool(fl))
        if r['file'].startswith('smoltalk'):
            finds.update(fl)
        elif r['file'] in OLD:
            old_fp.update(fl)
    print('\n  triple test, documents with >=1 flagged word:')
    for f, v in sorted(by.items()):
        print(f'     {f:34} {100 * sum(v) / len(v):5.1f}%')
    print('  top smoltalk finds:', finds.most_common(30))
    print('  flagged inside OLD sets (false positives):', old_fp.most_common(30))
