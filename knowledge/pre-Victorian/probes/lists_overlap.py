"""Compare our banned list (../../pre1900/data/banned.txt) with the bartholomew tiers (../Bart-Filters/bartholomew_banned/)
and ground every single-word term of ours in the Vintage-words entry-date lexicon (2026-09-16). CPU, ~20 s.
Usage: python lists_overlap.py
"""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def load(p):
    return [s.strip().lower() for s in open(p, encoding='utf-8') if s.strip() and not s.strip().startswith('#')]


ours = set(load(os.path.join(HERE, '..', '..', 'pre1900', 'data', 'banned.txt')))
B = os.path.join(HERE, '..', 'Bart-Filters', 'bartholomew_banned')
t1, t2, t3 = (set(load(os.path.join(B, f))) for f in ('tier1.txt', 'tier2.txt', 'tier3.txt'))
strip, allow = set(load(os.path.join(B, 'strip_only.txt'))), set(load(os.path.join(B, 'allow_list.txt')))
bart = t1 | t2 | t3 | strip
print(f'ours {len(ours)} | bart tier1 {len(t1)} tier2 {len(t2)} tier3 {len(t3)} strip {len(strip)} allow {len(allow)} union {len(bart)}')
print(f'shared {len(ours & bart)} | ours only {len(ours - bart)} | bart only {len(bart - ours)}: {sorted(bart - ours)}')
print(f'ours that bartholomew re-admitted as pre-1931 ({len(ours & allow)}): {sorted(ours & allow)}')
single = sorted(t for t in ours if ' ' not in t and re.fullmatch(r"[a-z][a-z'.-]*", t))
print(f'our single-word terms: {len(single)}; multi-word: {len(ours) - len(single)}')
ed = {}
for line in open(os.path.join(HERE, '..', 'LINKS', 'Vintage-words', 'dates', 'entry-dates.jsonl')):
    d = json.loads(line)
    ed[d['w']] = d
attested, undated = [], []
for w in single:
    d = ed.get(w)
    if d is None:
        undated.append(w)
        continue
    books_1800_plus = sum(d['bk'][6:])
    if books_1800_plus >= 10 and 'modern_dominant' not in d.get('flags', []):
        attested.append((w, d['entry'], d['conf'], books_1800_plus))
print(f'\nsingle words attested in >=10 books 1800-1900 and not modern_dominant ({len(attested)}):')
for r in attested:
    print('  ', r)
print(f'\nsingle words never attested before 1900 ({len(undated)}):')
print('  ', undated)
