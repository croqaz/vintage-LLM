#!/usr/bin/env python
"""Apply the ASCII fold to a chat JSONL, without the gpt1900 period repair.

`data/vintage-ft-v3/` is assembled from two sources and they must agree on
punctuation. gpt1900 had its em dashes destroyed and restored as `--`; the
generated knowledge set still writes real em dashes at 36.4 per 100k. Left
alone, a fine-tune would see both conventions and learn neither.

Folds the same characters as `repair_gpt1900.py` (see its docstring for the
reasoning) and leaves accented letters alone.

    python scripts/ascii_fold_jsonl.py IN.jsonl OUT.jsonl [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_gpt1900 import ascii_fold, messages_of, non_ascii  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()

    before, after = Counter(), Counter()
    chars = 0
    out = []
    for line in a.source.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for message in messages_of(record):
            text = message.get('content', '')
            if not text:
                continue
            chars += len(text)
            before.update(non_ascii(text))
            message['content'] = ascii_fold(text)
            after.update(non_ascii(message['content']))
        out.append(json.dumps(record, ensure_ascii=False))

    nb, na = sum(before.values()), sum(after.values())
    print(f'{len(out):,} records, {chars:,} chars')
    print(f'non-ASCII {nb:,} ({nb / chars * 1e5:.1f}/100k) -> {na:,} ({na / chars * 1e5:.1f}/100k), {1 - na / nb:.1%} removed')
    print('remaining:', ', '.join(f'{ch!r}x{n}' for ch, n in after.most_common(6)) or 'none')

    if a.dry_run:
        print('dry run, nothing written')
        return 0
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    a.destination.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print(f'wrote {a.destination}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
