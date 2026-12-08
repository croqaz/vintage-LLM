#!/usr/bin/env python
"""Normalise a chat JSONL so every line is {"messages": [...]}.

Some of our sources store a bare list of messages per line:

    [{"role": "user", ...}, {"role": "assistant", ...}]

and others store an object:

    {"messages": [{"role": "user", ...}, ...]}

Both are readable by hand and both are accepted by our own scripts, which is
why the difference survived the v3 build unnoticed. HuggingFace `datasets`
accepts only the second: its JSON loader parses each line with ujson and a
bare array raises `ValueError: Trailing data`, which surfaces as an opaque
`DatasetGenerationError` several frames later. Mixing the two shapes in one
`dataset_path` fails even if each file would load alone, because the inferred
schemas disagree.

This rewrites to the object form and leaves the messages untouched. Files
already in object form pass through unchanged, so it is safe to run over a
whole directory.

Usage:
    python scripts/normalise_messages.py IN.jsonl OUT.jsonl
    python scripts/normalise_messages.py IN.jsonl --check
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROLES = ('system', 'user', 'assistant')


def normalise(record):
    """A record in either shape -> the object shape. Raises on anything else."""
    if isinstance(record, list):
        messages = record
    elif isinstance(record, dict) and 'messages' in record:
        messages = record['messages']
    else:
        raise ValueError(f'neither a message list nor a dict with "messages": {type(record).__name__}')
    if not isinstance(messages, list) or not messages:
        raise ValueError('empty or non-list messages')
    for m in messages:
        if not isinstance(m, dict) or 'role' not in m or 'content' not in m:
            raise ValueError(f'malformed message: {str(m)[:80]}')
    return {'messages': messages}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path, nargs='?')
    p.add_argument('--check', action='store_true', help='report shapes and write nothing')
    a = p.parse_args()

    if not a.check and a.destination is None:
        p.error('give a destination, or use --check')
    if not a.source.is_file():
        print(f'no such file: {a.source}', file=sys.stderr)
        return 1

    shapes = Counter()
    roles = Counter()
    out = []
    for n, line in enumerate(a.source.open(encoding='utf-8'), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            print(f'{a.source}:{n}: {e}', file=sys.stderr)
            return 1
        shapes['list' if isinstance(record, list) else 'dict'] += 1
        try:
            fixed = normalise(record)
        except ValueError as e:
            print(f'{a.source}:{n}: {e}', file=sys.stderr)
            return 1
        roles.update(m['role'] for m in fixed['messages'])
        if not a.check:
            out.append(json.dumps(fixed, ensure_ascii=False))

    total = sum(shapes.values())
    print(f'{a.source}')
    print(f'  records   {total:,}')
    print(f'  shapes    {dict(shapes)}')
    print(f'  roles     {dict(roles)}')
    unexpected = set(roles) - set(ROLES)
    if unexpected:
        print(f'  WARNING unexpected roles: {sorted(unexpected)}')

    if a.check:
        print('  check only, nothing written')
        return 0
    a.destination.parent.mkdir(parents=True, exist_ok=True)
    a.destination.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print(f'  wrote     {a.destination} ({a.destination.stat().st_size / 1e6:.1f} MB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
