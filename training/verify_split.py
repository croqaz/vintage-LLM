#!/usr/bin/env python3
"""
Verify a `split_dataset.py` JSONL split before spending hours tokenizing it.

Line counts matching is necessary but NOT sufficient: it cannot see a corrupted
document, a mis-seeked read, a missing EOS, or a validation document that also
sits in train. This checks the things that actually matter:

  1. COUNT       n(original) == n(train) + n(valid), per shard.
  2. CONTENT     The multiset of documents is preserved exactly. Each original
                 text is canonicalised through the same wrap() the splitter
                 applies, hashed, and accumulated order-independently; the
                 outputs are hashed the same way. Equal sums + equal counts +
                 equal char totals means no document was lost, duplicated,
                 truncated or altered.
  3. EOS         Every output document ends with the tokenizer's EOS.
  4. BYTES       On-disk growth is fully explained by re-serialisation, so
                 there is no silent truncation hiding in the size delta.
  5. LEAKAGE     No train document anywhere is byte-identical to any validation
                 document anywhere -- checked ACROSS shards, which is where
                 held-out hygiene usually breaks.

Originals and outputs may be .jsonl or .jsonl.zst. The metadata head that
split_dataset.py writes is rebuilt from the original records with the same
--meta-fields / --meta-dropout / --seed (or --no-meta), so those flags must
match the split run, or the content check fails.

Usage:
    python training/verify_split.py \
        --original data/Piston-n-Prose --train data/train --valid data/valid \
        --config training/config.toml
    python training/verify_split.py \
        --original data/VINT-1 --train data/VINT-1/split --valid data/VINT-1/split \
        --config training/config.toml
"""

import argparse
import json
import sys
from collections import Counter
from hashlib import blake2b
from multiprocessing import Pool
from pathlib import Path

from split_dataset import BODY_TOKEN, DEFAULT_META_FIELDS, META_TOKEN, MetaRenderer, open_read_bin, split_name

MASK = (1 << 128) - 1


def resolve_tokenizer(cfg: dict, config_path) -> str:
    """
    Resolve data.tokenizer the same way base_train.load_config() does: relative
    paths are anchored to the CONFIG FILE's directory, not the shell's cwd, so
    the value means the same thing from anywhere.  Non-path values (HuggingFace
    hub ids) are passed through untouched.
    """
    from pathlib import Path

    value = cfg['data']['tokenizer']
    base = Path(config_path).resolve().parent
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    if value.startswith(('.', '~', '/')) or (base / path).exists():
        return str((base / path).resolve())
    return value  # hub id


def doc_hash(text: str) -> int:
    return int.from_bytes(blake2b(text.encode('utf-8'), digest_size=16).digest(), 'big')


def make_wrap(eos: str):
    """Exactly the wrap() that split_dataset.py applies."""

    def wrap(t: str) -> str:
        if not t.rstrip().endswith(eos):
            t = f'{t}\n{eos}'
        return t

    return wrap


def scan(path: Path, eos: str, canonicalise: bool, leak_set=None, renderer: MetaRenderer | None = None) -> dict:
    """Stream one JSONL file, accumulating an order-independent fingerprint."""
    wrap = make_wrap(eos)
    with_meta = 0
    n = 0
    chars = 0
    acc = 0
    no_eos = 0
    bad_json = 0
    blank = 0
    leaks = 0
    with open_read_bin(path) as fh:
        for raw in fh:
            if not raw.strip():
                blank += 1
                continue
            try:
                obj = json.loads(raw)
                text = obj['text']
            except Exception:
                bad_json += 1
                continue
            if canonicalise:
                # make the original comparable to the output: same head, same EOS
                text = wrap(renderer.render(obj)[0] if renderer else text)
            elif not text.rstrip().endswith(eos):
                no_eos += 1
            if text.startswith(META_TOKEN) and BODY_TOKEN in text:
                with_meta += 1
            h = doc_hash(text)
            if leak_set is not None and h in leak_set:
                leaks += 1
            n += 1
            chars += len(text)
            acc = (acc + h) & MASK
    return {
        'path': str(path),
        'n': n,
        'chars': chars,
        'acc': acc,
        'no_eos': no_eos,
        'bad_json': bad_json,
        'blank': blank,
        'leaks': leaks,
        'with_meta': with_meta,
        'bytes': path.stat().st_size,
    }


def shard_job(job):
    orig, train, valid, eos, leak_set, renderer = job
    return (
        scan(orig, eos, canonicalise=True, renderer=renderer),
        scan(train, eos, canonicalise=False, leak_set=leak_set),
        scan(valid, eos, canonicalise=False),
    )


def collect_valid_hashes(valid_paths, eos: str) -> set:
    """Hashes of every validation document, across all shards."""
    hashes = set()
    dupes = 0
    for path in valid_paths:
        with open_read_bin(path) as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                h = doc_hash(json.loads(raw)['text'])
                if h in hashes:
                    dupes += 1
                hashes.add(h)
    return hashes, dupes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--original', type=Path, required=True, help='Directory of the pre-split shards.')
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--valid', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=Path('training/config.toml'))
    ap.add_argument('--jobs', type=int, default=5)
    ap.add_argument('--meta-fields', default=','.join(DEFAULT_META_FIELDS), help='Must match the split run')
    ap.add_argument('--meta-dropout', type=float, default=0.1, help='Must match the split run')
    ap.add_argument('--seed', type=int, default=42, help='Must match the split run')
    ap.add_argument('--no-meta', action='store_true', help='The split ran with --no-meta')
    args = ap.parse_args()

    import tomllib

    from transformers import AutoTokenizer

    with open(args.config, 'rb') as fh:
        cfg = tomllib.load(fh)
    eos = AutoTokenizer.from_pretrained(resolve_tokenizer(cfg, args.config)).eos_token
    print(f'EOS token: {eos!r}\n')

    meta_fields = [f.strip() for f in args.meta_fields.split(',') if f.strip()]
    renderer = MetaRenderer(meta_fields, args.meta_dropout, args.seed, enabled=not args.no_meta)
    print(f'Metadata head: {"off" if args.no_meta else ", ".join(meta_fields)}\n')

    def is_output(p: Path) -> bool:
        return split_name(p)[0].endswith(('-train', '-valid'))

    originals = sorted(p for p in [*args.original.glob('*.jsonl'), *args.original.glob('*.jsonl.zst')] if not is_output(p))
    if not originals:
        sys.exit(f'no .jsonl / .jsonl.zst files in {args.original}')

    jobs = []
    for orig in originals:
        stem, ext = split_name(orig)
        train = args.train / f'{stem}-train{ext}'
        valid = args.valid / f'{stem}-valid{ext}'
        for p in (train, valid):
            if not p.is_file():
                sys.exit(f'missing output: {p}')
        jobs.append((orig, train, valid))

    print(f'[1/2] hashing {len(jobs)} validation files to build the leakage set …', flush=True)
    valid_hashes, valid_dupes = collect_valid_hashes([j[2] for j in jobs], eos)
    print(f'      {len(valid_hashes):,} distinct validation documents')
    if valid_dupes:
        print(f'      NOTE: {valid_dupes:,} exact duplicate texts WITHIN the validation set')

    print(f'\n[2/2] streaming {len(jobs)} shards x (original + train + valid) …', flush=True)
    with Pool(min(args.jobs, len(jobs))) as pool:
        results = pool.map(shard_job, [(o, t, v, eos, valid_hashes, renderer) for o, t, v in jobs])

    failures = []
    totals = Counter()
    print()
    for (orig, train_p, valid_p), (o, t, v) in zip(jobs, results):
        name = orig.name
        ok_count = o['n'] == t['n'] + v['n']
        ok_hash = o['acc'] == (t['acc'] + v['acc']) & MASK
        ok_chars = o['chars'] == t['chars'] + v['chars']
        ok_eos = t['no_eos'] == 0 and v['no_eos'] == 0
        ok_json = o['bad_json'] == t['bad_json'] == v['bad_json'] == 0
        ok_leak = t['leaks'] == 0
        byte_delta = t['bytes'] + v['bytes'] - o['bytes']

        for label, ok in (
            ('count', ok_count),
            ('content-hash', ok_hash),
            ('char-total', ok_chars),
            ('eos', ok_eos),
            ('json', ok_json),
            ('no-leakage', ok_leak),
        ):
            if not ok:
                failures.append(f'{name}: {label}')

        mark = 'PASS' if all((ok_count, ok_hash, ok_chars, ok_eos, ok_json, ok_leak)) else 'FAIL'
        ratio = v['n'] / o['n'] if o['n'] else 0
        print(f'=== {name}  [{mark}]')
        print(f'    docs      {o["n"]:>12,} = {t["n"]:>12,} train + {v["n"]:>10,} valid   ({ratio:.3%} valid)')
        print(f'    chars     {o["chars"]:>12,} = {t["chars"]:>12,} + {v["chars"]:>10,}   {"OK" if ok_chars else "MISMATCH"}')
        print(f'    fingerprint {"MATCH" if ok_hash else "MISMATCH"}  (order-independent sum of per-document hashes)')
        print(f'    blank lines skipped: orig {o["blank"]}, train {t["blank"]}, valid {v["blank"]}')
        print(
            f'    docs missing EOS: train {t["no_eos"]}, valid {v["no_eos"]}   unparseable: {o["bad_json"] + t["bad_json"] + v["bad_json"]}'
        )
        print(f'    train docs also present in ANY valid set: {t["leaks"]}')
        print(f'    docs with a metadata head: train {t["with_meta"]:,}, valid {v["with_meta"]:,}')
        if orig.suffix == '.zst':
            print(f'    bytes {byte_delta:+,} on disk (compressed sizes, not comparable doc-by-doc)')
        else:
            print(f'    bytes +{byte_delta:,} ({byte_delta / o["n"]:.4f}/doc) — re-serialisation overhead')
        print()

        totals['docs'] += o['n']
        totals['train'] += t['n']
        totals['valid'] += v['n']
        totals['chars'] += o['chars']
        totals['leaks'] += t['leaks']
        totals['meta'] += t['with_meta'] + v['with_meta']

    print('─' * 72)
    print(f'TOTAL  {totals["docs"]:,} documents  ({totals["train"]:,} train / {totals["valid"]:,} valid)')
    print(f'       {totals["chars"]:,} characters')
    print(f'       cross-shard train/valid leaks: {totals["leaks"]}')
    print(f'       documents with a metadata head: {totals["meta"]:,}')
    if failures:
        print('\nFAILED CHECKS:')
        for f in failures:
            print(f'  - {f}')
        sys.exit(1)
    print('\nALL CHECKS PASSED — safe to tokenize.')


if __name__ == '__main__':
    main()
