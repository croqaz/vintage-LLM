#!/usr/bin/env python3
"""
Split TEXT/ JSONL dataset files into train and validation sets.

Reads files where each line is either:
  - A JSON object: {"text": "..."}
  - Plain text:    the line itself is the text

Ends each text with the tokenizer's EOS tokens and writes two output
files: <name>-train.<ext> and <name>-valid.<ext>, stored alongside the input
or in --output DIR.

Zstandard-compressed inputs (*.jsonl.zst, *.txt.zst) are read directly and the
outputs are written compressed too (<name>-train.jsonl.zst). A compressed
stream cannot be seeked, so pass 1 decompresses each shard once into a
temporary plain file (in --tmp-dir, default the output directory) and pass 2
seeks in that; the temp file is removed when the shard is done.

Metadata head (JSONL only). Record fields listed in --meta-fields (default
year, place, paper, author, title, in that order) are written in front of
the text, and <|body|> marks where the text starts:

  <|meta|>year: 1854<|meta|>title: THE PENINSULAR MAIL<|body|>The steamer ...
  <|eos|>

Null/empty fields are left out; values are cleaned (whitespace runs, including
newlines, become one space; '<|' and '|>' are removed). A record with none of
the fields gets no head at all. To keep the model usable without a head, some
records skip it: the chance is --meta-dropout for a record with one field,
falling linearly to 0 for a record with every field. The decision is a hash of
(--seed, record id), so it does not depend on order and verify_split.py can
repeat it. Pass --no-meta for the old behaviour.

If total character count across all texts in a file is < 1000, only a
-train file is written (no -valid).
"""

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
import tomllib
from array import array
from collections import Counter
from pathlib import Path
from random import Random

from compression import zstd
from transformers import AutoTokenizer

MIN_CHARS_FOR_SPLIT = 1000
ZST_SUFFIX = '.zst'
ZST_LEVEL = 3  # zstd's own default: ~fast, ratio close to what the corpus shipped with
WRITE_BUFFER = 1 << 22


def is_zst(path: Path) -> bool:
    return path.suffix == ZST_SUFFIX


def split_name(path: Path) -> tuple[str, str]:
    """
    Return (base, ext) so outputs can be named f'{base}-train{ext}'.

    'shard.jsonl'     -> ('shard', '.jsonl')
    'shard.jsonl.zst' -> ('shard', '.jsonl.zst')
    """
    if is_zst(path):
        inner = Path(path.stem)
        return inner.stem, inner.suffix + ZST_SUFFIX
    return path.stem, path.suffix


def open_read_bin(path: Path):
    """Binary reader; transparently decompresses .zst."""
    return zstd.open(path, 'rb') if is_zst(path) else open(path, 'rb')


def open_read_text(path: Path):
    """UTF-8 text reader; transparently decompresses .zst."""
    return zstd.open(path, 'rt', encoding='utf-8') if is_zst(path) else open(path, encoding='utf-8')


def open_write_text(path: Path):
    """
    Buffered UTF-8 text writer; compresses when the target ends in .zst.

    The BufferedWriter between the text layer and ZstdFile batches the
    millions of small per-document writes into 4 MiB compressor calls.
    """
    if is_zst(path):
        raw = zstd.ZstdFile(path, 'w', level=ZST_LEVEL)
        return io.TextIOWrapper(io.BufferedWriter(raw, buffer_size=WRITE_BUFFER), encoding='utf-8')
    return open(path, 'w', encoding='utf-8', buffering=WRITE_BUFFER)


META_TOKEN = '<|meta|>'
BODY_TOKEN = '<|body|>'
DEFAULT_META_FIELDS = ('year', 'place', 'paper', 'author', 'title')
_WS_RE = re.compile(r'\s+')


def clean_meta_value(value) -> str:
    """One-line, special-token-free string for a metadata value ('' = leave the field out)."""
    if value is None or isinstance(value, (dict, list)):
        return ''
    text = str(value).replace('<|', '').replace('|>', '')
    return _WS_RE.sub(' ', text).strip()


def meta_drop_probability(n_present: int, n_fields: int, rate: float) -> float:
    """rate for a record with 1 field, falling linearly to 0 for a record with all n_fields."""
    if n_present <= 0 or n_present >= n_fields:
        return 0.0
    if n_fields == 1:
        return 0.0
    return rate * (n_fields - n_present) / (n_fields - 1)


def _unit_hash(seed: int, key: str) -> float:
    """Deterministic uniform [0, 1) from (seed, key)."""
    digest = hashlib.blake2b(f'{seed}:{key}'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'big') / 2**64


class MetaRenderer:
    """
    Turns a JSONL record into the document text the model will see (before EOS).

    render() returns (text, status) with status one of:
      'meta'    — head written
      'dropped' — record had metadata but drew a skip
      'none'    — record had no metadata fields (or meta is disabled)
    """

    def __init__(self, fields=DEFAULT_META_FIELDS, dropout: float = 0.1, seed: int = 42, enabled: bool = True):
        self.fields = tuple(fields)
        self.dropout = dropout
        self.seed = seed
        self.enabled = enabled and bool(self.fields)

    def head(self, obj: dict) -> list[tuple[str, str]]:
        pairs = []
        for key in self.fields:
            value = clean_meta_value(obj.get(key))
            if value:
                pairs.append((key, value))
        return pairs

    def render(self, obj: dict) -> tuple[str, str]:
        text = obj['text']
        if not self.enabled:
            return text, 'none'
        pairs = self.head(obj)
        if not pairs:
            return text, 'none'
        p = meta_drop_probability(len(pairs), len(self.fields), self.dropout)
        if p > 0:
            key = obj.get('id')
            if key is None:  # no stable id: fall back to the text itself
                key = hashlib.blake2b(text.encode('utf-8'), digest_size=16).hexdigest()
            if _unit_hash(self.seed, str(key)) < p:
                return text, 'dropped'
        head = ''.join(f'{META_TOKEN}{k}: {v}' for k, v in pairs)
        return f'{head}{BODY_TOKEN}{text}', 'meta'


def check_meta_tokens(tokenizer) -> None:
    """
    Abort unless <|meta|> and <|body|> each encode to ONE token inside the base vocab.

    The id check matters: if a token is listed in tokenizer.json's added_tokens
    but missing from model.vocab, the tokenizers library appends it past the end
    (id >= vocab_size), which no model embedding table covers.
    """
    for tok in (META_TOKEN, BODY_TOKEN):
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) != 1:
            sys.exit(
                f'Error: tokenizer encodes {tok!r} as {len(ids)} tokens {ids}, not one special token. '
                'Use a tokenizer that has it (e.g. tokenizers/t-v5) or pass --no-meta.'
            )
        if ids[0] >= tokenizer.vocab_size:
            sys.exit(
                f'Error: {tok!r} is id {ids[0]}, outside the base vocab (size {tokenizer.vocab_size}). '
                "It is in tokenizer.json's added_tokens but not in model.vocab; rename it there too, or pass --no-meta."
            )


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


def detect_format(line: str) -> str:
    """Return 'jsonl' if the line is a JSON object with a 'text' key, else 'text'."""
    try:
        obj = json.loads(line)
        if isinstance(obj, dict) and 'text' in obj:
            return 'jsonl'
    except (json.JSONDecodeError, ValueError):
        pass
    return 'text'


def sniff_format(path: Path) -> str:
    """Detect 'jsonl' vs 'text' by reading ONLY the first non-empty line."""
    with open_read_text(path) as fh:
        for raw in fh:
            line = raw.strip()
            if line:
                return detect_format(line)
    return 'text'


def read_whole_text(path: Path) -> list[str]:
    """Read a plain-text file as ONE document. Only used for the non-JSONL path."""
    with open_read_text(path) as fh:
        stripped = fh.read().strip()
    return [stripped] if stripped else []


def scan_jsonl(path: Path, spool=None) -> tuple[array, array, array]:
    """
    Pass 1 of the streaming JSONL split: index the file without holding it.

    Returns three parallel arrays, one entry per non-empty line:
      offsets  — byte offset of the line in the (decompressed) stream
      lengths  — character length of that line's "text" field
      scores   — _boundary_score() of that text

    Cost is ~26 bytes/line of RAM (vs. the whole corpus), so a 38 GB / 10 M-line
    shard indexes in well under a gigabyte.

    If *spool* (a binary file opened for writing) is given, every raw line is
    copied into it as it is read, so the offsets are valid in the spool. That
    is how .zst inputs get a seekable copy without a second decompression pass.
    """
    offsets, lengths, scores = array('q'), array('q'), array('b')
    compressed = is_zst(path)
    size = path.stat().st_size
    next_report = 1 << 30
    with open_read_bin(path) as fh:
        offset = 0
        for raw in fh:
            start = offset
            offset += len(raw)
            if spool is not None:
                spool.write(raw)
            if not raw.strip():
                continue
            text = json.loads(raw)['text']
            offsets.append(start)
            lengths.append(len(text))
            scores.append(_boundary_score(text))
            if start >= next_report:
                # A .zst stream has no cheap decompressed total, so report GiB read instead of %.
                where = f'{start / (1 << 30):6.1f} GiB decompressed' if compressed else f'{start / size:5.1%}'
                print(f'        indexing {where}  ({len(offsets):,} docs)', flush=True)
                next_report = start + (1 << 30)
    return offsets, lengths, scores


def read_jsonl_obj(fh, offset: int) -> dict:
    """
    Pass 2 helper: pull one document back out of the file by byte offset.

    *fh* must be opened in BINARY mode. scan_jsonl() records raw byte offsets,
    and seeking a text-mode handle to an arbitrary byte position is not
    supported by TextIOWrapper -- it only promises to accept opaque cookies
    from tell(). It happens to work for UTF-8 at a line boundary, but the
    contract does not hold, so read bytes and let json.loads do the decoding.
    """
    fh.seek(offset)
    return json.loads(fh.readline())


# Patterns for boundary detection
_PARAGRAPH_RE = re.compile(r'(\n\n|\r\n\r\n)\s*$')  # end-of-entry check
_SENTENCE_RE = re.compile(r'[.!?\u2026]["\')\]]*\s*$')  # end-of-entry check


def _boundary_score(text: str) -> int:
    """Score how clean a split would be *after* this entry. Higher is better."""
    if _PARAGRAPH_RE.search(text):
        return 3  # paragraph boundary
    if _SENTENCE_RE.search(text):
        return 2  # sentence boundary
    stripped = text.rstrip()
    if stripped and not stripped[-1].isalpha():
        return 1  # word boundary (ends on punctuation / digit / symbol)
    return 0  # ends mid-word


def find_char_split(text: str, train_ratio: float, tolerance: float = 0.05) -> int:
    """
    Find the best character index to split a single text string.
    Returns i: text[:i] → train, text[i:] → valid.
    Priority: paragraph boundary > sentence boundary > word boundary > exact target.
    Searches within ±tolerance of the target position.
    """
    n = len(text)
    target = int(n * train_ratio)
    window = int(n * tolerance)
    lo = max(1, target - window)
    hi = min(n - 1, target + window)

    def best_in_range(positions: list[int]) -> int | None:
        in_range = [p for p in positions if lo <= p <= hi]
        return min(in_range, key=lambda p: abs(p - target)) if in_range else None

    # Paragraph: position right after \n\n
    pos = best_in_range([m.end() for m in re.finditer(r'\n\n+', text)])
    if pos is not None:
        return pos

    # Sentence: position right after sentence-ending punctuation + whitespace
    pos = best_in_range([m.end() for m in re.finditer(r'[.!?\u2026]["\')\]]*\s+', text)])
    if pos is not None:
        return pos

    # Word: position right after any whitespace run
    pos = best_in_range([m.end() for m in re.finditer(r'\s+', text)])
    if pos is not None:
        return pos

    return target  # last resort: hard cut


def find_split_index(lengths, scores, train_ratio: float = 0.9, tolerance: float = 0.05) -> int:
    """
    Return index i so that entries [:i] go to train and [i:] to valid.

    Takes per-entry CHARACTER LENGTHS and pre-computed _boundary_score() values
    rather than the texts themselves, so the caller never has to hold the corpus
    in memory. Looks for the cleanest boundary (paragraph > sentence > word)
    within tolerance of the target character position; falls back to the nearest
    entry boundary when nothing lands in that window.
    """
    total = sum(lengths)
    target = total * train_ratio
    tol = total * tolerance

    # cumulative[i] = total chars after including entry i
    cumulative = array('q')
    acc = 0
    for n in lengths:
        acc += n
        cumulative.append(acc)

    # Consider all entry-end positions inside the tolerance window.
    # Exclude the very last entry so validation always has at least one entry.
    candidates = [i for i in range(len(cumulative) - 1) if target - tol <= cumulative[i] <= target + tol]

    if not candidates:
        # Nothing in the window — pick the nearest entry boundary.
        candidates = [min(range(len(lengths) - 1), key=lambda i: abs(cumulative[i] - target))]

    # Highest score wins; ties broken by proximity to the target position.
    best = max(candidates, key=lambda i: (scores[i], -abs(cumulative[i] - target)))
    # entries[:best+1] → train, entries[best+1:] → valid
    return best + 1


def _assert_no_loss(label: str, original: int, *parts: int) -> None:
    """Abort loudly if the sum of *parts* doesn't equal *original*."""
    total = sum(parts)
    if total != original:
        raise RuntimeError(
            f'Integrity check FAILED for {label}: original {original} chars, output {total} chars (delta {total - original:+d})'
        )
    print(f'[ok]    {label}  — {original:,} lengths verified (no loss)')


def write_texts(path: Path, texts: list[str], fmt: str) -> None:
    with open_write_text(path) as fh:
        for text in texts:
            if fmt == 'jsonl':
                fh.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')
            else:
                fh.write(text.strip() + '\n')


def split_jsonl_streaming(
    input_path: Path,
    train_path: Path,
    valid_path: Path,
    wrap,
    valid_ratio: float,
    split_tolerance: float,
    shuffle: bool,
    seed: int,
    tmp_dir: Path,
    renderer: MetaRenderer,
) -> None:
    """
    Split a JSONL file without ever holding it in memory.

    Two passes over the file:
      1. scan_jsonl() builds a compact index (byte offset, char length, boundary
         score) — a few tens of bytes per document instead of the document.
      2. Documents are re-read one at a time by byte offset and streamed straight
         out to the -train / -valid files.

    This is what makes 38 GB shards splittable on a 62 GB machine. The result is
    identical to the old in-memory path, including the shuffled output ordering.

    A .zst input is decompressed once, during pass 1, into a temporary file in
    *tmp_dir*; pass 2 seeks in that copy, and it is removed on exit.
    """
    if not is_zst(input_path):
        _split_jsonl_indexed(
            input_path, input_path, None, train_path, valid_path, wrap, valid_ratio, split_tolerance, shuffle, seed, renderer
        )
        return
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=tmp_dir, prefix=f'.{input_path.name}.', suffix='.tmp', delete=True) as spool:
        _split_jsonl_indexed(
            input_path, Path(spool.name), spool, train_path, valid_path, wrap, valid_ratio, split_tolerance, shuffle, seed, renderer
        )


def _split_jsonl_indexed(
    input_path: Path,
    seekable_path: Path,
    spool,
    train_path: Path,
    valid_path: Path,
    wrap,
    valid_ratio: float,
    split_tolerance: float,
    shuffle: bool,
    seed: int,
    renderer: MetaRenderer,
) -> None:
    """
    Body of split_jsonl_streaming(); reads documents back from *seekable_path*.

    The split point is chosen on the body text lengths only; the metadata head
    is added in pass 2 and does not move it.
    """
    meta_stats = Counter()

    def render(obj: dict) -> str:
        text, status = renderer.render(obj)
        meta_stats[status] += 1
        return wrap(text)

    print(f'        pass 1/2: indexing {input_path.name} …', flush=True)
    offsets, lengths, scores = scan_jsonl(input_path, spool)
    if spool is not None:
        spool.flush()
    n_docs = len(offsets)
    if not n_docs:
        print(f'[skip]  {input_path.name}  — empty file')
        return
    if n_docs < 2:
        print(f'[train] {input_path.name}  — single document, writing as train only')
        with open(seekable_path, 'rb') as src, open_write_text(train_path) as out:
            out.write(json.dumps({'text': render(read_jsonl_obj(src, offsets[0]))}, ensure_ascii=False) + '\n')
        return

    order = list(range(n_docs))
    if shuffle:
        Random(seed).shuffle(order)

    # find_split_index works on the SHUFFLED sequence, exactly as before.
    ordered_lengths = array('q', (lengths[i] for i in order))
    ordered_scores = array('b', (scores[i] for i in order))
    split_at = find_split_index(ordered_lengths, ordered_scores, 1.0 - valid_ratio, tolerance=split_tolerance)

    raw_total = sum(ordered_lengths)
    raw_train = sum(ordered_lengths[:split_at])
    raw_valid = sum(ordered_lengths[split_at:])
    _assert_no_loss(input_path.name, raw_total, raw_train, raw_valid)

    print(f'        pass 2/2: writing {split_at:,} train / {n_docs - split_at:,} valid …', flush=True)
    written = 0
    with (
        open(seekable_path, 'rb') as src,
        open_write_text(train_path) as train_fh,
        open_write_text(valid_path) as valid_fh,
    ):
        for rank, idx in enumerate(order):
            out = train_fh if rank < split_at else valid_fh
            text = render(read_jsonl_obj(src, offsets[idx]))
            out.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')
            written += 1
            if written % 1_000_000 == 0:
                print(f'        wrote {written:,}/{n_docs:,} docs', flush=True)

    actual_ratio = raw_valid / raw_total
    print(
        f'[split] {input_path.name}  — {split_at:,} train / {n_docs - split_at:,} valid '
        f'(valid {actual_ratio:.1%} of chars, jsonl, streamed)'
    )
    if renderer.enabled:
        print(
            f'[meta]  {input_path.name}  — head on {meta_stats["meta"]:,}, dropped {meta_stats["dropped"]:,}, '
            f'no metadata {meta_stats["none"]:,}'
        )


def process_file(
    input_path: Path,
    tokenizer,
    delete_original: bool = False,
    valid_ratio: float = 0.1,
    split_tolerance: float = 0.05,
    shuffle: bool = False,
    seed: int = 42,
    output_dir: Path | None = None,
    tmp_dir: Path | None = None,
    renderer: MetaRenderer | None = None,
) -> None:
    stem, suffix = split_name(input_path)
    parent = input_path.parent
    out_dir = output_dir if output_dir is not None else parent

    if stem.endswith('-train') or stem.endswith('-valid'):
        base = stem[:-6]  # strip '-train' or '-valid' (both 6 chars)
        sibling = parent / f'{base}{"-valid" if stem.endswith("-train") else "-train"}{suffix}'
        if sibling.exists():
            print(f'[skip]  {input_path.name}  — already split (sibling {sibling.name} exists)')
        else:
            print(f'[skip]  {input_path.name}  — already has a -train/-valid suffix, skipping to avoid double-split')
        return

    fmt = sniff_format(input_path)

    eos = tokenizer.eos_token or ''
    if not eos:
        print('Warning: tokenizer has no eos_token', file=sys.stderr)

    train_path = out_dir / f'{stem}-train{suffix}'
    valid_path = out_dir / f'{stem}-valid{suffix}'

    def wrap(t: str) -> str:
        if not t.rstrip().endswith(eos):
            t = f'{t}\n{eos}'
        return t

    if fmt == 'jsonl':
        split_jsonl_streaming(
            input_path,
            train_path,
            valid_path,
            wrap,
            valid_ratio,
            split_tolerance,
            shuffle,
            seed,
            tmp_dir or out_dir,
            renderer or MetaRenderer(enabled=False),
        )
        if delete_original:
            input_path.unlink()
        return

    texts = read_whole_text(input_path)
    if not texts:
        print(f'[skip]  {input_path.name}  — empty file')
        return

    # Single document — wrap the whole file once, carve validation from the centre.
    text = wrap('\n'.join(t.strip() for t in texts).strip())

    if len(text) < MIN_CHARS_FOR_SPLIT:
        print(f'[train] {input_path.name}  — {len(text)} chars < {MIN_CHARS_FOR_SPLIT}, writing as train only')
        write_texts(train_path, [text], fmt)
        if delete_original:
            input_path.unlink()
        return

    # Validation is carved from the middle so both halves of the training text
    # stay contextually clean.  Two boundaries are found independently:
    #   split1 — end of train-part-1  (~45 % for valid_ratio=0.10)
    #   split2 — start of train-part-2 (~55 %)
    # train = text[:split1] + text[split2:]
    # valid = text[split1:split2]
    mid_start = (1.0 - valid_ratio) / 2  # e.g. 0.45
    mid_end = mid_start + valid_ratio  # e.g. 0.55

    split1 = find_char_split(text, mid_start, tolerance=split_tolerance)
    split2 = find_char_split(text, mid_end, tolerance=split_tolerance)

    if split2 <= split1:  # degenerate edge-case guard
        split2 = split1 + 1

    train_text = text[:split1] + text[split2:]
    valid_text = text[split1:split2]
    _assert_no_loss(input_path.name, len(text), len(train_text), len(valid_text))
    write_texts(train_path, [train_text], fmt)
    write_texts(valid_path, [valid_text], fmt)
    actual_ratio = len(valid_text) / len(text)
    print(f'[split] {input_path.name}  — valid {actual_ratio:.1%} of chars from centre (text)')

    if delete_original:
        input_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Split text/JSONL files into -train and -valid sets.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('files', nargs='+', help='Input file(s) to split (.jsonl, .txt, or either with .zst)')
    parser.add_argument(
        '--output',
        metavar='DIR',
        default=None,
        help='Directory for the -train/-valid files (created if missing); default: next to each input',
    )
    parser.add_argument(
        '--tmp-dir',
        metavar='DIR',
        default=None,
        help='Where .zst inputs are decompressed for pass 2 (one shard at a time); default: the output directory',
    )
    parser.add_argument(
        '--config',
        default='config.toml',
        help='Path to config.toml (reads data.tokenizer)',
    )
    parser.add_argument(
        '--split-ratio',
        type=float,
        default=0.05,
        metavar='RATIO',
        help='Fraction of entries reserved for validation',
    )
    parser.add_argument(
        '--split-tolerance',
        type=float,
        default=0.05,
        metavar='FRAC',
        help='Tolerance window (±fraction of total chars) for finding a clean split boundary',
    )
    parser.add_argument(
        '--shuffle',
        action='store_true',
        default=False,
        help='Shuffle entries before splitting (disabled by default)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed used when --shuffle is active',
    )
    parser.add_argument(
        '--meta-fields',
        default=','.join(DEFAULT_META_FIELDS),
        help='Comma-separated JSONL fields written, in this order, as the <|meta|> head',
    )
    parser.add_argument(
        '--meta-dropout',
        type=float,
        default=0.1,
        metavar='P',
        help='Chance to skip the head for a record with ONE meta field; falls linearly to 0 with all fields',
    )
    parser.add_argument('--no-meta', action='store_true', help='Do not write the metadata head')
    parser.add_argument(
        '--delete-original',
        action='store_true',
        default=False,
        help='Delete each input file after it has been split',
    )

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f'Error: config file not found: {config_path}', file=sys.stderr)
        sys.exit(1)

    with open(config_path, 'rb') as fh:
        config = tomllib.load(fh)

    tokenizer_path = resolve_tokenizer(config, config_path)
    print(f'Loading tokenizer from: {tokenizer_path}')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    meta_fields = [f.strip() for f in args.meta_fields.split(',') if f.strip()]
    renderer = MetaRenderer(meta_fields, args.meta_dropout, args.seed, enabled=not args.no_meta)
    if renderer.enabled:
        check_meta_tokens(tokenizer)
        print(f'Metadata head: {", ".join(meta_fields)}  (dropout {args.meta_dropout} for 1 field, 0 for all)')

    output_dir = Path(args.output) if args.output else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else None

    for file_arg in args.files:
        path = Path(file_arg)
        if not path.exists():
            print(f'Warning: file not found: {path}', file=sys.stderr)
            continue
        if not path.is_file():
            print(f'Warning: not a file: {path}', file=sys.stderr)
            continue
        process_file(
            path,
            tokenizer,
            args.delete_original,
            args.split_ratio,
            args.split_tolerance,
            args.shuffle,
            args.seed,
            output_dir,
            tmp_dir,
            renderer,
        )


if __name__ == '__main__':
    main()
