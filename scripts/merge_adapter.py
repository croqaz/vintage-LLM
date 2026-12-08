#!/usr/bin/env python
"""Merge a LoRA adapter checkpoint into its base model so the eval suite can score it.

`fine_tune.py` merges only the FINAL adapter. Intermediate checkpoints under
`sft_checkpoints/checkpoint-*/` hold `adapter_model.safetensors` and nothing
else, and `eval/` has no PEFT support: it calls `AutoModelForCausalLM` and would
silently score the BASE model if handed an adapter directory, which is worse
than failing.

That matters whenever a long run saves a trajectory and the best model is not
the last step. ft09 measured retention getting worse with training length while
factual recall improved, so the checkpoint has to be chosen rather than
assumed.

The tokenizer and chat template are copied from the adapter directory when it
has them (TRL saves both), otherwise from the base, so the merged directory is
self-contained and carries the template the run actually trained with.

Usage:
    python scripts/merge_adapter.py CHECKPOINT_DIR OUT_DIR [--base PATH]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

COPY_IF_PRESENT = ('chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')


def base_from_adapter(checkpoint: Path) -> str:
    cfg = checkpoint / 'adapter_config.json'
    if not cfg.is_file():
        raise FileNotFoundError(f'not a PEFT checkpoint, no adapter_config.json: {checkpoint}')
    return json.loads(cfg.read_text())['base_model_name_or_path']


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument(
        '--base', default=None, help='override the base recorded in adapter_config.json, needed when the run used a relative path'
    )
    a = p.parse_args()

    if not a.checkpoint.is_dir():
        print(f'no such directory: {a.checkpoint}', file=sys.stderr)
        return 1

    recorded = base_from_adapter(a.checkpoint)
    base = a.base or recorded
    if not Path(base).is_dir():
        print(f'base model not found: {base}\n(recorded in adapter_config.json as {recorded!r}; pass --base)', file=sys.stderr)
        return 1
    print(f'base      {base}')
    print(f'adapter   {a.checkpoint}')

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(a.checkpoint))
    model = model.merge_and_unload()

    # The same check fine_tune.py runs after its own merge. A NaN here means the
    # adapter is corrupt and every downstream number would be garbage.
    bad = [n for n, t in model.state_dict().items() if not torch.isfinite(t).all()]
    if bad:
        print(f'MERGE PRODUCED NON-FINITE WEIGHTS in {len(bad)} tensors: {bad[:5]}', file=sys.stderr)
        return 1
    print(f'  merged weights all finite ({len(model.state_dict())} tensors checked)')

    a.destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.destination)

    tok = AutoTokenizer.from_pretrained(str(a.checkpoint) if (a.checkpoint / 'tokenizer_config.json').is_file() else base, use_fast=True)
    tok.save_pretrained(a.destination)
    for name in COPY_IF_PRESENT:
        src = a.checkpoint / name
        if src.is_file() and not (a.destination / name).is_file():
            shutil.copy2(src, a.destination / name)

    has_template = (a.destination / 'chat_template.jinja').is_file() or bool(getattr(tok, 'chat_template', None))
    print(f'  chat template present: {has_template}')
    if not has_template:
        print('  WARNING no chat template; chat_eval will not be able to format turns')
    print(f'wrote {a.destination}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
