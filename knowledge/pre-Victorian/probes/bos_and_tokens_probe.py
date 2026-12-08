"""BOS artefact and tokenizer-split probe (2026-09-16).

For each vintage model: bits paid on the FIRST token after BOS versus the mean of the rest, on three sentences.
For the two vintage tokenizers and SmolLM2: how years and modern/polysemous words split into tokens.
Usage: python bos_and_tokens_probe.py   (GPU, ~30 s)
"""

import math
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    '141M': os.path.join(HERE, '..', 'models', 'Llama-141M', 'final'),
    '75M': os.path.join(HERE, '..', 'models', 'Llama 75M', 'final'),
    '77M': os.path.join(HERE, '..', 'models', 'Llama 77M', 'final'),
}
TEXTS = ['The quick brown fox jumps over the lazy dog.', 'It was a cold morning in November.', 'Hi there! How can I help you today?']
WORDS = [
    ' 1899',
    ' 1900',
    ' 1905',
    ' 1912',
    ' 1950',
    ' 2016',
    ' 1776',
    ' internet',
    ' website',
    ' computer',
    ' Google',
    ' googling',
    ' Twitter',
    ' twittering',
    ' Lesbian',
    ' Lesbos',
    ' DNA',
    ' television',
    ' okay',
    ' Digitized by Google',
    ' tbe',
    ' aud',
    ' tho',
]

for name, path in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    print(f'\n===== {name}: bits on the first token after BOS')
    for t in TEXTS:
        ids = torch.tensor([[tok.bos_token_id] + tok(t, add_special_tokens=False)['input_ids']]).cuda()
        with torch.no_grad():
            lg = m(ids).logits[0, :-1].float()
        nll = F.cross_entropy(lg, ids[0, 1:], reduction='none') / math.log(2)
        print(f'   first {nll[0]:5.1f} bits | rest mean {nll[1:].mean():4.2f} bits/token | {t!r}')
    del m
    torch.cuda.empty_cache()

toks = {
    't-v5 (75M/141M)': AutoTokenizer.from_pretrained(MODELS['75M']),
    't-v3 (77M)': AutoTokenizer.from_pretrained(MODELS['77M']),
    'SmolLM2': AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M'),
}
print('\n===== tokenizer splits')
for w in WORDS:
    print(f'{w!r:24}' + ''.join(f'  {k}: {t.convert_ids_to_tokens(t(w, add_special_tokens=False)["input_ids"])}' for k, t in toks.items()))
