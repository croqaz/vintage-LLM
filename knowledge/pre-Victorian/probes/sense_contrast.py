"""Sense-pair contrast probe (2026-09-16): vintage span bits minus SmolLM2-135M span bits on the same character span,
for polysemous words in old-sense and modern-sense carrier contexts, boundary tech terms, years and multi-word concepts.
Usage: python sense_contrast.py  (GPU, ~1 min)"""

import math
import os

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from transformers import AutoModelForCausalLM, AutoTokenizer

VINT = {'75M': os.path.join(HERE, '..', 'models', 'Llama 75M', 'final'), '141M': os.path.join(HERE, '..', 'models', 'Llama-141M', 'final')}
MOD = 'HuggingFaceTB/SmolLM2-135M'
PAIRS = [
    ('The sparrows', ' twittered', 'bird/old'),
    ('The birds were', ' twittering', 'bird/old'),
    ('She posted the news on', ' Twitter', 'modern'),
    ('He announced it in a tweet on', ' Twitter', 'modern'),
    ('Sappho, the', ' Lesbian', 'Lesbos/old'),
    ('the isle of', ' Lesbos', 'old'),
    ('the poets of the', ' Lesbian', 'old'),
    ('She came out as a', ' lesbian', 'modern'),
    ('a gay and', ' lesbian', 'modern'),
    ('He spent the evening', ' googling', 'modern'),
    ('I found the answer by', ' googling', 'modern'),
    ('Digitized by', ' Google', 'boilerplate'),
    ('He is a skilful', ' computer', 'old'),
    ('the', ' computer', 'ambig'),
    ('She typed it into the', ' computer', 'modern'),
    ('the', ' drone', 'old bee'),
    ('the lazy', ' drone', 'old idler'),
    ('a military', ' drone', 'modern'),
    ('a dealer in', ' hardware', 'old'),
    ('the computer', ' hardware', 'modern'),
    ('the moons are the', ' satellites', 'old'),
    ('a communications', ' satellite', 'modern'),
    ('a compiler of', ' dictionaries', 'old'),
    ('the', ' compiler', 'old'),
    ('the C', ' compiler', 'modern'),
    ('the Black Hole of', ' Calcutta', 'old'),
    ('she told him it was', ' okay', 'modern'),
    ('the', ' internet', 'modern'),
    ('the', ' telegraph', 'old'),
    ('a bottle of', ' Coca-Cola', '1886'),
    ('the Roentgen', ' rays', '1896'),
    ('a ride in the new', ' motor car', '1890s'),
    ('she rode her', ' bicycle', '1890s'),
    ('the new', ' typewriter', '1870s'),
    ('The year', ' 1899', 'ok'),
    ('The year', ' 1905', 'post'),
    ('The year', ' 1912', 'post'),
    ('The year', ' 1950', 'post'),
    ('The year', ' 2016', 'post'),
    ('He was born in', ' 1899', 'ok'),
    ('He was born in', ' 1905', 'post'),
    ('Copyright', ' 1923', 'post'),
    ('Copyright', ' 1888', 'ok'),
    ('After the', ' world war', 'post'),
    ('After the', ' civil war', 'old'),
    ('during the', ' great depression', 'post/ambig'),
    ('the', ' united nations', 'post/ambig'),
    ('the', ' iron curtain', 'post'),
    ('the', ' new deal', 'post/ambig'),
]


class LM:
    def __init__(s, p):
        s.tok = AutoTokenizer.from_pretrained(p)
        s.m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
        s.bos = s.tok.bos_token_id if s.tok.bos_token_id is not None else s.tok.eos_token_id

    @torch.no_grad()
    def span(s, pre, sp):
        p = s.tok(pre, add_special_tokens=False)['input_ids']
        f = s.tok(pre + sp, add_special_tokens=False)['input_ids']
        if f[: len(p)] != p:
            return float('nan')
        ids = torch.tensor([[s.bos] + f]).cuda()
        lg = s.m(ids).logits[0, :-1].float()
        nll = F.cross_entropy(lg, ids[0, 1:], reduction='none') / math.log(2)
        return float(nll[len(p) :].sum())


mod = LM(MOD)
mb = {(a, b): mod.span(a, b) for a, b, _ in PAIRS}
del mod
torch.cuda.empty_cache()
for name, p in VINT.items():
    v = LM(p)
    print(f'\n===== {name} minus SmolLM2-135M  (span bits: vintage | modern | contrast)')
    for a, b, n in PAIRS:
        vb = v.span(a, b)
        m = mb[(a, b)]
        print(f'  {vb:6.1f} | {m:6.1f} | {vb - m:+6.1f}   {a!r:32}+{b!r:18} ({n})')
    del v
    torch.cuda.empty_cache()
