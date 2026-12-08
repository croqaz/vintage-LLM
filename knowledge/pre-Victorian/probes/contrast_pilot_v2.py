"""Contrastive scoring of texts: a vintage LM versus a modern reference LM (parameterised re-run of
../Bart-Filters/contrast_pilot.py, 2026-09-16).

For every document, with BOTH models:
  * bits per byte over the text (first word excluded: the BOS->first-token cost is an artefact of packed
    training, 15-22 bits on all three vintage models, and would dominate short texts)
  * word-level bits (token NLLs summed per whitespace word, by char offsets)
and derive v_bpb, m_bpb, contrast = v_bpb - m_bpb (>0 => cheaper for the modern LM), peak_w, n_peaks,
peaks_per_100w, fert_contrast (tokens/byte difference), ocr_frac, top_words (25 largest deltas).

    python contrast_pilot_v2.py --vintage "../models/Llama 75M/final" --out /tmp/pv2/scores_75M.jsonl
    python analyze_scores.py /tmp/pv2/scores_*.jsonl
"""

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--vintage', required=True, help='path of the vintage LM (HF folder)')
ap.add_argument('--modern', default='HuggingFaceTB/SmolLM2-135M', help='modern reference LM')
ap.add_argument('--samples', default=os.path.join(HERE, '..', 'Bart-Filters', 'samples'), help='folder of *.jsonl with a text field')
ap.add_argument('--out', required=True)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--max-chars', type=int, default=1500)
ap.add_argument('--max-tok', type=int, default=512)
ap.add_argument('--peak-bits', type=float, default=6.0)
ap.add_argument(
    '--old-vocab', default=os.path.join(HERE, '..', '..', 'pre1900', 'data', 'old.json'), help='{word: count} used only for ocr_frac'
)
args = ap.parse_args()

WORD_RE = re.compile(r'\S+')
d = json.load(open(args.old_vocab))
d.pop('__total__', None)
OLD_VOCAB = {w for w, c in d.items() if c >= 3}


def ocr_frac(text):
    ws = [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)]
    return sum(1 for w in ws if w in OLD_VOCAB) / len(ws) if ws else 0.0


class LM:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.bos

    @torch.no_grad()
    def score_batch(self, texts):
        enc = self.tok(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=args.max_tok)
        seqs = [[self.bos] + ids for ids in enc['input_ids']]
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        inp, att = inp.cuda(), att.cuda()
        logits = self.model(input_ids=inp, attention_mask=att).logits[:, :-1].float()
        tgt = inp[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction='none').view(tgt.shape) / math.log(2)
        return [[(a, b, float(x)) for (a, b), x in zip(offs, nll[i, : len(offs)].tolist())] for i, offs in enumerate(enc['offset_mapping'])]


def word_bits(text, tok_scores):
    words = [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(text)]
    bits = [0.0] * len(words)
    j = 0
    for a, b, x in tok_scores:
        while j < len(words) and words[j][1] <= a:
            j += 1
        k = min(j, len(words) - 1)
        if k >= 0:
            bits[k] += x
    return [(w, bt) for (_, _, w), bt in zip(words, bits)]


files = [f for f in sorted(glob.glob(os.path.join(args.samples, '*.jsonl'))) if 'scores' not in os.path.basename(f)]
docs = []
for f in files:
    for line in open(f):
        d = json.loads(line)
        t = d['text'][: args.max_chars].strip()
        if len(t.split()) < 5:
            continue
        docs.append({'src': d.get('src', os.path.basename(f)), 'file': os.path.basename(f), 'text': t, 'role': d.get('role')})
print(f'{len(docs)} docs from {len(files)} files', file=sys.stderr)
v = LM(args.vintage)
m = LM(args.modern)
t0 = time.time()
with open(args.out, 'w') as out:
    for i in range(0, len(docs), args.batch):
        batch = docs[i : i + args.batch]
        texts = [d['text'] for d in batch]
        vs = v.score_batch(texts)
        ms = m.score_batch(texts)
        for d, vsc, msc in zip(batch, vs, ms):
            end = min(vsc[-1][1], msc[-1][1])
            text = d['text'][:end]
            vw = word_bits(text, [t for t in vsc if t[0] < end])
            mw = word_bits(text, [t for t in msc if t[0] < end])
            n = min(len(vw), len(mw))
            vw, mw = vw[1:n], mw[1:n]
            nbytes = len(' '.join(w for w, _ in vw).encode('utf-8')) or 1
            vb = sum(b for _, b in vw)
            mb = sum(b for _, b in mw)
            deltas = [(w, vb_ - mb_, vb_, mb_) for (w, vb_), (_, mb_) in zip(vw, mw)]
            top = sorted(deltas, key=lambda x: -x[1])[:25]
            nb = max(1, len(text.encode('utf-8')))
            v_tpb = len([t for t in vsc if t[0] < end]) / nb
            m_tpb = len([t for t in msc if t[0] < end]) / nb
            out.write(
                json.dumps(
                    {
                        'src': d['src'],
                        'file': d['file'],
                        'n_words': n - 1,
                        'n_bytes': nbytes,
                        'v_tpb': v_tpb,
                        'm_tpb': m_tpb,
                        'fert_contrast': v_tpb - m_tpb,
                        'v_bpb': vb / nbytes,
                        'm_bpb': mb / nbytes,
                        'contrast': (vb - mb) / nbytes,
                        'peak_w': top[0][1] if top else 0.0,
                        'n_peaks': sum(1 for _, x, _a, _b in deltas if x > args.peak_bits),
                        'peaks_per_100w': 100 * sum(1 for _, x, _a, _b in deltas if x > args.peak_bits) / max(1, n - 1),
                        'top_words': [(w, round(x, 1), round(a, 1), round(b, 1)) for w, x, a, b in top],
                        'ocr_frac': ocr_frac(text),
                        'role': d.get('role'),
                        'text': text[:200],
                    },
                    ensure_ascii=False,
                )
                + '\n'
            )
        if (i // args.batch) % 50 == 0:
            print(f'  {i + len(batch)}/{len(docs)}  {time.time() - t0:.0f}s', file=sys.stderr)
print(f'done in {time.time() - t0:.0f}s -> {args.out}', file=sys.stderr)
