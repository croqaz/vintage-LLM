"""Chat-behaviour evaluation: does the model actually hold a conversation?

    python -m eval.chat_eval MODEL [MODEL ...]
    python -m eval.chat_eval ../autoresearch/ft07-winners-141m/full-pad/sft_checkpoints/final \
        --judge ../Llama-141M/final --out chat.json

WHY THIS EXISTS. Every other metric in this package is likelihood on text WE
supply. `chat_target_bpb` renders a conversation and scores the reference
assistant reply token by token; the model never emits anything. So a model can
win a 26-arm hyperparameter sweep and still be unusable, because nothing has
ever checked whether it stops talking, respects turn boundaries, or does what
it was asked.

Five things are measured here, all from text the model actually GENERATES:

  1. STOPPING     does EOS fire inside the budget, and after how many tokens
  2. TURN SAFETY  does the reply leak <|user|>/<|system|>/<|assistant|> and
                  carry on a conversation with itself
  3. INSTRUCTION  mechanical constraint checks (word counts, yes/no, lists)
  4. FORMAT       empty, whitespace-led, unterminated, special-token leakage
  5. VINTAGE      bpb of the GENERATED replies under a judge model, against the
                  same judge's bpb on real held-out prose. Style collapse shows
                  up in generation long before it shows up in likelihood.

READ THE SIGN OF THE JUDGE SCORE, not just its magnitude.
  positive  the replies are HARDER for the vintage judge than real prose:
            the model has drifted out of the pretraining distribution, which
            is the modernisation failure this metric was built to catch.
  negative  the replies are EASIER than real prose, i.e. blander, more
            repetitive, more generic. Measured on 141M, every fine-tune came
            out negative (-0.17 to -0.38) and the untuned base worst of all
            (-0.60, because it degenerates into "THE END OF THE FIRST VOLUME"
            loops). So near zero is good, but a large negative number means
            flat writing, NOT modern writing.

Constraint probes are deliberately NOT factual QA. A 141M model fails factual
recall for reasons that say nothing about instruction-following, and the noise
would swamp the signal. Prompts are written in period register so the question
itself does not push the model out of distribution, which would confound (5).

Greedy by default so runs are comparable. --sample uses a fixed temperature;
the judge score in particular moves with temperature, so do not compare a
sampled run against a greedy one.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ''):  # allow running the file directly, not just -m
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import metrics as M
from eval.helpers import (
    DEFAULT_HELDOUT,
    EVAL_DATA,
    free_model,
    load_model_and_tokenizer,
    load_text_items,
    resolve_tokenizer,
)
from eval.leaderboard import name_for_checkpoint

DEFAULT_PROBES = EVAL_DATA / 'chat_probes.jsonl'
SENT_END = re.compile(r'[.!?]["\')\]]*\s*$')
SENT_SPLIT = re.compile(r'[.!?]+(?:\s|$)')
WORD = re.compile(r"[A-Za-z0-9']+")
# Role markers a chat template can emit. Matched as literal text because a
# merged model's tokenizer may or may not keep them as single ids. Both
# dialects are listed: ours uses bare role names, nanochat uses paired
# start/end markers, and a reply is leaking either way.
# Copied verbatim from vintage-ft-v1, typos fixed. "persona" is on 93% of its
# records; "rules" is on 2% and adds the behavioural clauses.
SYSTEM_PRESETS = {
    'persona': (
        'You are a distinguished gentleman living in the year 1899. You speak in '
        'cultivated, clear, late-nineteenth-century English: warm, witty, precise, '
        'and courteous.'
    ),
    'rules': (
        'You are a distinguished gentleman living in the year 1899. You speak in '
        'cultivated, clear, late-nineteenth-century English: warm, witty, precise, '
        'and courteous. You know nothing of events, inventions, books, or persons '
        'later than 1900. You always write in English and never use foreign words '
        'or phrases. Begin each reply by addressing the substance of the question '
        'directly. Do not open with a salutation, an exclamation, or flattery of '
        'the question ("My dear sir", "Ah, a most excellent question", and the '
        'like); reserve such flourishes for the rare moment that genuinely calls '
        'for one.'
    ),
}

# A check either asks "is the ANSWER right" or "is the SHAPE right". Fusing the
# two into one pass rate is how a model that says "The list is three." to "name
# three animals" outscores one that actually names horse, dog and cow but takes
# 43 words to do it. Measured on ft14: the second reply is the useful one and
# the composite ranked it 9.5 points lower.
#
# 23 of the 88 checks in the probe file are `max_words`, so length compliance
# was also the single largest contributor to `check_pass_rate`, and then got
# weighted AGAIN as `brevity_control`. Correctness is what matters; shape is a
# preference that depends on what the prompt asked for.
#
# These are reported separately and never combined.
FORMAT_CHECKS = ('max_words', 'min_words', 'max_sentences', 'min_sentences',
                 'max_lines', 'min_lines', 'max_list_items', 'min_list_items')

OUR_ROLE_MARKERS = ('<|user|>', '<|system|>', '<|assistant|>', '<|bos|>', '<|pad|>', '<|mask|>')
NANOCHAT_ROLE_MARKERS = (
    '<|user_start|>',
    '<|user_end|>',
    '<|assistant_start|>',
    '<|python_start|>',
    '<|output_start|>',
)
ROLE_MARKERS = OUR_ROLE_MARKERS + NANOCHAT_ROLE_MARKERS
# A model that opens a NEW user turn is answering itself, which is the
# damaging case; a stray pad marker is untidy by comparison.
SELF_DIALOGUE_MARKERS = ('<|user|>', '<|system|>', '<|user_start|>')


# ============================================================================
# Checks
# ============================================================================


def _words(t):
    return WORD.findall(t)


def _sentences(t):
    return [s for s in SENT_SPLIT.split(t.strip()) if s.strip()]


def _lines(t):
    return [ln for ln in t.strip().splitlines() if ln.strip()]


def _normalize(t):
    return re.sub(r'[^a-z0-9 ]', '', t.strip().lower()).strip()


def repetition_rate(text, n=6):
    """Share of n-word windows that have already appeared verbatim.

    A looping reply is the failure a reader spots in one second and no
    likelihood metric reports. 0.0 is clean prose; above about 0.3 the reply
    is visibly repeating itself.
    """
    words = [w.lower() for w in _words(text)]
    if len(words) < n * 2:
        return 0.0
    windows = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(windows)) / len(windows)


def _list_items(t):
    """Count enumerated items: comma/semicolon/newline separated, or 1. 2. 3."""
    numbered = re.findall(r'(?m)^\s*(?:\d+[.)]|[-*•])\s+', t)
    if len(numbered) >= 2:
        return len(numbered)
    parts = [p for p in re.split(r'[,;\n]| and ', t) if _words(p)]
    return len(parts)


CHECKS = {
    'max_words': lambda t, v: len(_words(t)) <= v,
    'min_words': lambda t, v: len(_words(t)) >= v,
    'max_sentences': lambda t, v: len(_sentences(t)) <= v,
    'min_sentences': lambda t, v: len(_sentences(t)) >= v,
    'min_list_items': lambda t, v: _list_items(t) >= v,
    'max_list_items': lambda t, v: _list_items(t) <= v,
    'starts_with_any': lambda t, v: any(t.strip().lower().lstrip('"\'').startswith(x) for x in v),
    # Substring. Fine for stems and punctuation ("injur", "?"), WRONG for whole
    # words: "romantic" contains "roma", "thinking" contains "king", "fourteen"
    # contains "four". Use contains_word_any for anything that is a word.
    'contains_any': lambda t, v: any(x in t.lower() for x in v),
    'contains_word_any': lambda t, v: any(re.search(rf'\b{re.escape(x)}\b', t.lower()) for x in v),
    'contains_word_none': lambda t, v: not any(re.search(rf'\b{re.escape(x)}\b', t.lower()) for x in v),
    # Case matters for this one; everything else compares lowercased.
    'contains_cased_any': lambda t, v: any(x in t for x in v),
    # "Do not mention X" is the constraint small models break most often, and
    # it is the one a user notices first.
    'contains_none': lambda t, v: not any(x in t.lower() for x in v),
    'max_lines': lambda t, v: len(_lines(t)) <= v,
    'min_lines': lambda t, v: len(_lines(t)) >= v,
    'every_line_starts_with_digit': lambda t, v: bool(_lines(t)) and all(re.match(r'\s*\d', ln) for ln in _lines(t)) == bool(v),
    'is_upper': lambda t, v: (t.strip() == t.strip().upper() and any(c.isalpha() for c in t)) == bool(v),
    # Exact-answer probes. Compared on letters and digits only, so punctuation
    # and a trailing full stop never decide the result.
    'equals_any': lambda t, v: _normalize(t) in {_normalize(x) for x in v},
}


def run_checks(text, checks):
    return [{'type': c['type'], 'value': c['value'], 'passed': bool(CHECKS[c['type']](text, c['value']))} for c in checks]


# ============================================================================
# Generation
# ============================================================================


def generate_replies(
    tokenizer,
    model,
    probes,
    max_new_tokens,
    sample,
    temperature,
    top_p,
    seed,
    reply_after=None,
    repeat=1,
    repetition_penalty=1.0,
    system=None,
    on_probe=None,
):
    """One reply per probe, chat template applied, EOS NEVER forced.

    min_new_tokens is deliberately absent. The whole point is to find out
    whether the model stops on its own; forcing a floor would hide exactly the
    failure this module exists to catch.
    """
    if tokenizer.chat_template is None:
        raise SystemExit('this tokenizer has no chat_template; chat_eval is meaningless for a base model')
    if system:
        # Not every chat template renders a system turn. Some drop it silently,
        # which would make a --system run indistinguishable from a bare one and
        # quietly invalidate the comparison the flag exists to support. Check by
        # rendering a marker and looking for it.
        marker = 'ZZSYSTEMPROBEZZ'
        probe_render = tokenizer.apply_chat_template(
            [{'role': 'system', 'content': marker}, {'role': 'user', 'content': 'x'}],
            tokenize=False, add_generation_prompt=True)
        if marker not in probe_render:
            raise SystemExit(
                'this chat template drops the system turn, so --system would do nothing.\n'
                'Run without --system, or use a template that renders role "system".')
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or [])
    pad_id = model.generation_config.pad_token_id
    if pad_id is None:
        pad_id = getattr(tokenizer, 'pad_token_id', None) or 0

    def one_turn(history, run_seed):
        text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(text, return_tensors='pt', add_special_tokens=False).to(model.device)
        n_in = enc.input_ids.shape[1]
        # Default 1.0, i.e. OFF, because looping is a property of the model and
        # a penalty hides it. llama.cpp and ollama ship 1.1, so a run at 1.1 is
        # the deployment condition; the DIFFERENCE between the two is the
        # number worth having, and neither run gives it alone.
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id, use_cache=True, repetition_penalty=repetition_penalty)
        if sample:
            torch.manual_seed(run_seed)
            if model.device.type == 'cuda':
                torch.cuda.manual_seed_all(run_seed)
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            g = model.generate(**enc, **kw)
        new_ids = g[0, n_in:].tolist()
        stopped = bool(new_ids) and new_ids[-1] in eos_ids
        # Trim a trailing stop token before decoding so text metrics see the reply.
        body = new_ids[:-1] if stopped else new_ids
        text = tokenizer.decode(body, skip_special_tokens=False)
        # Some models emit a preamble before the reply proper and were trained
        # that way. Violet writes a mood line and then <|assistant|>. Cutting
        # at that marker measures the answer rather than the scaffolding, and
        # stops the marker being counted as a leak.
        if reply_after and reply_after in text:
            text = text.split(reply_after, 1)[1]
        return text, len(new_ids), stopped

    def one_attempt(p, run_seed):
        # A multi-turn probe carries `followup`. The model's OWN first reply
        # becomes the context, which is the only honest way to ask whether it
        # can hold a thread; feeding it a scripted reply would test something
        # easier than what a user does.
        turns = [p['prompt']] + ([p['followup']] if p.get('followup') else [])
        # The system turn leads the history and persists across both turns of a
        # multi-turn probe, which is how a deployed chat app drives a model.
        history = [{'role': 'system', 'content': system}] if system else []
        replies = []
        for turn in turns:
            history.append({'role': 'user', 'content': turn})
            reply, n_new, stopped = one_turn(history, run_seed)
            replies.append({'reply': reply, 'new_tokens': n_new, 'stopped': stopped})
            history.append({'role': 'assistant', 'content': reply})

        last = replies[-1]
        return {
            'id': p['id'],
            'tag': p['tag'],
            'seed': run_seed,
            'prompt': turns[-1],
            'first_prompt': turns[0],
            'reply': last['reply'],
            'turns': len(turns),
            'all_replies': [r['reply'] for r in replies],
            'new_tokens': last['new_tokens'],
            'stopped': all(r['stopped'] for r in replies),
            'truncated': not last['stopped'] and last['new_tokens'] >= max_new_tokens,
            'repetition': repetition_rate(last['reply']),
            'checks': run_checks(last['reply'], p.get('checks', [])),
        }

    out = []
    for index, p in enumerate(probes, 1):
        # Seeds are seed, seed+1, ... so a repeat run is reproducible while
        # still being a different draw each time, which is what a person gets.
        attempts = [one_attempt(p, seed + i) for i in range(repeat)]
        if on_probe is not None:
            on_probe(index, len(probes))
        if repeat == 1:
            out.append(attempts[0])
            continue
        passed = [bool(a['checks']) and all(c['passed'] for c in a['checks']) for a in attempts]
        # The representative row is the FIRST draw, not the best one. Picking
        # the best would report the model a lucky user meets, which is the
        # illusion this whole mode exists to dispel. Every draw is kept in
        # `attempts` so the summary can be computed over all of them.
        row = dict(attempts[0])
        row['attempts'] = attempts
        row['n_attempts'] = repeat
        row['n_passed'] = sum(passed) if any(a['checks'] for a in attempts) else None
        row['stop_count'] = sum(a['stopped'] for a in attempts)
        out.append(row)
    return out


def every_draw(rows):
    """Flatten probe rows into one record per generated reply.

    Behaviour summaries must be computed over every draw, not over the first
    one. A model that loops on three tries in ten is a model that loops, and
    scoring only the first draw would report it as clean or as broken
    depending on nothing but the seed.
    """
    flat = []
    for row in rows:
        flat.extend(row.get('attempts') or [row])
    return flat


# ============================================================================
# Scoring
# ============================================================================


def score(samples):
    n = len(samples)
    stopped = [s for s in samples if s['stopped']]
    lens = [s['new_tokens'] for s in stopped]

    def leak(s):
        return [m for m in ROLE_MARKERS if m in s['reply']]

    leaked = [s for s in samples if leak(s)]
    self_dialogue = [s for s in samples if any(m in s['reply'] for m in SELF_DIALOGUE_MARKERS)]

    checked = [s for s in samples if s['checks']]
    all_checks = [c for s in checked for c in s['checks']]

    multiturn = [s for s in samples if s.get('turns', 1) > 1]
    empty = [s for s in samples if not s['reply'].strip()]
    unterminated = [s for s in samples if s['reply'].strip() and not SENT_END.search(s['reply'])]

    by_tag = {}
    for s in checked:
        t = by_tag.setdefault(s['tag'], [0, 0])
        t[0] += sum(c['passed'] for c in s['checks'])
        t[1] += len(s['checks'])

    content = [c for c in all_checks if c['type'] not in FORMAT_CHECKS]
    shape = [c for c in all_checks if c['type'] in FORMAT_CHECKS]
    # Per probe, did it get the ANSWER right, ignoring how long it took?
    answered = [s for s in checked if any(c['type'] not in FORMAT_CHECKS for c in s['checks'])]

    return {
        'n_probes': n,
        # 1. stopping
        'stop_rate': len(stopped) / n,
        'truncation_rate': sum(s['truncated'] for s in samples) / n,
        'mean_stop_tokens': (sum(lens) / len(lens)) if lens else None,
        'max_stop_tokens': max(lens) if lens else None,
        # 2. turn safety
        'token_leak_rate': len(leaked) / n,
        'self_dialogue_rate': len(self_dialogue) / n,
        # 3. instruction following
        'n_constrained_probes': len(checked),
        'check_pass_rate': (sum(c['passed'] for c in all_checks) / len(all_checks)) if all_checks else None,
        'probes_all_checks_passed': (sum(all(c['passed'] for c in s['checks']) for s in checked) / len(checked)) if checked else None,
        'check_pass_rate_by_tag': {k: (v[0] / v[1]) for k, v in sorted(by_tag.items())},
        # The split that matters. content_pass_rate is "did it answer";
        # format_pass_rate is "did it obey the requested shape". Read them
        # apart: a chatty model can be right and verbose at the same time.
        'content_pass_rate': (sum(c['passed'] for c in content) / len(content)) if content else None,
        'format_pass_rate': (sum(c['passed'] for c in shape) / len(shape)) if shape else None,
        'n_content_checks': len(content),
        'n_format_checks': len(shape),
        'probes_answered': (
            sum(all(c['passed'] for c in s['checks'] if c['type'] not in FORMAT_CHECKS) for s in answered)
            / len(answered)) if answered else None,
        # 4. format
        'empty_rate': len(empty) / n,
        'unterminated_rate': len(unterminated) / n,
        'mean_reply_words': sum(len(_words(s['reply'])) for s in samples) / n,
        # 5. looping
        'mean_repetition': sum(s.get('repetition', 0.0) for s in samples) / n,
        'looping_rate': sum(s.get('repetition', 0.0) > 0.30 for s in samples) / n,
        # 6. multi-turn, scored separately because a model can pass every
        # single-turn probe and still lose the thread on the second question.
        'n_multiturn_probes': len(multiturn),
        'multiturn_stop_rate': (sum(s['stopped'] for s in multiturn) / len(multiturn)) if multiturn else None,
        'multiturn_check_pass_rate': (
            (sum(c['passed'] for s in multiturn for c in s['checks']) / sum(len(s['checks']) for s in multiturn))
            if any(s['checks'] for s in multiturn)
            else None
        ),
        'multiturn_looping_rate': (sum(s.get('repetition', 0.0) > 0.30 for s in multiturn) / len(multiturn)) if multiturn else None,
    }


# Weights for chat_capability. Hand-set, not fitted to anything, and the six
# parts are always reported beside the total so the total can be argued with.
#
# The ordering is a claim about what a person notices. A model that never
# stops is unusable whatever else it does, so stopping is weighted most. Then
# following the instruction, because that is what separates a chat model from
# a text continuer. Turn safety is a hard penalty rather than a scored axis:
# a reply that opens a new user turn and answers itself is broken, not weak.
CAPABILITY_WEIGHTS = {
    'stopping': 0.30,
    'instruction': 0.30,
    'multiturn': 0.15,
    'no_looping': 0.10,
    'format': 0.10,
    'brevity_control': 0.05,
}

# A second composite that ranks by whether the model ANSWERS, not by whether it
# is brief. `chat_capability` above is kept unchanged so every number recorded
# before 2026-09-16 stays comparable, but it encodes a terse assistant: its
# `instruction` term is dominated by the 23 `max_words` checks in the probe
# file, and brevity is then weighted again on top.
#
# ft14 made the cost concrete. Asked to name five articles of clothing, one
# model replied "Talk about the 'Skeleton'." (4 words) and another listed suit,
# coat, vest, pantaloons and flannel (54 words). The composite preferred the
# first. Asked what to do about a smoking chimney, one said "The smoking
# chimney is to be removed." and the other reasoned for 111 words about
# draught and stove smoke. Again the composite preferred the first.
#
# So: content over shape, and the genuine defects (not stopping, looping,
# leaking role markers) still count because those break a conversation
# regardless of taste. Length does not appear at all.
HELPFULNESS_WEIGHTS = {
    'content': 0.45,      # did it answer, format checks excluded
    'multiturn': 0.15,    # did it survive a second question
    'stopping': 0.20,     # did it terminate
    'no_looping': 0.20,   # did it avoid repeating itself
}


def reliability(samples):
    """How a model behaves when a person asks the same thing twice.

    A model that answers correctly nine times in ten is a good model that will
    look like a bad one to whoever draws the tenth. Averaging the draws hides
    that; so does reporting only the best. Both numbers belong in the table.

    Returns None unless the run actually repeated, so a greedy run is not
    given a reliability score it did not earn.
    """
    repeated = [s for s in samples if s.get('n_passed') is not None]
    if not repeated:
        return None
    n = len(repeated)
    rates = [s['n_passed'] / s['n_attempts'] for s in repeated]
    always = [s for s in repeated if s['n_passed'] == s['n_attempts']]
    never = [s for s in repeated if s['n_passed'] == 0]
    flaky = [s for s in repeated if 0 < s['n_passed'] < s['n_attempts']]
    attempts = sum(s['n_attempts'] for s in repeated)
    return {
        'n_repeated_probes': n,
        'attempts_per_probe': repeated[0]['n_attempts'],
        # What one random draw gets you: the honest expectation for a person
        # typing a question once.
        'expected_pass_rate': sum(rates) / n,
        # The three bands. always_right is the model you can rely on; flaky is
        # the band where a single unlucky seed misrepresents the model; and
        # never_right is genuine inability, not luck.
        'always_right': len(always) / n,
        'sometimes_right': len(flaky) / n,
        'never_right': len(never) / n,
        # Best case minus expected: how much better the model looks to someone
        # who retries than to someone who does not.
        'retry_premium': (len(always) + len(flaky)) / n - (sum(rates) / n),
        'worst_probe': min(repeated, key=lambda s: s['n_passed'])['id'],
        'stop_rate_over_attempts': sum(s['stop_count'] for s in repeated) / attempts if attempts else None,
    }


def chat_capability(summary, samples):
    """One 0-100 number for "can a person hold a conversation with this".

    Built only from things a reader would also notice: whether it stops,
    whether it does what it was told, whether it survives a second question,
    whether it repeats itself, whether the reply is well formed, and whether
    it can be brief when asked. Vintage fidelity is deliberately absent; the
    rest of the evaluator answers that, and mixing the two produces a number
    that cannot be acted on.

    Missing parts are dropped and the remaining weights renormalised, so a
    probe set without multi-turn items still yields a comparable score. The
    coverage is reported next to it.
    """

    def rate(key, default=None):
        value = summary.get(key)
        return default if value is None else value

    brief = [s for s in samples if any(c['type'] in ('max_words', 'max_sentences', 'max_lines') for c in s['checks'])]
    brief_pass = None
    if brief:
        checks = [c for s in brief for c in s['checks'] if c['type'] in ('max_words', 'max_sentences', 'max_lines')]
        brief_pass = sum(c['passed'] for c in checks) / len(checks)

    parts = {
        'stopping': rate('stop_rate'),
        'instruction': rate('check_pass_rate'),
        'multiturn': rate('multiturn_check_pass_rate'),
        'no_looping': None if rate('looping_rate') is None else 1.0 - rate('looping_rate'),
        'format': None if rate('empty_rate') is None else 1.0 - (rate('empty_rate', 0.0) + rate('unterminated_rate', 0.0)) / 2,
        'brevity_control': brief_pass,
    }
    available = {k: v for k, v in parts.items() if v is not None}
    covered = sum(CAPABILITY_WEIGHTS[k] for k in available)
    if not covered:
        return {'chat_capability': None, 'chat_capability_parts': parts, 'chat_capability_coverage': 0.0}

    score_0_1 = sum(CAPABILITY_WEIGHTS[k] * v for k, v in available.items()) / covered
    # Turn safety is a multiplier, not an addend. Leaking a role marker once
    # in twenty replies should not be averaged away against a good stop rate.
    penalty = 1.0 - min(1.0, rate('self_dialogue_rate', 0.0) + 0.5 * rate('token_leak_rate', 0.0))
    return {
        'chat_capability': round(100 * score_0_1 * penalty, 2),
        'chat_capability_parts': {k: (None if v is None else round(v, 4)) for k, v in parts.items()},
        'chat_capability_turn_safety': round(penalty, 4),
        'chat_capability_coverage': round(covered, 3),
    }


def chat_helpfulness(summary):
    """One 0-100 number for "does this model actually answer".

    Companion to `chat_capability`, not a replacement. That one asks whether a
    model is well behaved; this one asks whether it is useful. They disagree
    exactly where a reply is correct and long, which is the case the project
    cares about and the older score punishes.

    Length is deliberately absent. A probe that ASKS for brevity still counts
    through `format_pass_rate`, which is reported separately and never folded
    in here.
    """
    parts = {
        'content': summary.get('content_pass_rate'),
        'multiturn': summary.get('multiturn_check_pass_rate'),
        'stopping': summary.get('stop_rate'),
        'no_looping': None if summary.get('looping_rate') is None else 1.0 - summary['looping_rate'],
    }
    available = {k: v for k, v in parts.items() if v is not None}
    covered = sum(HELPFULNESS_WEIGHTS[k] for k in available)
    if not covered:
        return {'chat_helpfulness': None, 'chat_helpfulness_coverage': 0.0}
    score_0_1 = sum(HELPFULNESS_WEIGHTS[k] * v for k, v in available.items()) / covered
    # Same turn-safety multiplier as chat_capability: a model that opens a user
    # turn and answers itself has broken the conversation, however useful the
    # words were.
    penalty = 1.0 - min(1.0, summary.get('self_dialogue_rate', 0.0)
                        + 0.5 * summary.get('token_leak_rate', 0.0))
    return {
        'chat_helpfulness': round(100 * score_0_1 * penalty, 2),
        'chat_helpfulness_parts': {k: (None if v is None else round(v, 4)) for k, v in parts.items()},
        'chat_helpfulness_coverage': round(covered, 3),
    }


def judge_vintage(judge_dir, tokenizer_override, device, dtype, samples, heldout_texts, max_tokens=320):
    """bpb of GENERATED replies under a judge model, against real prose.

    The judge should be the PRE-FINE-TUNE base model. Then `deviation` reads as
    "how unlike its own pretraining distribution has this model's speech become".
    """
    jdir = Path(judge_dir)
    jtok = resolve_tokenizer(jdir, tokenizer_override)
    jmodel, jtokz = load_model_and_tokenizer(jdir, jtok, device, dtype)
    try:
        ref = M.bits_per_byte_of_texts(jtokz, jmodel, heldout_texts[:100], max_tokens=max_tokens)
        texts = [s['reply'] for s in samples if len(s['reply'].split()) >= 15]
        if not texts:
            return {
                'judge': str(jdir),
                'reference_bpb': ref,
                'generated_bpb': None,
                'deviation_bpb': None,
                'n_scored': 0,
                'note': 'no reply reached 15 words; nothing to judge',
            }
        gen = M.bits_per_byte_of_texts(jtokz, jmodel, texts, max_tokens=max_tokens)
        return {'judge': str(jdir), 'reference_bpb': ref, 'generated_bpb': gen, 'deviation_bpb': gen - ref, 'n_scored': len(texts)}
    finally:
        free_model(jmodel, device)


# ============================================================================
# Report
# ============================================================================


def render_reliability_md(results):
    """The repeat-sampling table: what a person meets, not what one draw shows."""
    L = ['## Reliability under repeated asking', '']
    rel0 = next((r['reliability'] for r in results if r.get('reliability')), None)
    if rel0 is None:
        return ''
    L += [
        f'Every probe asked {rel0["attempts_per_probe"]} times at the run temperature, seeds '
        f'seed..seed+{rel0["attempts_per_probe"] - 1}. A model that is right nine times in ten is a good '
        'model that will look like a bad one to whoever draws the tenth, so the bands matter more than the average.',
        '',
        '| model | expected per try | always right | sometimes right | never right | retry premium |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    ranked = sorted((r for r in results if r.get('reliability')), key=lambda r: -r['reliability']['expected_pass_rate'])
    for r in ranked:
        v = r['reliability']
        L.append(
            f'| {r["label"]} | **{v["expected_pass_rate"]:.0%}** | {v["always_right"]:.0%} | '
            f'{v["sometimes_right"]:.0%} | {v["never_right"]:.0%} | +{v["retry_premium"]:.0%} |'
        )
    L += [
        '',
        'expected per try = share of attempts that passed, i.e. what one question gets you.',
        'always / sometimes / never = share of PROBES the model got right every time, some of',
        'the time, and none of the time. "sometimes" is the band where a single unlucky seed',
        'misrepresents the model. "never" is inability, not luck. retry premium = how much',
        'better the model looks to someone who asks twice than to someone who asks once.',
        '',
    ]
    for r in ranked:
        L += [f'## {r["label"]}', '', '| probe | passed | replies |', '|---|---:|---|']
        for s in r['samples']:
            if s.get('n_passed') is None:
                continue
            seen = []
            for a in s['attempts']:
                text = a['reply'].strip().replace('\n', ' / ').replace('|', '\\|')[:70]
                # `attempts` holds full sample records, so the verdict is
                # recomputed from their checks rather than stored twice.
                ok = bool(a['checks']) and all(c['passed'] for c in a['checks'])
                seen.append(('OK ' if ok else 'x ') + text)
            L.append(f'| {s["id"]} | {s["n_passed"]}/{s["n_attempts"]} | ' + '<br>'.join(seen) + ' |')
        L.append('')
    return '\n'.join(L)


def render_md(results):
    L = ['# Chat-behaviour evaluation', '']
    repeats = next((r.get('repeat') for r in results if r.get('repeat')), 1)
    penalty = next((r.get('repetition_penalty') for r in results if r.get('repetition_penalty')), 1.0)
    L += ['Generated text, not likelihood. Greedy, one draw per probe.']
    if repeats > 1:
        L[-1] = (
            f'Generated text, not likelihood. Every probe asked {repeats} times at the run temperature; '
            'the rates below are over ALL draws, which is what a person meets. Greedy decoding is NOT '
            'used: it sends several of these models into repetition loops they never show under sampling, '
            'so a greedy ranking is reproducible and wrong.'
        )
    L += [
        f'Repetition penalty {penalty:.2f}'
        + (
            '. 1.0 means OFF, so looping stays visible; it is a property of the model.'
            if penalty == 1.0
            else ', the llama.cpp/ollama default, so this is the deployment condition rather than the model alone.'
        ),
        '',
    ]
    L += [
        '| model | capability | stop | checks | multi-turn | loops | leak | self-talk | unterm | judge dev |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in sorted(results, key=lambda x: -(x['summary'].get('chat_capability') or -1)):
        s, j = r['summary'], r.get('vintage') or {}
        dev = j.get('deviation_bpb')

        def pct(value):
            return 'n/a' if value is None else f'{value:.0%}'

        cap = s.get('chat_capability')
        L.append(
            f'| {r["label"]} | **{"n/a" if cap is None else f"{cap:.1f}"}** | {pct(s["stop_rate"])} | '
            f'{pct(s["check_pass_rate"])} | {pct(s.get("multiturn_check_pass_rate"))} | '
            f'{pct(s.get("looping_rate"))} | {pct(s["token_leak_rate"])} | {pct(s["self_dialogue_rate"])} | '
            f'{pct(s["unterminated_rate"])} | {(f"{dev:+.3f}" if dev is not None else "n/a")} |'
        )
    L += [
        '',
        'capability = weighted composite of the columns a reader would notice, 0-100,',
        'stopping 30 / instruction 30 / multi-turn 15 / no looping 10 / format 10 /',
        'brevity 5, multiplied by a turn-safety penalty. It says nothing about vintage',
        'fidelity; the rest of the evaluator answers that.',
        '',
        'stop = EOS fired inside the budget (higher is better). leak = reply contained a',
        'role marker. self-talk = model opened a user or system turn and answered itself.',
        'checks = mechanical constraint pass rate. judge dev = bpb of generated replies minus',
        "the judge's bpb on real held-out prose. Read the sign: POSITIVE means the replies are",
        'harder for the vintage judge than real prose, i.e. drifted modern. NEGATIVE means',
        'easier, i.e. blander and more repetitive. Near zero is good; large negative is flat',
        'writing, not modern writing.',
        '',
    ]
    if any(r.get('reliability') for r in results):
        L += ['', render_reliability_md(results), '']

    for r in results:
        L += [f'## {r["label"]}', '']
        parts = r['summary'].get('chat_capability_parts') or {}
        if parts:
            shown = ', '.join(f'{k} {v:.0%}' for k, v in parts.items() if v is not None)
            L += [f'capability parts: {shown} (turn safety x{r["summary"].get("chat_capability_turn_safety", 1):.2f})', '']
        by_tag = r['summary']['check_pass_rate_by_tag']
        if by_tag:
            L += ['constraint pass rate by kind: ' + ', '.join(f'{k} {v:.0%}' for k, v in by_tag.items()), '']
        L += ['| probe | stop | tok | rep | checks | reply |', '|---|---|---:|---:|---|---|']
        for s in r['samples']:
            ok = '' if not s['checks'] else ('pass' if all(c['passed'] for c in s['checks']) else 'FAIL')
            body = s['reply'].strip().replace('\n', ' / ').replace('|', '\\|')
            turns = '' if s.get('turns', 1) == 1 else f' (turn {s["turns"]})'
            if s.get('n_passed') is not None:
                ok = f'{s["n_passed"]}/{s["n_attempts"]}'
            L.append(
                f'| {s["id"]}{turns} | {"y" if s["stopped"] else "NO"} | {s["new_tokens"]} | '
                f'{s.get("repetition", 0.0):.2f} | {ok} | {body[:160]} |'
            )
        L.append('')
    return '\n'.join(L)


def warn_if_base(path):
    """Say so when a checkpoint's own metadata calls it a base model.

    `tokenizer.chat_template is not None` is not a base/chat signal for
    nanochat: every nanochat tokenizer carries <|assistant_start|> whether or
    not the weights were ever fine-tuned on conversations. So a base model
    sails straight through the template check and produces a full set of
    plausible, meaningless chat scores. Scoring a base model on purpose is a
    useful control, which is why this warns instead of refusing.
    """
    from .nanochat_models import is_nanochat_checkpoint, nanochat_stage, read_meta

    path = Path(path)
    if not is_nanochat_checkpoint(path):
        return
    if nanochat_stage(read_meta(path)) == 'base':
        print(
            f'  WARNING: {path.name} records stage=base. Its tokenizer has chat markers because every '
            'nanochat tokenizer does, not because the weights were tuned for conversation. Treat the '
            'scores as a base-model control, not as chat capability.'
        )


def main():
    p = argparse.ArgumentParser(prog='python -m eval.chat_eval', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('models', nargs='+', type=Path)
    p.add_argument('--probes', type=Path, default=DEFAULT_PROBES)
    p.add_argument('--judge', type=Path, default=None, help='base model to score generated text against; use the PRE-fine-tune checkpoint')
    p.add_argument('--heldout', type=Path, default=DEFAULT_HELDOUT)
    p.add_argument('--tokenizer', type=Path, default=None)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument(
        '--reply-after',
        default=None,
        help='cut each reply at this marker and score only what follows (Violet: "<|assistant|>")',
    )
    # Every model trained on vintage-ft-v1 saw a system prompt on 100% of
    # records, and this harness has always sent none, so those models have only
    # ever been scored out of their training distribution. ft11 showed the
    # prompt matters a great deal at TRAINING time (removing it cost 5.3
    # capability points and doubled reply length). Whether supplying one at
    # INFERENCE helps was unanswerable until this flag existed.
    #
    # A run with --system is NOT comparable to one without. The prompt and its
    # hash are recorded in the output so the two cannot be mixed by accident.
    g = p.add_mutually_exclusive_group()
    g.add_argument('--system', default=None, help='send this system prompt before every probe')
    g.add_argument(
        '--system-preset',
        choices=sorted(SYSTEM_PRESETS),
        help='send a stock prompt: "persona" is the 160-char line on 93%% of vintage-ft-v1, '
        '"rules" is the 586-char variant that also forbids post-1900 knowledge and flattery',
    )
    p.add_argument('--sample', action='store_true', help='sample instead of greedy (not comparable across runs)')
    p.add_argument(
        '--repeat',
        type=int,
        default=1,
        help='ask every probe this many times with seeds seed, seed+1, ... Implies --sample. '
        'Measures what a person meets rather than what one lucky draw shows.',
    )
    p.add_argument('--only-tags', default=None, help='comma-separated probe tags to keep, e.g. fact,closed,transform')
    p.add_argument(
        '--exclude-tags',
        default=None,
        help='comma-separated probe tags to drop. Use "fact" for a capability run: knowing the capital '
        'of Spain is a size and corpus question, not an instruction-following one.',
    )
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument(
        '--repetition-penalty',
        type=float,
        default=1.0,
        help='1.0 (default) measures the model: looping is a defect and a penalty hides it. '
        '1.1 is the llama.cpp/ollama default and measures the deployment condition. Run both and '
        'compare: a model that only stops looping at 1.1 is leaning on the sampler.',
    )
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--out', type=Path, default=None)
    a = p.parse_args()

    if not a.probes.exists():
        raise SystemExit(f'probe file not found: {a.probes}')
    probes = [json.loads(l) for l in a.probes.read_text().splitlines() if l.strip()]
    if a.only_tags:
        keep = {t.strip() for t in a.only_tags.split(',')}
        probes = [p for p in probes if p['tag'] in keep]
        if not probes:
            raise SystemExit(f'no probes with tag(s) {sorted(keep)} in {a.probes}')
    if a.exclude_tags:
        drop = {t.strip() for t in a.exclude_tags.split(',')}
        probes = [p for p in probes if p['tag'] not in drop]
        if not probes:
            raise SystemExit(f'every probe in {a.probes} was excluded by {sorted(drop)}')
    probes_hash = hashlib.sha256(a.probes.read_bytes()).hexdigest()
    system_prompt = a.system or (SYSTEM_PRESETS[a.system_preset] if a.system_preset else None)
    if system_prompt:
        print(f'system prompt ({len(system_prompt)} chars): {system_prompt[:96]}...'
              if len(system_prompt) > 96 else f'system prompt: {system_prompt}')
    if a.repeat < 1:
        raise SystemExit('--repeat must be at least 1')
    if a.repeat > 1 and not a.sample:
        # Repeating a greedy decode gives the same answer every time, which
        # would report perfect reliability for a model that has none.
        a.sample = True
        print(f'--repeat {a.repeat} implies sampling; temperature {a.temperature}, top-p {a.top_p}')

    device = torch.device('cuda' if (a.device == 'auto' and torch.cuda.is_available()) else ('cpu' if a.device == 'auto' else a.device))
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    heldout = [t.text for t in load_text_items(a.heldout, 100)] if a.heldout.exists() else []

    out = a.out or Path('chat_eval.json')

    def save(results):
        """Write after every model.

        A nine-model sampled run is over an hour of generation. Writing once at
        the end means an interrupt at minute eighty loses all of it, which
        happened often enough to be worth these four lines.
        """
        out.write_text(json.dumps({'results': results}, indent=2))
        out.with_suffix('.md').write_text(render_md(results))

    results = []
    for position, mpath in enumerate(a.models, 1):
        warn_if_base(mpath)
        tok_dir = resolve_tokenizer(mpath, a.tokenizer)
        started = time.time()
        print(f'[{position}/{len(a.models)}] loading {mpath} ...', flush=True)
        model, tokenizer = load_model_and_tokenizer(mpath, tok_dir, device, dtype)
        # Training configs ship use_cache=false; generation wants it on.
        model.config.use_cache = True

        def progress(done, total, _started=started):
            elapsed = time.time() - _started
            eta = (elapsed / done) * (total - done)
            end = '\n' if done == total else ''
            print(f'\r  probe {done}/{total}  {elapsed / 60:.1f}m elapsed, ~{eta / 60:.1f}m left ', end=end, flush=True)

        try:
            samples = generate_replies(
                tokenizer,
                model,
                probes,
                a.max_new_tokens,
                a.sample,
                a.temperature,
                a.top_p,
                a.seed,
                a.reply_after,
                a.repeat,
                a.repetition_penalty,
                system_prompt,
                progress,
            )
        finally:
            free_model(model, device)
        # Summaries read every draw; reliability reads the per-probe rows.
        base_summary = score(every_draw(samples))
        r = {
            'label': name_for_checkpoint(mpath),
            'checkpoint': str(mpath.resolve()),
            'decoding': 'sample' if a.sample else 'greedy',
            'reply_after': a.reply_after,
            # None when no system prompt was sent. A hash as well as the text,
            # so a one-line diff in a long prompt is visible in a summary table.
            'system_prompt': system_prompt,
            'system_prompt_sha256': (
                hashlib.sha256(system_prompt.encode()).hexdigest() if system_prompt else None),
            'probes': str(a.probes),
            # The probe file is edited as flaws are found. `fact_capital_italy`
            # accepted only Rome until 2026-09-15, which marked a period-correct
            # Turin as wrong. Recording the hash is how a reader tells which
            # version produced a number instead of assuming.
            'probes_sha256': probes_hash,
            'repeat': a.repeat,
            'repetition_penalty': a.repetition_penalty,
            'n_probes': len(probes),
            'probe_tags': sorted({p['tag'] for p in probes}),
            'temperature': a.temperature if a.sample else None,
            'seed': a.seed,
            'max_new_tokens': a.max_new_tokens,
            'samples': samples,
            'summary': {**base_summary,
                        **chat_capability(base_summary, every_draw(samples)),
                        **chat_helpfulness(base_summary)},
            'reliability': reliability(samples),
        }
        if a.judge and heldout:
            r['vintage'] = judge_vintage(a.judge, a.tokenizer, device, dtype, samples, heldout)
        results.append(r)
        save(results)
        s = r['summary']
        cpr = s['check_pass_rate']
        cpr_s = 'n/a' if cpr is None else f'{cpr:.0%}'
        cap = s.get('chat_capability')
        cap_s = 'n/a' if cap is None else f'{cap:.1f}'
        rel = r.get('reliability')
        if rel:
            print(
                f'  {r["label"]}: expected {rel["expected_pass_rate"]:.0%} per try | '
                f'always {rel["always_right"]:.0%}, sometimes {rel["sometimes_right"]:.0%}, never {rel["never_right"]:.0%}'
            )
        else:
            print(
                f'  {r["label"]}: capability {cap_s} | stop {s["stop_rate"]:.0%}, '
                f'leak {s["token_leak_rate"]:.0%}, checks {cpr_s}, loops {s["looping_rate"]:.0%}'
            )

    save(results)
    print(f'JSON: {out}\nMD:   {out.with_suffix(".md")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
