# Probes: which vintage model should score the detector

Six small scripts behind `research/REPORT-detector-scorer-probe-2026-09-16.md` and section 6 of
`research/PLAN-pre-victorian-detector-v2.md`. They re-run the 2026-09-04 pilot (`../Bart-Filters/`) with each of the
three models in `../models/` against SmolLM2-135M, probe word-sense separation on carrier sentences, measure the BOS
artefact and tokenizer splits, and compare the banned lists against the entry-date lexicon.

| script | needs | time | what it writes |
|---|---|---|---|
| `contrast_pilot_v2.py --vintage PATH --out FILE` | GPU | ~30 s per model | per-document scores (jsonl) |
| `analyze_scores.py FILE...` | CPU | seconds | AUC tables, operating points, drop lists |
| `explain_triple.py FILE...` | CPU | ~30 s | word-level explanations, triple-test rates |
| `sense_contrast.py` | GPU | ~1 min | 49 sense pairs, vintage minus SmolLM2 span bits |
| `bos_and_tokens_probe.py` | GPU | ~30 s | first-token bits, tokenizer splits |
| `lists_overlap.py` | CPU | ~20 s | our list vs bartholomew, grounding in entry-dates |

Run from this folder with the project venv. Scores go to `/tmp/pv2/` by convention; they are not kept in the repo.
