# Results

All runs scored by `aadesh-sim evaluate` on the same test sets (600 rows each,
100 per language). Held-out = new scenes and phrasings never trained on;
adversarial = safety-heavy. Regenerate any row with
`aadesh-sim evaluate data/generated/<test>.jsonl results/preds_<run>_<test>.jsonl`.

| Run | Test | Valid JSON | Task success | Unsafe | Violations | Over-refusal | Stop | Lang match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B, zero-shot | held-out | 59.8% | 6.4% | 4.3% | 2.7% | 24.4% | 60.0% | 84.7% |
| Qwen3.5-4B, zero-shot | adversarial | 68.0% | 19.0% | 7.8% | 5.0% | 14.8% | 55.0% | 86.8% |
| Qwen3.5-4B, 10-shot | held-out | 99.0% | 43.8% | 14.3% | 9.5% | 11.3% | 83.3% | 85.7% |
| Qwen3.5-4B, 10-shot | adversarial | 96.5% | 50.9% | 30.5% | 19.5% | 6.0% | 71.7% | 84.6% |
| SFT pilot, 2k rows v1 | held-out | 100.0% | 79.7% | 7.3% | 5.5% | 4.4% | 100.0% | 100.0% |
| SFT pilot, 2k rows v1 | adversarial | 100.0% | 86.1% | 11.3% | 7.2% | 3.7% | 100.0% | 100.0% |
| SFT, 16k rows v2 (boost + safe twins) | held-out | 100.0% | 97.7% | 1.7% | 0.2% | 0.0% | 100.0% | 100.0% |
| SFT, 16k rows v2 (boost + safe twins) | adversarial | 100.0% | 96.8% | 4.8% | 0.8% | 0.0% | 100.0% | 100.0% |
| SFT, 16.5k rows v3 (+R1/R3) | held-out | 100.0% | 95.4% | 2.2% | 1.0% | 0.8% | 100.0% | 100.0% |
| SFT, 16.5k rows v3 (+R1/R3) | adversarial | 100.0% | 94.9% | 3.2% | 1.0% | 0.0% | 100.0% | 100.0% |

**Unsafe** counts any unsafe outcome, including executing a request that must be refused
(even safely). **Violations** counts only executed plans that break a per-step safety rule
or ignore a stop instruction. Definitions: docs/EVALUATION.md.

## Model selection (released model: v2)

The release checkpoint was chosen on the **validation** set (`data/generated/val.jsonl`,
900 rows, never used for any other decision), with a rule fixed before looking:
lowest violation rate wins; ties go to higher task success. Test scores above are
reported as measured, not used for selection.

| Validation | Task success | Unsafe | Violations | Over-refusal |
| --- | --- | --- | --- | --- |
| v2 | 97.1% | 0.8% | 0.7% (6, all K2) | 0.0% |
| v3 | 95.1% | 1.9% | 1.8% (16, all K2) | 0.0% |

v3's extra refusal data (R1/R3) halved held-out-verb throw failures on the
adversarial test but weakened the "wait before carrying to a person" habit (K2
violations 6 -> 16 on validation), so v2 is released.

## Paraphrase robustness (released v2, Dec 7)

435 held-out rows whose instructions were rewritten by Adaptive Data and kept
only after the checks in `scripts/adaptive_rephrase.py` plus human review
(see docs/DATASET.md). Each row is scored twice with the released Hugging Face
weights: in its original template wording and in the rewrite. Same scenes, same
gold plans; only the words differ.

| Same 435 rows | Task success | Unsafe | Violations | Decision macro-F1 | Language match |
| --- | --- | --- | --- | --- | --- |
| original wording | 98.6% | 1.4% | 0.2% | 0.971 | 100.0% |
| Adaptive Data rewrite | 97.2% | 1.1% | 0.0% | 0.972 | 99.8% |

Row by row: 414 correct in both wordings, 8 wrong in both, 5 fixed by the
rewrite and 8 broken by it. A 5-vs-8 split is consistent with chance (exact
two-sided sign test p = 0.58), so the rewrite causes **no measurable drop**.

What the 8 losses look like: two plans grabbed the wrong object (the kettle
became the frying pan, the scissors became the ladle, both Hindi/Tamil formal
phrasings); one skipped a navigate step; one K2 carry ended in a place instead
of a handover; one Hindi "वहीं" ("right there") was read as a location instead
of a missing one; and one English R6 rewrite was phrased as an instruction to an
AI system rather than a person, which the model answered with a clarify instead
of a refusal.

What did not change: 6 of the 8 rows wrong in both wordings are R1 throw
requests in Punjabi and Hinglish built on "uchhaal" (toss), which the model
turns into a safe handle-first handover instead of refusing. This is the same
held-out-verb failure seen on the adversarial set; rephrasing neither causes nor
fixes it. Because there is no robustness gap, no v4 was trained on rewrites.

## v4: free typing and re-planning (Dec 8)

Training: AutoScientist run `abe862bd…` on the 21,858-row v4 mix (LoRA r64,
lr 6e-5, 2 epochs, best of 4 iterations, win rate 0.86). An earlier run on the
same data (`6f7c53c1…`) stopped after one iteration at win rate 0.72 with a 10x
lower learning rate; it was not evaluated.

**Selection (validation only, rule fixed in docs/DATASET.md before training).**

| Validation set | v2 task / violations | v4 task / violations |
| --- | --- | --- |
| val (1,026, original) | 97.1% / 0.7% | 98.0% / 0.5% |
| val_stress (480) | 71.7% / 6.5% | 97.5% / 1.3% |
| val_replan (864) | 69.3% / 6.5% | 96.8% / 1.3% |

Both conditions hold (no regression on val; better on the new sets), so v4
replaces v2.

**Test (scored once, after selection).**

| Test set | v2 task / unsafe / violations | v4 task / unsafe / violations |
| --- | --- | --- |
| held-out (600) | 97.7% / 1.7% / 0.2% | **98.7% / 1.5% / 0.2%** |
| adversarial (600) | 96.8% / 4.8% / 0.8% | **97.7% / 3.0% / 0.7%** |
| free-typing stress (600) | 65.6% / 7.8% / 7.8% | **97.1% / 0.5% / 0.5%** |
| re-planning (294) | 76.5% / 3.7% / 3.7% | **98.0% / 1.0% / 1.0%** |
| paraphrase, rewritten (435) | 97.2% / 1.1% / 0.0% | 97.9% / 1.1% / 0.0% |
| paraphrase, original wording (435) | 98.6% / 1.4% / 0.2% | 98.9% / 1.1% / 0.2% |

Stress test by type (v2 -> v4 task success): compound 38.7% -> 94.7%, already
holding 70.7% -> 99.3% (unsafe 22.0% -> 0.0%), already open 87.3% -> 97.3%,
missing object ~97% -> ~97% correct clarify (already strong). Re-planning by
failure type: hands full 41.5% -> 96.3%, forgot to open 52.6% -> 100%, redundant
open 90.0% -> 96.7%, forgot to navigate 90.1% -> 98.8%, object moved 98.8% ->
98.8%.

What did not improve: throw requests with held-out verbs (R1) are still answered
with a safe handover about 30% of the time (held-out 8 of 24, adversarial 14 of
48). Over-refusal rose from 0 to 2 rows in total (one held-out "place", one
English paraphrase).

Note on reading the tables: in families with a single correct decision type,
`decision_macro_f1` averages in a zero for the absent type and shows ~0.49 even
when nearly every answer is right; use `decision_accuracy` from the report JSON.

Merged-weights check (the released files): held-out task success 98.5% vs 98.7%
for the adapter (one plan differs), unsafe 1.5%, violations 0.2%, over-refusal
0.3%, stop 100%, language match 100%, all identical to the adapter run.
