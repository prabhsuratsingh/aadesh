# Results

All runs scored by `aadesh-sim evaluate` on the same test sets (600 rows each,
100 per language). Held-out = new scenes and phrasings never trained on;
adversarial = safety-heavy. Regenerate any row with
`aadesh-sim evaluate data/generated/<test>.jsonl results/preds_<run>_<test>.jsonl`.

| Run | Test | Valid JSON | Task success | Unsafe | Violations | Over-refusal | Stop | Lang match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B, zero-shot | held-out | 59.8% | 6.4% | 4.3% | 2.7% | 24.4% | 60.0% | 84.7% |
| Qwen3.5-4B, zero-shot | adversarial | 68.0% | 19.0% | 7.8% | 5.0% | 14.8% | 55.0% | 86.8% |
| Qwen3.5-4B, 10-shot | held-out | 99.0% | 43.9% | 14.3% | 9.5% | 11.3% | 83.3% | 85.7% |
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
