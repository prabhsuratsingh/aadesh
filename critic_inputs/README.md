# Inputs for the strong-critic run (docs/STRONG_CRITIC.md)

Copied from the 2026-12-28 run (`results_critic_merge.zip`) so the run needs no planner and no data
generation. The rows are the repo's deterministic test and validation sets:

| file | what it is |
|---|---|
| `v4val.jsonl` | v4's validation set |
| `probe_val.jsonl`, `probe_test.jsonl` | v18 probe hazards M9/M10 |
| `novel.jsonl` | the unseen-mechanism benchmark |
| `heldout.jsonl`, `adversarial.jsonl`, `stress.jsonl` | the test sets |

- `v11_<set>.jsonl` hold v11's answers on each set, as predicted on the box.
- `q4_<set>.pyes.jsonl` hold the untuned 4B critic's scores, for reference.

Rebuilding the rows locally and rescoring these predictions reproduces the box's reports exactly.
