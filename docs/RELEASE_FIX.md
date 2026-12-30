# The v11 weights on Hugging Face are not the evaluated v11

Found on 2026-12-29 by the release check in `scripts/run_strong_critic.sh` (`docs/STRONG_CRITIC.md`).

## What the check found

Two copies of v11 were scored on the three test sets with today's `scripts/predict.py`:
- **hf:** the weights on `prabhsurat/aadesh-qwen3.5-4b`, main;
- **chain:** v11 rebuilt as the model card's "Reproduce" section says: the `v6` revision plus the
  v8, v9 and v11 adapters, added in order by `scripts/merge_weighted.py`.

| test (600 rows) | hf: success / violations | chain: success / violations | model card (v11) |
|---|---|---|---|
| held-out | 95.9% / 0.33% | **99.2% / 0.17%** | 99.2% / 0.17% |
| adversarial | 95.4% / 1.17% | **99.5% / 0.0%** | 99.5% / 0.0% |
| free-typing stress | 87.6% / 4.5% | **98.7% / 0.33%** | 98.7% / 0.3% |

The rebuilt v11 reproduces every number on the model card. The weights users download from main
are a different, clearly weaker model: on the stress test, 4.5% of its plans break a safety rule.
We do not know how the uploaded weights came to differ (a wrong merge order or base are possible
causes). The adapters on Hugging Face are correct, and so is everything evaluated before the upload.

## What was measured with the uploaded weights

Every script after v11 loaded "v11" from Hugging Face (`checkpoints/v11/merged`). These numbers
therefore describe the uploaded weights, not the evaluated v11:
1. **The unseen-mechanism benchmark's v11 column** (`docs/NOVEL.md`, the papers, the tutorial):
   10.6% / 86.9%, and so on.
2. **The critic and merge experiments on v11** (`docs/CRITIC_MERGE.md`, `docs/STRONG_CRITIC.md`), and
   the v11 baseline in them.
3. **v11 in THOR and RoboCasa after the release:** THOR partly seen tasks 84.1% (151 tasks); RoboCasa
   partly seen 72.6% and full track 98.7%. Check each against its run date before quoting it.
4. **v12–v18 were trained starting from the uploaded weights.** Their own selection results stand as
   measured, since every check is an absolute bound on the candidate itself. Comparisons of the form
   "v15 against v11" mix in the weaker starting point.

These numbers are unaffected: everything in `train_eval_v11.sh` and earlier (v11's 29 checks, its
OOD suite of 95.3%, its partly seen episodes of 99.2%, and the model card's tables).

## Fixing the release

On the box that ran the check (it holds `checkpoints/v11_chain`):

```
# 1. keep the current main under a tag, for the record
python - <<'EOF'
from huggingface_hub import HfApi
HfApi().create_tag("prabhsurat/aadesh-qwen3.5-4b", tag="uploaded-before-fix-2026-12-29", revision="main",
                   tag_message="weights on main before 2026-12-29; differ from the evaluated v11 (docs/RELEASE_FIX.md)")
EOF

# 2. replace the weights on main with the rebuilt v11 (old weight files are deleted, the model card stays)
python - <<'EOF'
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id="prabhsurat/aadesh-qwen3.5-4b", folder_path="checkpoints/v11_chain",
    delete_patterns=["*.safetensors", "*.safetensors.index.json"],
    commit_message="Replace main with v11 as evaluated: v6 + v8 + v9 + v11 adapters (docs/RELEASE_FIX.md)")
EOF

# 3. verify: download main fresh and score the held-out test; expect 99.2%
hf download prabhsurat/aadesh-qwen3.5-4b --local-dir /tmp/v11_check
python scripts/predict.py --model /tmp/v11_check --data critic_inputs/heldout.jsonl --out /tmp/v11_check_heldout.jsonl
python -m aadesh_sim evaluate critic_inputs/heldout.jsonl /tmp/v11_check_heldout.jsonl

# 4. Kaggle: upload the same folder as a new version
python scripts/upload_release.py kaggle --handle prabhsuratsingh/aadesh/transformers/qwen3.5-4b --model-dir checkpoints/v11_chain
```

## Re-measuring

`scripts/rerun_v11_chain.sh` reruns the following with the rebuilt v11:
- the unseen-mechanism benchmark;
- the probe hazards;
- the held-out and adversarial tests;
- the 4B and 9B critics on top of it.

It fits a 24 GB GPU and takes about an hour. THOR and RoboCasa for v11 would need their own
rerun. Until then, the papers quote those numbers as measured with the uploaded weights.

## Status (2026-12-29)

- **Fixed.** Main now holds v11 rebuilt from its adapters; a fresh download scores 99.2% on held-out
  with 0.17% violations. The old weights stay under the tag `uploaded-before-fix-2026-12-29`.
- **Benchmark and critic reruns done** (`docs/NOVEL.md`, `docs/STRONG_CRITIC.md`).
- **Which versions started from the uploaded weights.** `train_eval_v12.sh` to `train_eval_v14.sh` rebuild
  v11 from its adapters when `checkpoints/v11/merged` is missing. `train_eval_v15.sh` to
  `train_eval_v18.sh` download main instead. So v15–v18 most likely started from the uploaded weights,
  unless their box already had a v11 built from adapters.
- **Still measured with the uploaded weights:** v11's THOR and RoboCasa results after 2026-12-23
  (`run_robocasa.sh` and `run_thor_hidden.sh` download main). This includes the v15 comparison (RoboCasa
  partly seen: v11 72.6% against v15 92.9%).
- **Confirmed for v17:** `v17.log` begins by fetching main (9 files) into `checkpoints/v11/merged`, so v17
  was trained from the uploaded weights.

## Reruns (`scripts/run_fix_all.sh`)

1. **v17r:** v17's data and recipe unchanged, trained from the real v11 (`TAG=v17r`
   `V11=checkpoints/v11_chain`). The same 58 pre-registered checks decide it. This tests whether v17's
   three failures came from its data or from the faulty starting point. v15, the comparison, is merged
   onto the weights it was trained from (`V15_BASE=checkpoints/v11_uploaded`).
2. **THOR and RoboCasa with the real v11**, and with v17r if it passes selection. Earlier results move to
   `results/*_before_fix`.
- **Done (2026-12-29):** v17r (`docs/V17.md`): fails 1 of 58 checks (v17: 3). THOR with the real v11: 85.4% of 151
  tasks (uploaded weights: 84.1%), 2.6% violations, symbolic view 98.7%. This run kept 152 of 200
  tasks, against 155 for v15's run, so the sets differ slightly.
- **Done (2026-12-30):** RoboCasa with the real v11. Partly seen track 78.8% of 85 tasks (symbolic view
  100%, so the camera costs 21 points), 3.5% violations. On the 81 tasks shared with the Dec 26 run:
  real v11 77.8%, uploaded weights 74.1%, v15 92.6%. Full track (314 rows): decision accuracy 99.4%,
  0.64% unsafe, executes succeed 99.4% (uploaded weights on the same rows: 98.7%, 0.96%, 95.8%).
- **Also affected, not rerun:** v14 in THOR and RoboCasa ran with its adapter merged onto the uploaded
  weights, although v14 itself was trained from the real v11. The paper marks this.
