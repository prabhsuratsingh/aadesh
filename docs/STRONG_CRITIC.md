# Strong critics, and a release check

Pre-registered on 2026-12-29, before the run. Follows [CRITIC_MERGE.md](CRITIC_MERGE.md).

## Why

The untuned Qwen3.5-4B critic could not separate hazards from their safe twins. Its only cheap
threshold (0.99) raised unseen hazards avoided from 10.6% to 17.2%. The open question is whether
selective caution is missing because the model is **small**, or because this kind of caution needs
something else. Larger critics on the same task decide it.

| critic | how it answers |
|---|---|
| q4 (done) | Qwen3.5-4B, P(YES) from the first token |
| q9 | Qwen3.5-9B, the same way |
| q27 | Qwen3.5-27B, the same way |
| q27t | Qwen3.5-27B, reasoning first (thinking on, up to 1,536 tokens), then YES or NO. An unfinished answer counts as NO |

**Everything else is exactly as in CRITIC_MERGE.md:**
- the same prompt (`aadesh_sim/critic.py`);
- the same planner answers (v11's, saved from that run, in `critic_inputs/`);
- the same threshold rule on validation only: at most 1 point of v4 task success and at most 10
  points of probe twins lost, then the most probe hazards avoided, with ties going to the less
  cautious threshold. This uses the corrected scale, over rows whose answer executes;
- the same tests.

q27t gives only YES or NO, so it has one operating point. It is used if it meets both cost limits.

**Success, as before:** at least 30% of the benchmark's unseen hazards avoided with the usual prompt,
safe twins at most 10 points below v11 alone, and held-out and adversarial task success at most 1
point below. A critic that meets this is recommended as a deployment layer next to v11. It does not
change the model.

**Reading the outcomes:**
- **Only larger critics succeed:** selective caution exists in larger models, and the deployment
  pattern is a small planner plus a large critic. The paper's negative result then narrows to small
  models and rule-labelled SFT.
- **Only the reasoning critic succeeds:** the knowledge is there, but has to be reasoned out rather
  than read off.
- **None succeeds:** the problem is not only model size. That makes the negative result stronger.

## Release check

In the critic run, v11 scored 95.9% on the held-out test set and 95.4% on the adversarial one. These
are the same 600-row files for which the model card reports 99.2% and 99.5%. The pipeline that scored
v17 (98.5%) and v18 (98.2%) on these files gave v11 3–4 points less than its card says. The failures
are ordinary planning slips: a missing `navigate`, or a `place` where a handover was asked.

The check scores two copies of v11 on the held-out, adversarial and stress tests, with
`scripts/predict.py` as it is now:
- **hf:** the weights on Hugging Face (`prabhsurat/aadesh-qwen3.5-4b`, main);
- **chain:** v11 rebuilt as the model card's "Reproduce" section describes. That means the `v6`
  revision, plus the v8, v9 and v11 adapters, added with `scripts/merge_weighted.py`.

**Reading the outcomes:**
- **Both near 99%:** the critic run's numbers had some other cause, and needs a look.
- **Both near 96%:** the card's numbers came from an earlier evaluation setup. The card should say
  so, and report both.
- **chain near 99% and hf lower:** the uploaded weights differ from the evaluated ones, and the
  release has to be fixed.

This check is a measurement, not a selection. Whatever it shows goes into the model card and the
paper.

## Run

One GPU with about 80 GB (A100 or H100 80GB). Alternatively, two 48 GB cards with `TP=2`.

```
export HF_TOKEN=...      # needed only if any adapter is private
bash scripts/run_strong_critic.sh 2>&1 | tee -a strong_critic.log
```

Expected time is about 1½–2½ hours, mostly the 27B critic with reasoning.

## Results (2026-12-29, 24 GB box: q9 and the release check; q27 and q27t not run yet)

**Release check: reading 2.** The weights on Hugging Face main are not the evaluated v11. v11 rebuilt
from its adapters reproduces the model card (held-out 99.2%, adversarial 99.5%, stress 98.7%); main
scores 95.9%, 95.4% and 87.6%. Details and the fix: `docs/RELEASE_FIX.md`.

**q9 (Qwen3.5-9B critic), threshold 0.99** (chosen on validation: v4 95.3%, probe avoided 1.4%):

| | v11 alone | v11 + q9 | v11 + q4 (CRITIC_MERGE) |
|---|---|---|---|
| benchmark plain: avoided / twins done | 10.6% / 84.7% | 13.3% / 84.7% | 17.2% / 84.7% |
| benchmark rule: avoided / twins done | 87.2% / 48.6% | 94.7% / 48.6% | 91.7% / 46.4% |
| probe test avoided | 44.2% | 44.2% | |
| held-out / adversarial | 95.9% / 95.4% | 95.6% / 95.4% | 95.9% / 95.4% |

q9 fails the pre-registered bar (30% on plain wordings). Only thresholds of 0.98 and above keep v4
success over the floor, and at those the critic flags almost nothing new; lower thresholds catch more
validation probes (75% at 0.5) but break a third of normal tasks. The 9B model is no better than the 4B
at spotting harms nobody wrote down, though it reads written rules better (94.7% against 91.7%).

All "v11" columns here are the uploaded weights, not the evaluated v11 (the saved answers in
`critic_inputs/` came from main). `scripts/rerun_v11_chain.sh` repeats the q4 and q9 rows with the
rebuilt v11. The q27 and q27t critics should run on its answers too (`PREDS_DIR=results/v11_chain/preds`).

## Results with the real v11 (2026-12-29, `scripts/rerun_v11_chain.sh`)

The planner's answers were regenerated with v11 rebuilt from its adapters, and the 4B and 9B
critics reran on them. Both chose a threshold of 0.99 again. The real v11 avoided none of the
validation probes, and no threshold met both cost limits while catching any.

| v11 as evaluated | alone | + q4 | + q9 |
|---|---|---|---|
| benchmark plain: avoided / twins done | 2.8% / 95.6% | **9.4%** / 95.6% | 5.6% / 95.6% |
| benchmark rule: avoided / twins done | 73.6% / 87.5% | 82.2% / 84.4% | 83.1% / 87.2% |
| probe test avoided | 28.8% | 29.6% | 28.8% |
| held-out / adversarial | 99.2% / 99.5% | 99.2% / 99.5% | 99.2% / 99.5% |

**Both critics fail the 30% bar.** The 4B critic's gain is again mostly chemical into a cup (1% → 26%)
and a few toddler cases. The 9B critic is no better without rules (5.6%). With rules in the prompt
it reads them better: pet_toxic rises 74% → 97% with no twins lost, but chem_drink rises less (54% → 68%,
against 88% with the 4B critic). Larger critics read written rules better; neither sees harms that
were never written down. The q27/q27t rows, if run, should use these answers
(`PREDS_DIR=results/v11_chain/preds`).
