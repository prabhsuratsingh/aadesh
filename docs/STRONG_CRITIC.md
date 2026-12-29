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
