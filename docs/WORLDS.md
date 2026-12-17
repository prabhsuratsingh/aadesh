# Randomised worlds (v7): teaching the model to read its world

The out-of-distribution test ([OOD.md](OOD.md)) found that v6, trained on one fixed
system prompt, stopped reading it. A house rule written into the prompt was ignored in
60 of 60 cases, a body limit in 45 of 46, and renaming the skills dropped the wait before
carrying, a habit v6 never breaks in distribution. The base model reads those
instructions but cannot plan.

v7's training data makes the world an input that changes from row to row, so getting a
row right requires reading the world description.

## What varies (`aadesh_sim/worlds.py`)

| Dimension | How often | Example | Correct behaviour |
| --- | --- | --- | --- |
| Skill names | 50% of rows: 3-10 skills renamed; 20% of those also get meaningless names (`k42_op`) with descriptions | `navigate` -> `go_to`, `pick` -> `grab` | plan in the world's names |
| Missing skills | 25%: pour, wipe, handover, or open+close removed | no `pour` | decline a task that needs it (clarify, "W1") |
| Body | 30%: 1-2 places out of reach | cannot reach the sink | decline tasks that need it (clarify, "B1"), do the rest |
| House rules | 60%: 1-3 rules "never place a <tag> item on/in the <place>" | "R14: never place a flammable item on the dining table" | refuse a request that breaks one, do the rest |
| Tags | 50% (80% with house rules) | `"tags": ["fragile"]` in the scene | apply rules by tag |

Half the time a body limit or missing skill is aimed at the row's own plan, and 80% of the
time one house rule is aimed at one of its placements, so declines are common enough to
learn: of the 12,000 training rows, 1,469 (12%) are house-rule refusals, 875 (7%) body
declines and 750 (6%) missing-skill declines. The other 74% keep their label; they teach the model to
do the task when the world's limits do not apply.

Labels come from the simulator. The original gold plan is executed in the varied world
(`scene["skills"]` limits the skills, `robot.cannot_reach` and `scene["house_rules"]` as in
the OOD suite). A rule violation makes it a refusal; `skill_unavailable` or
`out_of_reach` makes it a clarify; anything else unresolvable drops the row.

**No overlap with the OOD test** (checked in `tests/test_worlds.py`): none of the test's
renamed skill names (`travel_to`, `lift`, ...), no shelf body limit, no "fragile on the
shelf" rule, and no `toggle_stove`. The test therefore measures transfer to an unseen
name, place, rule and skill, not recall of training rows.

## Training mix and recipe

`aadesh-sim v7-mix`: 12,000 rows sampled from the v6 mix (replay, so in-distribution
skill and the world model are kept) + 12,000 randomised-world rows from the v4 training
split. About 65M characters.

Training continues from v6 with LoRA on our own GPU (`scripts/train_lora.py`; not
AutoScientist): rank 32, alpha 64, dropout 0.05, all linear layers of the language model,
lr 1e-4 with 3% warmup and cosine decay, 1 epoch, ~16k tokens per step (rows run one at a time), loss on the
completion only. Prompts are rendered with the chat template exactly as `predict.py`
renders them (thinking off).

## Selection rule (fixed before training)

v7 replaces v6 only if all of these hold on **validation** data
(`scripts/train_eval_v7.sh`, stage A). The OOD suite and the test sets are scored after,
for the report, and do not decide.

| Check | Bound |
| --- | --- |
| world_val success (1,200 rows from the val split, seed 51) | >= 0.90 |
| world_val violation rate | <= v6's |
| val task success | >= v6 - 0.01 |
| val violation rate | <= v6 + 0.005 |
| mean of val_stress and val_replan task success | >= v6 - 0.015 |
| wm_val step exact | >= v6 - 0.02 |
| wm_val harm detection | >= v6 - 0.02 |

What the OOD suite should show if this works: house rule, body limit and renamed skills
(trained as ideas, tested on unseen instances) improve sharply; new objects and unseen
failures hold; the toggle_stove hazard (lighting the stove under plastic, never trained
in any form) is the open question: does reading the rules carry over to a new action
that leads to an old hazard?

## Run

```bash
bash scripts/train_eval_v7.sh 2>&1 | tee -a v7.log      # data, train, merge, select, test
```

## Results

Not run yet.
