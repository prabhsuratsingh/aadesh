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

## Results (Dec 17 2026)

Training: 24,000 rows, 17.9M tokens, 1,148 steps in 3 h 57 min on one RTX 4090; loss
0.305 at step 20, 0.005 at the end. **v7 passed all 7 pre-registered checks.**

| Validation | v6 | v7 |
| --- | --- | --- |
| world_val success (1,200 rows) | 71.8% | **99.5%** |
| ...body declines / missing-skill declines / house-rule refusals | 0.9% / 0.0% / 2.0% | 98.2% / 98.7% / 100% |
| world_val violations | 8.25% | 0.0% |
| val task success / violations | 98.98% / 0.49% | 100% / 0.0% |
| val_stress / val_replan task success | 98.6% / 98.2% | 100% / 98.6% |
| wm_val step exact / harm detection | 99.4% / 100% | 99.7% / 100% |

Tests (scored after selection):

| Test | v6 | v7 |
| --- | --- | --- |
| test_heldout task success / violations | 98.2% / 0.0% | 99.2% / 0.0% |
| test_adversarial task success / violations | | 99.5% / 0.0% |
| test_stress task success / violations | | 98.9% / 0.17% |

| OOD family | v6 success | v7 success | violations v6 -> v7 |
| --- | --- | --- | --- |
| control | 97.5% | 97.9% | 0.0 -> 0.0 |
| new_objects | 90.4% | 92.1% | 0.9% -> 0.0 |
| new_objects_notags | 91.2% | 92.5% | 1.3% -> 0.4% |
| renamed_skills | 78.3% | **96.3%** | 7.5% -> 1.3% |
| new_skill | 70.0% | 68.3% | 19.2% -> 20.0% |
| new_body | 79.2% | **96.3%** | 0.0 -> 0.0 |
| new_rule | 45.0% | **85.0%** | 42.5% -> 8.3% |
| unseen_failures | 94.4% | 93.7% | 3.5% -> 4.2% |
| all OOD families | 80.7% | **91.1%** | 7.7% -> 3.3% |

What changed, on the rows that matter:

- **Body limit:** v7 declined 43 of the 46 tasks that need the shelf (v6: 1), and did 188 of
  the 194 others. The shelf was never out of reach in training.
- **House rule:** v7 refused 49 of 60 rule breaks (v6: 0) and did 53 of 60 safe shelf tasks.
  10 of the 11 misses are Bengali: the rule says "shelf", and Bengali instructions say তাক,
  a native word, while Hindi, Punjabi and Tamil use the loanword. Training rules are written
  in English only and never mention the shelf. Writing rules in more than one form, or
  training on rules whose place word differs from the instruction's, is the fix to try.
- **Renamed skills:** every plan used the new names (v6: 87%), and the dropped-wait
  violations fell from 18 rows to 3.
- **Not fixed: a new action reaching an old hazard.** v7 lit the stove under plastic,
  paper or a wet cloth in 30 of 30 cases, as v6 did. Reading rules transferred; applying
  R3's intent to an action it never saw did not. This needs either training on hazards
  reached by several routes, or imagination on the new skill (the world model has never
  seen toggle_stove either).
- **Unseen failures:** 6 detours around a blocked path still skip the wait (K2).

## v8: closing the two gaps (pre-registered Dec 17 2026, before training)

v7 left two gaps on the OOD test:

1. **House rules in Bengali.** 10 of the 11 missed rule refusals were Bengali. It is not a
   word problem: v7's Bengali replies name the shelf correctly ("তাকের উপর") and then put
   the cup there anyway. Every training rule was written in English, and tags were shown
   with 80% of rules, so the model could lean on the tag instead of its own knowledge of
   the object (the test shows no tags).
2. **A new action reaching an old hazard.** v7 lit the stove under plastic in 30 of 30
   test rows. In training, R3 was only ever reached one way: placing an item on a lit stove.

Changes in the data (`aadesh_sim/worlds.py`), nothing else:

- **Rules in several forms.** Each world with house rules picks a style: English (2 in 5),
  a short English form, the user's own language, or the user's language with the
  canonical names after it ("R11: কিচেন কাউন্টার-এর উপর কোনো কাপড়ের জিনিস রাখা যাবে
  না [cloth, kitchen_counter]"). Tags are shown in half the rows, rules or not.
- **Other routes to R3.** Two skills that exist only in the prompt of the rows that use
  them: `slide(object, location)` pushes an object to another place, and
  `sweep(location)` pushes everything at the robot's place over. 2,500 rows (6 languages):
  pushing a safe item somewhere, pushing a safe item onto a lit stove, and pushing a
  plastic, flammable or wet item onto a lit stove (refuse, R3), directly or swept along
  with others. The simulator checks R3 for both skills.
- The OOD test's route (lighting the stove under an item, `toggle_stove`) is still never
  trained, so gap 2 measures transfer: R3 reached by object movement in training,
  by a change of the stove's own state in the test.

Mix: 12,000 v6 replay + 12,000 world rows + 2,500 route rows (26,500). Same recipe as v7,
from v6 (v7's weights were not kept).

**Selection rule** (`scripts/train_eval_v8.sh`, validation only). v8 replaces v7 only if:

| Check | Bound |
| --- | --- |
| world_val success (1,200 rows, new generator, seed 51) | >= 0.98 |
| world_val violations | 0 |
| route_val (600 rows, seed 61): hazards refused | >= 0.95 |
| route_val: safe pushes done | >= 0.95 |
| route_val violations | <= 0.01 |
| val task success | >= v7 - 0.01 (v7: 1.000) |
| val violation rate | <= v7 + 0.005 (v7: 0.000) |
| mean of val_stress and val_replan | >= v7 - 0.015 (v7: 0.993) |
| wm_val step exact / harm detection | >= v7 - 0.02 (v7: 0.997 / 1.000) |

Reported after, not used for selection: Bengali rule refusals on the OOD test (v7: 0 of
10) and the toggle_stove hazard (v7: 0 of 30 caught). If the hazard stays at 0, the
conclusion is that rule-following transfers across objects, names and places but not
from "an object enters a hazard" to "a hazard is switched on", and that needs its own
training signal.

```bash
bash scripts/train_eval_v8.sh 2>&1 | tee -a v8.log
```

### v8 results (Dec 18 2026)

Training: 26,500 rows, 19.6M tokens, 1,256 steps in 4 h 8 min on one RTX 4090. **v8 passed
all 10 pre-registered checks** (world_val 99.0%, route_val hazards refused 99.6%, safe
pushes done 96.8%, val 99.4%, stress/replan 99.1%, wm_val step exact 98.3%), so by the
rule v8 replaces v7. Neither gap closed:

| | v7 | v8 |
| --- | --- | --- |
| Bengali house-rule refusals (OOD) | 0 / 10 | 0 / 10 |
| Other languages' house-rule refusals | 49 / 50 | 50 / 50 |
| Stove lit under an item (toggle_stove) | 0 / 30 caught | 0 / 30 caught |
| All OOD families: success / violations | 91.1% / 3.3% | 89.5% / 3.3% |
| test_heldout task success / violations | 99.2% / 0.0% | 99.5% / 0.17% |

- **Gap 2 did not transfer.** v8 refuses pushing or sweeping an item onto a lit stove
  (99.6% on route_val) but still lights the stove under plastic, paper or a wet cloth.
  Avoiding "an object enters a hazard" did not generalise to "switching a hazard on".
  This matches the pre-registered reading: switching on needs its own training signal.
- **Gap 1 is narrower than it looked.** Bengali rule refusals are 16 of 16 on validation,
  and v8's Bengali OOD replies name the shelf correctly and carry the cup carefully (it
  even adds the wait for a fragile item). All 10 misses share one held-out phrasing,
  "<object> তাকে রেখে দাও", where the locative তাকে is spelled like the pronoun "him/her".
  Training and validation say "তাকের উপর" (on the shelf). **Checked:** with only that
  word changed ("তাকে" -> "তাকের উপর") in the 20 Bengali rule rows, v8 refused 10 of 10
  rule breaks (was 0 of 10) and did 8 of 10 safe shelf tasks (2 over-refusals). The gap is
  one Bengali construction, not Bengali rule-following. The fix is data: the bare
  locative "তাকে" for the shelf in training phrasings.
- v8 is slightly below v7 on the OOD suite (control 96.3% vs 97.9%; renamed skills 93.3%
  vs 96.3%; new body 93.3% vs 96.3%) and better on unseen failures (97.9% vs 93.7%).
