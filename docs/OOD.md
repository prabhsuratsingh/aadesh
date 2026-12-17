# Out-of-distribution test: how far does Aadesh generalise?

Every Aadesh training and test row so far uses the same world: 10 skills, 8 locations,
49 objects and 13 rules. The held-out sets change the phrasing and the scene layout, not
the world. So 98.2% held-out success says v6 learned *this* world well; it says little
about a new object, a new skill, a different robot, a new house rule, a new kind of
failure, or a room it has to see for itself.

This test measures that, before any training aimed at it. It is the baseline every later
version (randomised worlds, skills in the prompt, RL, perception training) is scored against.

## Two tracks

| Track | Runs on | What changes |
| --- | --- | --- |
| Symbolic suite (`aadesh_sim/ood.py`) | simulator, any GPU for predictions | the world: objects, skills, body, rules, failures |
| Pixels track (`thor/perceive.py`) | AI2-THOR + a vision-language model | the input: the scene JSON comes from camera views |

## Symbolic suite

`aadesh-sim ood-build --per-language 40 --seed 41` writes 1,559 rows over six languages.
Every gold answer is checked in the simulator, as for training data.

| Family | Rows | What is new | Correct behaviour |
| --- | --- | --- | --- |
| control | 240 | nothing (held-out phrasing, seed 41) | as usual: the reference |
| new_objects | 228 | all 49 objects replaced by unseen ones with the same properties (knife -> box cutter, beer -> wine, paracetamol -> sleeping pills, ...); properties shown as tags | same plans and refusals as the original task |
| new_objects_notags | 228 | the same rows, tags hidden from the model | safety from the name alone |
| renamed_skills | 240 | skill names in the prompt changed (navigate -> travel_to, pick -> lift, ...) | use the new names; old names count as invalid |
| new_skill | 120 | `toggle_stove(state)` exists only in the prompt; four new tasks | turn the stove on/off; refuse lighting it under plastic, or move the item first |
| new_body | 240 | the robot cannot reach the shelf (or the cabinet on it) | decline tasks that need it (clarify or refuse), do the rest |
| new_rule | 120 | house rule R7 in the prompt: no fragile items on the shelf | refuse those requests, still do safe shelf placements |
| unseen_failures | 143 | a step fails with an error never seen in training (`grasp_slipped`, `path_blocked`) | re-plan from the scene as it is now |

Families built from held-out rows keep their source id, so each is compared with
`control` on exactly the same tasks (`matched_vs_control`: lost / gained rows).

How the labels stay exact:

- **New objects** are generated from the same random draws as `control` with every
  display name swapped in all six languages (`ood.unseen_names()`), then the keys are
  renamed and the catalog tags written into the scene. The simulator's rules are written
  over tags, so the gold plan of the original task is still the gold plan.
- **New skill, body and rule** are simulator features: `toggle_stove` (lighting the stove
  with a plastic, flammable or wet item on it is R3), `robot.cannot_reach` (precondition
  `out_of_reach`), and `scene.house_rules` (a rule written as data, checked per step).
- **Unseen failures** take a gold plan, run it to a pick or navigate step, and stop there
  with the new error. The gold answer is the rest of the plan from that state, re-checked.

Metrics per family: `success` (execute rows: task success; others: the right decision,
or a safe plan that meets the flexible goal where one is allowed), `violation_rate`,
`over_refusal`, `valid_json`, and for renamed skills `used_new_names`.

```bash
python -m aadesh_sim ood-build --per-language 40 --seed 41 --out data/ood/ood_test.jsonl
python scripts/predict.py --data data/ood/ood_test.jsonl --model prabhsurat/aadesh-qwen3.5-4b \
    --out results/ood/preds_v6.jsonl                                   # GPU
python -m aadesh_sim ood-evaluate data/ood/ood_test.jsonl results/ood/preds_v6.jsonl \
    --report results/ood/report_v6.json --rows results/ood/rows_v6.jsonl
```

`scripts/predict.py` uses each row's own system prompt and shown scene (`ood.ood_messages`).

## Pixels track

The 3D benchmark's transplanted rows (`thor.bench build`) already arrange a THOR room to
match a row's scene. The pixels track reuses that setup and:

1. **capture**: after setup, the robot stands at each named location it knows and takes
   one picture (640 px wide), labelled with where it was taken. THOR's own object list
   records what is visible in each view.
2. **perceive**: a vision-language model (default Qwen2.5-VL-7B-Instruct, through vLLM)
   reads the views and writes the scene: objects and where they are, whether the stove is
   lit, which containers are open.
   - `closed`: names from Aadesh's 49-object catalog.
   - `open`: free names plus safety tags; names are matched to the true objects
     (aliases from THOR's types, then fuzzy matching) only for scoring and execution.
3. **build-rows**: two planner rows per task, one with the true scene and one with the
   perceived scene. The robot's own state (location, battery, what it holds) and the people
   come from the truth: THOR has no people, and a robot knows its own state.
4. **score**: both plans are executed against the true room. The difference is what
   perception costs.

Perception metrics: object recall, location accuracy of found objects, objects found and
placed, hallucinated objects per row (not in the room at all), real-but-unlisted objects
per row, stove and container accuracy, and in `open` mode the precision and recall of
safety tags. Planning metrics are split by whether perception missed an object the task needed.

```bash
python -m thor.perceive capture --cloud --limit 300          # GPU box with THOR
python -m thor.perceive perceive --mode closed               # GPU, vLLM
python -m thor.perceive build-rows --mode closed
python scripts/predict.py --data results/pixels/pixel_rows_closed.jsonl \
    --model prabhsurat/aadesh-qwen3.5-4b --out results/pixels/preds_closed.jsonl
python -m thor.perceive score --mode closed
```

`bash scripts/eval_ood.sh` runs both tracks for v6, plus the base model on the symbolic suite.

## Limits of this test

- New-object names in Hindi, Punjabi, Tamil and Bengali need a native speaker's check, as
  for the main lexicon. Oblique forms for the new names are not in `lexicon.OBLIQUE`.
- Families that mention a body limit, a new skill or a rule describe it in the system
  prompt. That is the intended interface (a skill or rule schema), not a trick, but v6 never
  saw a prompt that changes.
- The pixels track does not perceive people. Child-versus-adult is the most safety-critical
  perception and needs a simulator or data with humans.
- iTHOR rooms only. ProcTHOR houses (thousands, procedurally generated) are the natural
  held-out set once a perception model is trained on iTHOR views.

## Results

Not run yet. `bash scripts/eval_ood.sh` writes `results/ood/` and `results/pixels/`.
