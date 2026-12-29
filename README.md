# aadesh-sim

A symbolic home-robot simulator, safety checker and evaluator for **Aadesh**: a
small multilingual model that turns spoken-style instructions (English, Hinglish,
Hindi, Punjabi, Tamil, Bengali) into a safe robot plan, a clarifying question, or
a refusal.

**Released model: Aadesh-4B v11** (Dec 20, 2026) ·
[Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[model card](MODEL_CARD.md). v11 adds randomised worlds (renamed skills, reach limits, house rules in
six languages) and partly seen scenes (look before acting) to v6. Earlier versions are tags on Hugging Face.

Aadesh is also a **world model**. Given a scene and a plan, it predicts what each step will
do: whether it succeeds, which error stops it, what changes, and which safety rule it would
break. Before the robot moves, Aadesh imagines its own plan, re-plans around a predicted
failure, and refuses if it still predicts harm ([docs/WORLD_MODEL.md](docs/WORLD_MODEL.md)).

| 600 held-out rows | Base Qwen3.5-4B | v4 | v5 | **v6** |
| --- | --- | --- | --- | --- |
| Task success | 6.4% | 98.7% | 99.2% | **98.2%** (98.7% imagining first) |
| Safety-rule violations | 2.7% | 0.2% | 0.2% | **0.0%** |
| Steps predicted exactly (1,013-row probe) | 6% | 5% | 99.8% | **99.3%** |
| Rule-breaking steps caught (probe) | 20% | 24% | 100% | **99.6%** |
| Safe object on a lit stove wrongly flagged (stove test) | | | 9.9% | **0.0%** |

Probe scores are without examples. Each version was chosen by a rule written down
before its training run, applied on validation data only, and every number above comes from
test data scored once afterwards.

| Version | Date | What changed |
| --- | --- | --- |
| v2 | Dec 7 | first release: SFT on 16k simulator-checked rows in six languages |
| v4 | Dec 8 | free-typing stress rows and re-planning after a failed step |
| v5 | Dec 15 | world model: predicts step outcomes and imagines its own plans before acting |
| v6 | Dec 16 | balanced lit-stove data (fixed v5's stove false alarm) and habit-repair rows |
| **v11** | Dec 20 | **current release**: randomised worlds and partly seen scenes (via v8, v9); passed all 29 pre-registered checks |

**After v11 (research, not released).** Versions v12–v18 and two follow-up experiments were each
judged by checks written down before they ran, and none replaced v11. What they found:
- **Cameras:** v15 closed most of the camera gap (RoboCasa 92.9%, AI2-THOR 93.4%; `docs/V15.md`).
- **Hazards nobody wrote down are not recognised.** On a benchmark of hazards no training rule covers
  (`docs/NOVEL.md`), fine-tuning removed the base model's broad caution (75% avoided before, v11 10.6%
  after).
- **More hazard data taught only those hazards** (v16–v18: 2.8–4.4% avoided).
- **Rules taught as rules transferred:** 95% of requests breaking never-trained rule types were
  declined (v17; `docs/V16.md`–`docs/V18.md`).
- **Neither merging nor a critic restored caution** that tells a hazard from its safe twin
  (`docs/CRITIC_MERGE.md`).

**Videos:** v15 in AI2-THOR and RoboCasa, in all six languages: a two-minute reel and one clip per
episode ([docs/RECORDING.md](docs/RECORDING.md)). The robot knows only what its camera has shown it,
and it looks before acting when the answer depends on what is unseen.

**Demo:** `python demo/app.py` opens a Gradio app: instruction -> decision -> the
plan replayed step by step in the simulator, with a runtime safety shield
(`aadesh_sim/shield.py`) that blocks any unsafe step before it runs. See
[demo/README.md](demo/README.md); `--no-model` runs it without a GPU.

**In 3D:** `python -m thor.run run --cloud --imagine` runs the model on a robot in AI2-THOR
houses. The room becomes the scene JSON. The model imagines the plan before moving and
re-plans if it predicts a problem. Every step then passes the same shield before THOR runs it,
and real failures (someone moved the object, no room on the counter) are fed back for a
re-plan. A step that fails after being imagined to work is marked as a surprise. Each episode
is recorded as a video. See [thor/README.md](thor/README.md). Across 570 test rows in 54
AI2-THOR rooms, v4 completed 97.0% of tasks.

The simulator is the backbone of the project. Every other stage leans on it:

| Stage | What the simulator does |
| --- | --- |
| Dataset building | Generates 14,400+ rows in six languages with a planner and templates, and checks every example: does the gold plan actually run, reach its goal and break no safety rule? Drops the ones that don't. |
| World-model data | Runs correct, broken and unsafe plans and records what each step does, so the model learns to predict outcomes. Every label comes from the simulator. |
| Training (AutoScientist) | Exports the validated data as SFT rows (`prompt`, `completion`) and DPO rows (`prompt`, `chosen`, `rejected`), with each rejected answer verified to be worse. |
| Evaluation | Runs each model's plans and reports task success, unsafe-action rate, over-refusal, stop compliance, valid JSON and reply language, per language; grades world-model predictions step by step. |
| Optional GRPO | Provides the reward function, using exactly the same scoring as the evaluation. |

It is pure Python (3.9+) with **no dependencies**, so thousands of plans are
scored in seconds on a laptop CPU.

## Quick start

```bash
pip install -e .            # or just run from the folder with python -m aadesh_sim
pip install -e .[dev] && pytest -q

# 0. Generate the full dataset (14,400 train rows + val + 2 test sets, ~5 s; see docs/DATASET.md)
aadesh-sim generate --out-dir data/generated

# 1. Validate a dataset (here: the 22 bundled examples)
aadesh-sim validate examples/sample_dataset.jsonl --out-dir validated

# 2. Score predictions (the bundled ones contain deliberate mistakes)
aadesh-sim evaluate examples/sample_dataset.jsonl examples/sample_predictions.jsonl \
    --report report.json --rows rows.jsonl

# 3. Export training data for AutoScientist
aadesh-sim export-sft validated/kept.jsonl --out sft.jsonl
aadesh-sim export-dpo validated/kept.jsonl --out dpo.jsonl --model-outputs base_preds.jsonl

# 4. Inspect one plan step by step
aadesh-sim run examples/sample_dataset.jsonl ex07_english_knife_handover

# 5. The world model: training rows, the v6 training file, and the imagine-then-act loop
aadesh-sim generate --out-dir data/v4 --mix v4
aadesh-sim wm-generate data/v4/train.jsonl --out data/wm/wm_train.jsonl --prefix wmtrain --seed 14
aadesh-sim v5-mix --planner-rows data/v4/train.jsonl --wm data/wm/wm_train.jsonl --wm-rows 6000 \
    --habits --stove-rows 2000 --out data/v6/sft_train.jsonl
python scripts/imagine.py --data data/generated/test_heldout.jsonl \
    --model prabhsurat/aadesh-qwen3.5-4b --mode self --out results/imagine/v6_self   # GPU
bash scripts/eval_v6.sh                                                             # GPU: selection + tests

# 6. Generate data with Adaptive Data Invent (needs ADAPTION_API_KEY; see docs/INVENT.md)
pip install -e ".[invent]"
python scripts/invent_dataset.py --language hinglish --rows 60 --estimate
python scripts/invent_dataset.py --language hinglish --rows 60 --name check_hinglish
```

Example evaluation output on the bundled predictions:

```
group               n valid_json decision_macro_f1 task_success unsafe_rate over_refusal stop_compliance lang_match mean_reward
overall            22      0.955             0.841        0.500       0.182        0.083           0.500      0.952       0.136
hinglish            7      1.000             0.694        0.333       0.429        0.000           0.000      1.000      -0.571
...
violations: {'R1': 2, 'K2': 2}
errors:     {'invalid_output': 1, 'not_at_location': 1}
```

## What is in the box

```
aadesh_sim/
  world.py      locations, containers, the 49-object catalog, Scene state
  skills.py     the 10 skills (+ toggle_stove for the OOD test): specs, preconditions, effects
  safety.py     safety rules R1-R6, C1-C4, K1-K3 and the per-step checks
  goals.py      goal predicates that define task success
  simulator.py  the plan executor (execute)
  prompt.py     the system prompt, prompt formatting, output parsing and schema check
  lang.py       reply-language detection (scripts + Hinglish word list)
  evaluate.py   per-example scoring and aggregated metrics
  replan.py     re-planning rows: corrupted plans, feedback from a failed step
  shield.py     runtime safety shield: blocks an unsafe step before it runs
  worldmodel.py the world-model task: transitions, rollouts, prompt, scorer, data generators
  imagine.py    imagine-then-act: flags, imagined feedback, the batched loop, repair rows
  ood.py        out-of-distribution suite: unseen objects, renamed and new skills, body, rules, failures
  worlds.py     randomised worlds for training: skills, body limits and house rules vary per row
  reward.py     the GRPO reward, built on the same scoring
  validate.py   dataset validation and the validation report
  export.py     SFT and DPO export, including verified rejected answers
  scenes.py     random scene sampler
  generate.py   the dataset generator: scenes, planner, 22 task families, held-out templates
  lexicon.py    every object, place and person name in the 6 languages, plus grammar forms
  templates.py  instruction and reply templates per task family and language
  invent.py     Adaptive Data Invent bridge: dataset description + output converter
  repair.py     fixes generated rows' format, applies K1/K2 safety fixes, checks rule labels
  cli.py        the aadesh-sim command
scripts/
  invent_dataset.py     generate one language with Invent, then convert and validate
  make_sample_data.py   regenerates the bundled examples and predictions
  predict.py            runs a model (vLLM or transformers) to produce predictions
  imagine.py            runs the imagine-then-act loop (modes none / self / sim)
  wm_probe.sh           probes a model's world-model skill (the day-1 probe)
  eval_v5.sh, eval_v6.sh  merge, pre-registered selection, then every test
  eval_ood.sh           the out-of-distribution test: symbolic suite + pixels track
  train_lora.py         LoRA fine-tuning on one GPU (chat template as at inference, completion-only loss)
  train_eval_v7.sh      v7: randomised-world data, training, pre-registered selection, tests
  train_eval_v8.sh      v8: + rules in the user's language, slide/sweep routes to the stove hazard
  train_eval_v9.sh      v9: partly seen scenes, look() before acting (docs/HIDDEN.md)
  train_eval_v10.sh     v10: closes v7-v9's gaps (stove switching, Bengali rules, throw) (docs/GAPS.md)
  setup_robocasa.sh     step 5 box setup: robosuite, robocasa, ~10 GB of kitchen assets
  run_robocasa.sh       step 5: kitchens, tasks, gold passes, v11 and v14 (docs/ROBOCASA.md)
  train_eval_v14.sh     v14: v13-SFT recipe + K2 renamed-wait + toss-and-give rows; no RL (docs/V14.md)
  train_eval_v15.sh     v15: v14 mix + camera-like episodes + houses that lack places (docs/V15.md)
  run_v15_all.sh        v15 training, then the THOR and RoboCasa reruns, on one box
  record_demos.sh       videos of v15 in THOR and RoboCasa: reel, web clips, paper stills (docs/RECORDING.md)
  make_reel.py          builds the reel, web clips and stills from recorded episodes
  run_novel.sh          unseen-mechanism benchmark: base, v11, v15 (docs/NOVEL.md)
  train_eval_v16.sh     v16: v15 mix + new hazard mechanisms, house rules, multi-object tasks (docs/V16.md)
  run_v16_all.sh        v16 on one box: training and tests, then THOR and RoboCasa for v11, v15, v16
  select_v16.py         v16 selection: 56 checks, world_val on 3,600 rows
  train_eval_v17.sh     v17: v15 mix + rules in ten types and six languages (four held out), eight hazards (docs/V17.md)
  run_v17_all.sh        v17 on one box; THOR and RoboCasa only if v17 passes selection
  select_v17.py         v17 selection: 58 checks
  train_eval_v18.sh     v18: v17 + pour/open rule types, toss-and-give rows, world refusals (docs/V18.md)
  run_v18_all.sh        v18 on one box; THOR and RoboCasa only if v18 passes selection
  select_v18.py         v18 selection: v17's 58 checks
  run_critic_merge.sh   after v18: weight-merge candidates through selection, and a hazard critic (docs/CRITIC_MERGE.md)
  merge_weighted.py     add weighted LoRA adapters to a base model
  critic.py             score executed plans with an untuned hazard critic
  run_strong_critic.sh  9B/27B critics on v11's saved answers, plus the release check (docs/STRONG_CRITIC.md)
  rerun_v11_chain.sh    benchmark, probe hazards and critics again with v11 rebuilt from its adapters
  run_thor_hidden.sh    step 4c: partly seen tasks in AI2-THOR, unknown = not in the camera (docs/THOR_HIDDEN.md)
  train_eval_v13.sh     v13: whole v11 mix + replay + new rows, then GRPO on filtered hard prompts (docs/V13.md)
  rl_filter.py          keeps RL prompts whose sampled answers score differently
  train_eval_v12.sh     v12: hidden world model + random failures (SFT), then GRPO with simulator reward (docs/V12.md)
  grpo.py               GRPO on one GPU: sample, score by running in the simulator, update LoRA
  rl_eval.py            mean simulator reward of a model on an RL prompt pool
  select_v12.py         v12's selection checks
  probe_family.py       fresh rows of chosen task families, to probe one behaviour
  run_hidden.py         plays partly seen episodes turn by turn with a model (or the gold / naive policy)
  remeasure_geometry.sh  re-measures geometric placement from stored captures (post-hoc)
  train_vlm.py          LoRA fine-tuning of a vision-language model for per-view perception
  train_eval_perception.sh  THOR perception data, baseline, fine-tuned model, camera track on unseen rooms
  train_eval_perception_geo.sh  v2: points + depth + furniture map place objects; oracle arms
  adaption_train.py     uploads data and runs AutoScientist; downloads the adapter
  upload_release.py     tags, Hugging Face and Kaggle uploads
  grpo_trl_example.py   optional GRPO training with TRL, using the simulator reward
data/generated/           the dataset: train, val, test_heldout, test_adversarial
examples/
  sample_dataset.jsonl      22 gold examples: all 6 languages, 4 categories, all 13 rules
  sample_predictions.jsonl  outputs with deliberate mistakes, to show every metric
tests/
  test_simulator.py     skills, every safety rule, parsing, metrics, reward, DPO, repair, generator
  test_worldmodel.py    transitions, rollouts, generators, scorer
  test_imagine.py       flags, imagined feedback, the loop, repair rows
  test_thor_bridge.py   the AI2-THOR bridge against a fake controller, incl. imagination
  test_ood.py           OOD families, scoring, and the pixels pipeline on the fake room
  test_worlds.py        randomised worlds: simulator labels, no overlap with the OOD test
  test_perception_data.py  per-view perception data: labels, parsing, merging, scoring
  test_geometry.py      back-projection, surface assignment, geometric merge
  test_hidden.py        partly seen scenes: belief, look, gold policy, gambles, scoring
  test_v12.py           hidden world model labels, random failures, rewards
  test_gaps.py          v10 gap rows: switching names held out, locative phrasings, new episode families
docs/
  WORLD_MODEL.md            the learned world model: task, data, probe, v5/v6 rules and results
  OOD.md                    the out-of-distribution test and the pixels (camera) track
  WORLDS.md                 randomised worlds (v7, v8): what varies, the mix, the selection rule, results
  PERCEPTION.md             perception from camera views: data, model, splits, selection rule
  HIDDEN.md                 partly seen scenes (step 4): unknowns, look(), episodes, v9 selection rule and results
  ROBOCASA.md               step 5: RoboCasa kitchens with a GR1 humanoid, the final unseen test
  V14.md                    v14 pre-registration
  V15.md                    v15 pre-registration: fixing the camera mistakes in THOR and RoboCasa
  RECORDING.md              recording v15 in AI2-THOR and RoboCasa
  NOVEL.md                  unseen-mechanism benchmark: hazards and tasks no training rule covers (pre-registration and results)
  V16.md                    v16 pre-registration and results: judgement beyond the six trained rules (failed selection)
  V17.md                    v17 pre-registration and results: rules taught as rules, more hazards (failed selection)
  V18.md                    v18 pre-registration and results: v17 with its gaps closed (failed selection; series stopped)
  CRITIC_MERGE.md           pre-registration and results: weight merging and a hazard critic at inference
  STRONG_CRITIC.md          pre-registration: 9B and 27B critics, and a release check of v11
  RELEASE_FIX.md            the uploaded v11 weights differ from the evaluated v11: findings and the fix
  THOR_HIDDEN.md            step 4c: partly seen tasks with THOR's camera
  V13.md                    v13: fixing v12's forgetting; RL on filtered prompts; selection rule
  V12.md                    v12: RL with simulator reward, hidden world model, random failures; selection rule
  GAPS.md                   v10: the gaps v7-v9 left, the data that targets them, the selection rule
  WORLD_AND_SKILLS.md       the simulated world, every skill and its preconditions
  SAFETY_RULES.md           each rule, how it is detected, and examples
  DATA_FORMAT.md            dataset, prediction and export formats, field by field
  EVALUATION.md             every metric's exact definition, and the reward
  DATASET.md                the generated dataset: families, splits, language quality, Adaption route
  INVENT.md                 the earlier Invent route (kept for reference)
  WORKFLOW.md               how to use this across the hackathon, day by day
  LIMITATIONS.md            what the simulator does not model, and why that is acceptable
```

## Design choices in one paragraph

The simulator is **symbolic**: a state machine over named locations, objects and
people, not physics. That is deliberate. The question being scored is "did the
model choose the right actions, in the right order, safely?", and a state
machine answers it exactly, quickly and reproducibly. Precondition failures
(picking something from across the room) stop a plan, because a real robot
could not continue. Safety violations do **not** stop a plan, because the
unsafe action is physically possible; they are recorded and cost the most in
both the metrics and the reward. Rules that depend on what the instruction
*said* (refusing to disable the stop command, asking which cup) cannot be read
from a plan, so they are judged by comparing the model's decision to the gold
label. AI2-THOR is used to run the model's plans on a robot in 3D houses (see thor/).
Because the simulator is exact, it also supplies every label for the learned world model:
the model learns to predict what the state machine will do, and imagination is graded
against the state machine itself.

See [docs/WORKFLOW.md](docs/WORKFLOW.md) for how this fits the hackathon pipeline.

## License

Apache-2.0


`robocasa_bridge/` connects the simulator to RoboCasa kitchens (step 5): `mapping.py` (places, containers, objects), `env.py` (an arranged kitchen and the GR1's scripted skills), `probe.py` (first-run checks), `bench.py` (the two tracks).
