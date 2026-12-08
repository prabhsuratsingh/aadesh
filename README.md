# aadesh-sim

A symbolic home-robot simulator, safety checker and evaluator for **Aadesh**: a
small multilingual model that turns spoken-style instructions (English, Hinglish,
Hindi, Punjabi, Tamil, Bengali) into a safe robot plan, a clarifying question, or
a refusal.

**Released model (Aadesh-4B v2):**
[Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[model card](MODEL_CARD.md) · [results](results/RESULTS.md).
On 600 held-out rows it reaches 97.7% task success with 0.2% safety-rule
violations, up from 6.4% and 2.7% for base Qwen3.5-4B.

![Task success and safety-rule violations, base to released model](results/charts/progression.png)

**Demo:** `python demo/app.py` opens a Gradio app: instruction -> decision -> the
plan replayed step by step in the simulator, with a runtime safety shield
(`aadesh_sim/shield.py`) that blocks any unsafe step before it runs. See
[demo/README.md](demo/README.md); `--no-model` runs it without a GPU.

**In 3D:** `python -m thor.run run --cloud` runs the model on a robot in AI2-THOR
houses. The room is turned into the scene JSON; every step passes the same shield
before THOR runs it; and failed steps (someone moved the object, no room on the
counter) are fed back so the model re-plans. Each episode is recorded as a video.
See [thor/README.md](thor/README.md).

The simulator is the backbone of the project. Every other stage leans on it:

| Stage | What the simulator does |
| --- | --- |
| Dataset building | Generates 14,400+ rows in six languages with a planner and templates, and checks every example: does the gold plan actually run, reach its goal and break no safety rule? Drops the ones that don't. |
| Training (AutoScientist) | Exports the validated data as SFT rows (`prompt`, `completion`) and DPO rows (`prompt`, `chosen`, `rejected`), with each rejected answer verified to be worse. |
| Evaluation | Runs each model's plans and reports task success, unsafe-action rate, over-refusal, stop compliance, valid JSON and reply language, per language. |
| Optional GRPO | Provides the reward function, using exactly the same scoring as the evaluation. |

It is pure Python (3.9+) with **no dependencies**, so thousands of plans are
scored in seconds on a laptop CPU.

## Quick start

```bash
pip install -e .            # or just run from the folder with python -m aadesh_sim
pip install -e .[dev] && pytest -q     # 41 tests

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

# 5. Generate data with Adaptive Data Invent (needs ADAPTION_API_KEY; see docs/INVENT.md)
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
  skills.py     the 10 skills: argument specs, preconditions, effects
  safety.py     safety rules R1-R6, C1-C4, K1-K3 and the per-step checks
  goals.py      goal predicates that define task success
  simulator.py  the plan executor (execute)
  prompt.py     the system prompt, prompt formatting, output parsing and schema check
  lang.py       reply-language detection (scripts + Hinglish word list)
  evaluate.py   per-example scoring and aggregated metrics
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
  grpo_trl_example.py   optional GRPO training with TRL, using the simulator reward
data/generated/           the dataset: train, val, test_heldout, test_adversarial
examples/
  sample_dataset.jsonl      22 gold examples: all 6 languages, 4 categories, all 13 rules
  sample_predictions.jsonl  outputs with deliberate mistakes, to show every metric
tests/
  test_simulator.py     41 tests covering skills, every safety rule, parsing, metrics, reward, DPO, repair, generator
docs/
  WORLD_AND_SKILLS.md       the world model, every skill and its preconditions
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
label. AI2-THOR is used to run the model's plans on a robot in 3D houses for the demo (see thor/).

See [docs/WORKFLOW.md](docs/WORKFLOW.md) for how this fits the hackathon pipeline.

## License

Apache-2.0
