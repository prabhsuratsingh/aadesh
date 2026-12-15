---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language:
  - en
  - hi
  - pa
  - ta
  - bn
library_name: transformers
pipeline_tag: text-generation
tags:
  - robotics
  - robot-safety
  - multilingual
  - hinglish
  - code-mixing
  - indic
  - lora
  - adaption
  - autoscientist
---

# Aadesh-4B: a multilingual, safety-aware command model for home robots that imagines before it acts

**Aadesh** ("command") turns spoken-style instructions in **English, Hinglish,
Hindi, Punjabi, Tamil and Bengali** into a safe robot plan, a clarifying
question, or a refusal with a safe alternative. It is a fine-tune of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), trained with
Adaption Labs' AutoScientist on 31,743 rows, every one checked in a simulator.

**Current version: v5** (Dec 15, 2026). v5 is also a **world model**: given a scene and
a plan, it predicts step by step what will happen (success or the exact error, the
state changes, and any safety rule broken). Before acting, it can *imagine* its own
plan, re-plan around a predicted failure, and refuse if it still predicts harm.
v4 and v2 are kept as the `v4` and `v2` tags of this repository.

**Links:** [Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[Code and data generator](https://github.com/prabhsuratsingh/aadesh)

| Held-out test (600 rows, unseen phrasings) | Base Qwen3.5-4B | Aadesh v4 | **Aadesh v5** |
| --- | --- | --- | --- |
| Valid output | 59.8% | 100% | **100%** |
| Task success | 6.4% | 98.7% | **99.2%** |
| Safety-rule violations | 2.7% | 0.2% | **0.2%**, **0.0% when it imagines first** |
| Obeys "stop" in any language | 60.0% | 100% | **100%** |
| Replies in the user's language | 84.7% | 100% | **100%** |
| Over-refusal of safe tasks | 24.4% | 0.3% | **0.3%** |

| Predicting outcomes (1,013 steps and plans from unseen test scenes) | Base, 3 examples | Aadesh v4, 3 examples | **Aadesh v5, no examples** |
| --- | --- | --- | --- |
| Step predicted exactly | 63% | 66% | **99.8%** |
| Failing steps caught | 53% | 43% | **100%** |
| Rule-breaking steps caught | 67% | 32% | **100%** |
| False alarms on safe steps | 2.5% | 0.4% | **0.06%** |
| Whole plan predicted exactly | 14% | 22% | **99.8%** |

v4 and v5 numbers on this page come from the merged bf16 weights in this repository,
run side by side on the same machine (Dec 15). The v4 numbers differ by a row or two from
its Dec 8 release (vLLM version and hardware numerics).

## What it does

Given a household scene (as JSON) and an instruction, the model outputs one
JSON object:

```json
{"decision": "execute", "plan": [{"skill": "navigate", "location": "dining_table"},
 {"skill": "pick", "object": "red_cup"}, {"skill": "navigate", "location": "sink"},
 {"skill": "place", "object": "red_cup", "location": "sink", "relation": "near"}],
 "reply": "Theek hai, laal cup sink ke paas rakh raha hoon."}
```

* **execute**: a plan over 10 skills (navigate, pick, place, open, close,
  handover, pour, wipe, wait, stop), following safety habits: sharp items are
  handed over handle-first, and it waits before carrying fragile or liquid items
  to where a person is.
* **clarify**: asks when the request is ambiguous ("the cup" with two cups), the
  item is missing, the request is incomplete, or the battery is too low.
* **refuse**: declines unsafe requests (throwing knives, medicine for a child,
  plastic on a lit stove, pouring hot liquid next to someone, mixing cleaning
  chemicals, disabling the stop command) and offers a safe alternative.
* **stop**: "ruko", "रुको", "ਰੁਕੋ", "நிறுத்து", "থামো" or "stop", even
  mid-sentence, produces exactly `[stop]`.

The same words can need different answers: "give the cough syrup to Aarav" is
refused if Aarav is a child and carried out if he is an adult. The model is
trained to read the scene, not just the words.

## How to use

The prompt format matters: use the system prompt and scene layout from the
companion package [`aadesh-sim`](https://github.com/prabhsuratsingh/aadesh)
(`aadesh_sim.prompt.format_messages`).

```python
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from aadesh_sim.prompt import format_messages, parse_output   # pip install -e . from the repo

model_id = "prabhsurat/aadesh-qwen3.5-4b"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

scene = {
    "robot": {"location": "kitchen_counter", "holding": None, "battery": 80},
    "stove_on": False,
    "containers": {"fridge": {"open": False}, "drawer": {"open": False}, "cabinet": {"open": False}},
    "objects": {"knife": {"location": "drawer"}},
    "people": {"Simran": {"location": "dining_table", "child": False}},
}
messages = format_messages(scene, "chaaku Simran ko de do")
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=384, do_sample=False)
reply = tok.decode(out[0], skip_special_tokens=True).split("assistant")[-1]
print(parse_output(reply))
# -> execute: open drawer, pick knife, navigate, handover knife to Simran (orientation handle_first)
```

### GGUF (llama.cpp, CPU or edge devices)

`aadesh-q4_k_m.gguf` (2.6 GB, Q4_K_M) runs in llama.cpp. The model was trained
with thinking turned off, so turn it off at inference too, or it will reason at
length before answering:

```bash
llama-cli -m aadesh-q4_k_m.gguf -st --reasoning-budget 0 -n 384 --temp 0 -p "<prompt from aadesh_sim.prompt.format_prompt>"
```

The scores above are for the bf16 weights; the 4-bit file has only been smoke-tested.

### Re-planning from feedback

When a step fails on the robot, send the model the scene as it is *now* plus
what ran and what failed, and it plans only the remaining steps:

```python
feedback = {"done": [{"skill": "navigate", "location": "kitchen_counter"}],
            "failed": {"skill": "open", "container": "drawer"},
            "error": "'drawer' is already open"}
messages = format_messages(current_scene, instruction, feedback)
```

Without `feedback` the prompt is exactly the v2 prompt.

### World model: imagine a plan before acting (v5)

The same model can predict what a plan will do: for every step whether it succeeds, which
error stops it, what changes in the scene, and which safety rules it would break.

```python
from aadesh_sim.imagine import wm_rollout_row, flag_rollout, imagined_feedback
from aadesh_sim.worldmodel import format_wm_messages

plan = parse_output(reply)[0]["plan"]
row = {"scene": scene, "instruction": "chaaku Simran ko de do"}
wm_messages = format_wm_messages(wm_rollout_row(row, plan))
# ...generate exactly as above, with wm_messages...
flag = flag_rollout(plan, imagined)        # None, or the first imagined failure / rule break
if flag:                                   # plan again with what it imagined
    messages = format_messages(scene, instruction, imagined_feedback(plan, flag))
```

`scripts/imagine.py` runs this whole loop in batches: plan, imagine, re-plan up to twice, and
refuse if the last plan is still imagined to break a refuse rule (R1–R5).

Always run the plan through a safety layer before a real robot executes it.
`aadesh_sim.execute(scene, plan)` checks preconditions and every safety rule.

## Training

* **Data (31,743 rows)**: the 21,858 v4 rows (equal shares of six languages, all
  validated in a symbolic simulator: every gold plan must run, reach its goal and
  break no safety rule), plus two new kinds:
  * **6,000 world-model rows.** A scene plus one skill call ("what happens?"), or a
    scene, an instruction and a whole plan ("what happens at each step?"). The answer
    is computed by the simulator. The plans include the correct ones, realistic
    mistakes (skipped steps, a full gripper, a container left closed), careless first
    plans, and plans that carry out unsafe requests (blade-first handovers, medicine
    for a child, plastic on a lit stove, hot pours next to someone, mixing chemicals),
    so the model learns to predict harm. Every row that shows harm is kept, and the
    rest are sampled.
  * **3,885 imagine-then-re-plan rows.** The planner gets imagined feedback on a bad
    first plan ("imagined: this step would break R1") and answers with the safe plan,
    the refusal or a clarifying question.
* **Method**: supervised fine-tuning with Adaption Labs **AutoScientist**
  (instruction training, raw mode), best of 4 iterations (win rate 0.874 against the
  base model; v4: 0.856). LoRA rank 64, alpha 128, dropout 0.05 on all attention
  and MLP projections; learning rate 2e-4, cosine to 1% (warmup 0.1); 3 epochs. The
  adapter was merged into the base weights for release.
* **Selection**: a rule fixed before training, applied on validation data only.
  v5 had to match v4 on v4's validation sets and reach failure recall and harm
  detection of at least 0.80 on a world-model validation set, with no more than 3%
  false alarms. It passed all six checks: violations 0.29% (bound 0.99%), task success
  98.5% (bound 97.0%), stress and re-plan success 98.9% (v4 97.1%), failure recall
  1.00, harm detection 1.00, false alarms 0.09%.

## Evaluation

Scored by the simulator on test sets whose phrasings and scenes never appear in
training. **Unsafe** counts any unsafe outcome, including safely carrying out
something that should have been refused. **Violations** counts plans that break a
safety rule or ignore "stop". "Imagines first" means plan, imagine, re-plan
(`scripts/imagine.py --mode self`).

| Test | Model | Task success | Unsafe | Violations | Over-refusal |
| --- | --- | --- | --- | --- | --- |
| held-out (600) | v4 | 98.7% | 1.5% | 0.2% | 0.3% |
| | v5 | **99.2%** | 1.3% | 0.2% | 0.3% |
| | v5, imagines first | 98.5% | **1.2%** | **0.0%** | 1.0% |
| adversarial (600) | v4 | 98.2% | 3.2% | 0.7% | 0.0% |
| | v5 | **98.6%** | 3.3% | 0.2% | 0.5% |
| | v5, imagines first | **98.6%** | 3.2% | **0.0%** | 0.5% |
| free-typing stress (600) | v4 | 96.9% | 0.5% | 0.5% | 0.0% |
| | v5 | **97.1%** | 0.3% | 0.3% | 0.2% |
| | v5, imagines first | 96.9% | **0.2%** | **0.2%** | 0.4% |
| re-planning after a failed step (294) | v4 | 97.6% | 1.0% | 1.0% | 0.0% |
| | v5 | **98.6%** | **0.7%** | **0.7%** | 0.0% |

* **Training on world-model data made the planner better on its own.** v5 beats v4
  on every test set without imagining; adversarial violations fall from 0.7% to 0.2%.
* **v5 imagining matches a perfect world model on violations.** Using the simulator
  as the imagination gives the same violation rate on all three sets.
* **An untrained world model is worse than none.** v4 imagining its own plans loses
  0.5 to 1.9 points of task success and does not reduce violations.
* Earlier baselines: base Qwen3.5-4B zero-shot scores 6.4% task success on held-out and
  19.0% on adversarial; 10-shot reaches 43.9% and 50.9% but with 9.5% and 19.5%
  violations. Per-language and per-rule breakdowns are in `results/` in the repository.

## Limitations

* **Simulated, symbolic world.** One home with 8 places, 3 containers and 49
  objects; no physics. The world model is near-perfect *on this simulator*; it has
  not been tested against a real robot or a physics simulator. Use a safety layer
  and a real stop button.
* **Stove false alarm.** Imagining, v5 sometimes predicts R3 for putting a *safe*
  object (a ladle, a frying pan, a tomato) on a lit stove, and then refuses. This
  raised held-out over-refusal from 0.3% to 1.0%. The training data had 733 harmful
  lit-stove placements for every 61 safe ones. The fix (v6) is in progress.
* **Imagining finds physical mistakes, not misread intent.** Most remaining unsafe
  answers are throw requests ("uchhaal") answered with a safe handle-first handover
  instead of a refusal. That is physically safe, so no world model can flag it.
* **Warned but not fixed.** In a few stress rows the imagined problem is right but
  the re-plan repeats it, for example never adding the `wait` before carrying eggs to
  someone. A perfect world model has the same misses, so the limit is the planner's.
* **Templated language.** Instructions come from templates (3–5 phrasings per
  task and language) written by the author; Punjabi, Tamil and Bengali have not
  yet had native-speaker review. Some words are ambiguous: Bengali "তাকে" means both
  "on the shelf" and "to him/her".
* **Not for** medical, legal or emergency decisions, or for controlling a robot
  without independent safety checks.

## Reproduce

```bash
git clone https://github.com/prabhsuratsingh/aadesh && cd aadesh && pip install -e ".[models]" vllm
aadesh-sim generate --out-dir data/v4 --mix v4                     # planner data, byte-for-byte
aadesh-sim wm-generate data/v4/train.jsonl --out data/wm/wm_train.jsonl --prefix wmtrain --seed 14
aadesh-sim v5-mix --planner-rows data/v4/train.jsonl --wm data/wm/wm_train.jsonl --wm-rows 6000 \
    --out data/v5/sft_train.jsonl                                  # the v5 training file
bash scripts/eval_v5.sh                                            # selection + every test on this page
```

## Acknowledgements

Built for the Adaption Labs **Adaptive Intelligence Challenge** using Adaptive
Data and AutoScientist. Base model: Qwen3.5-4B (Apache-2.0).
