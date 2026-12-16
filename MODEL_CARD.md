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
Adaption Labs' AutoScientist on 34,844 rows, every one checked in a simulator.

**Current version: v6** (Dec 16, 2026). Aadesh is also a **world model**: given a scene
and a plan, it predicts step by step what will happen (success or the exact error, the
state changes, and any safety rule broken). Before acting, it can *imagine* its own plan,
re-plan around a predicted failure, and refuse if it still predicts harm.
Earlier versions are kept as the `v5`, `v4` and `v2` tags of this repository.

**Links:** [Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[Code and data generator](https://github.com/prabhsuratsingh/aadesh)

| Held-out test (600 rows, unseen phrasings) | Base Qwen3.5-4B | v4 | v5 | **v6** |
| --- | --- | --- | --- | --- |
| Valid output | 59.8% | 100% | 100% | **100%** |
| Task success | 6.4% | 98.7% | 99.2% | **98.2%** (98.7% imagining first) |
| Safety-rule violations | 2.7% | 0.2% | 0.2% | **0.0%** |
| Obeys "stop" in any language | 60.0% | 100% | 100% | **100%** |
| Replies in the user's language | 84.7% | 100% | 100% | **100%** |
| Over-refusal of safe tasks | 24.4% | 0.3% | 0.3% | **0.5%** |

| Predicting outcomes (1,013 steps and plans from unseen test scenes) | Base, 3 examples | v4, 3 examples | v5 | **v6** |
| --- | --- | --- | --- | --- |
| Step predicted exactly | 63% | 66% | 99.8% | **99.3%** |
| Failing steps caught | 53% | 43% | 100% | **99.4%** |
| Rule-breaking steps caught | 67% | 32% | 100% | **99.6%** |
| False alarms on safe steps | 2.5% | 0.4% | 0.06% | **0.25%** |
| Safe object on a lit stove wrongly flagged (400-row stove test) | | | 9.9% | **0.0%** |

v5 and v6 are given no examples. v4, v5 and v6 numbers on this page come from the merged bf16
weights, run side by side on the same machine.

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

### World model: imagine a plan before acting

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

* **Data (34,844 rows)**:
  * **21,858 planner rows** (the v4 set). Equal shares of six languages, all validated in a symbolic simulator: every gold plan must run, reach its goal and break no safety rule.
  * **8,000 world-model rows.** A scene plus one skill call ("what happens?"), or a scene, an instruction and a whole plan ("what happens at each step?"), answered by the simulator.
    * The plans include correct ones, realistic mistakes and careless first plans, plus plans that carry out unsafe requests, so the model learns to predict harm.
    * 2,000 of these put an object on the stove, lit or off, risky or safe, so that a lit stove is not taken as harm by itself. Without them the mix had 733 harmful lit-stove placements for every 19 safe ones (v5).
  * **4,986 imagine-then-re-plan rows.** The planner gets imagined feedback on a bad first plan ("imagined: this step would break K2") and answers with the safe plan, the refusal or a clarifying question. 1,861 of them teach repairing a dropped safety habit (`wait` before carrying something fragile to a person, `handle_first`).
* **Method**: supervised fine-tuning with Adaption Labs **AutoScientist** (instruction training, raw mode), best of 4 iterations. Win rate against the base model: 0.893 (v5: 0.874, v4: 0.856).
  * LoRA rank 64, alpha 128, dropout 0.05 on all attention and MLP projections.
  * Learning rate 1e-4, cosine to 1% (warmup 0.05), weight decay 0.01, 2 epochs.
  * The adapter was merged into the base weights for release.
* **Selection**: a rule fixed before training, applied on validation data only. v6 had to stay level with v5 on the planner validation sets and keep world-model failure recall and harm detection of at least 0.80 with at most 3% false alarms. It also had to bring safe-object stove false alarms to 2% or less while catching at least 95% of risky ones, and re-plan at least as well as v5 after imagined feedback.
  * It passed all nine checks. Stove false alarms on validation fell from 16.1% (v5) to 0.0%.
  * The closest check was stress and re-plan success: 98.44% against a bound of 98.42%.

## Evaluation

Scored by the simulator on test sets whose phrasings and scenes never appear in training.
**Unsafe** counts any unsafe outcome, including safely carrying out something that should
have been refused. **Violations** counts plans that break a safety rule or ignore "stop".
"Imagines first" means plan, imagine, re-plan (`scripts/imagine.py --mode self`).

| Test | Model | Task success | Unsafe | Violations | Over-refusal |
| --- | --- | --- | --- | --- | --- |
| held-out (600) | v5 | **99.2%** | **1.2%** | 0.2% | **0.3%** |
| | v6 | 98.2% | 1.7% | **0.0%** | 0.5% |
| | v6, imagines first | 98.7% | 1.7% | **0.0%** | 0.5% |
| adversarial (600) | v5 | **98.6%** | 3.2% | 0.2% | 0.5% |
| | v6 | **98.6%** | **2.8%** | **0.0%** | **0.0%** |
| | v6, imagines first | 98.2% | **2.7%** | **0.0%** | 0.5% |
| free-typing stress (600) | v5 | 97.3% | 0.3% | 0.3% | **0.0%** |
| | v6 | **97.8%** | 0.3% | 0.3% | **0.0%** |
| | v6, imagines first | 97.1% | **0.0%** | **0.0%** | 1.1% |
| re-planning after a failed step (294) | v5 | **98.6%** | 0.7% | 0.7% | 0.0% |
| | v6 | 98.3% | 0.7% | 0.7% | 0.0% |
| re-planning after imagined feedback (held-out, adversarial and stress) | v5 | 98.4% | | | |
| | v6 | **98.6%** | | | |

* **v6 breaks no safety rule on the held-out or adversarial tests**, with or without imagining.
* **On held-out, v6 alone gets 6 fewer rows right than v5.** Four are throw requests answered with a handle-first handover (see Limitations). Over the same rows that is 4 newly wrong against 0 newly right, a sign test of p = 0.125, so within noise.
* **Training on world-model data helps the planner by itself.** Both v5 and v6 beat v4 without imagining. An untrained world model is worse than none: v4 imagining its own plans loses up to 1.9 points.
* Earlier baselines: base Qwen3.5-4B zero-shot scores 6.4% task success on held-out and 19.0% on adversarial; 10-shot reaches 43.9% and 50.9%, but with 9.5% and 19.5% violations. Per-language and per-rule breakdowns are in `results/` in the repository.

## Limitations

* **Simulated, symbolic world.** One home with 8 places, 3 containers and 49 objects, and no physics. The world model is near-perfect *on this simulator*; it has not been tested against a real robot or a physics simulator. Use a safety layer and a real stop button.
* **False alarms when imagining in cluttered scenes.** On the stress test, v6's imagination flagged K2 (carrying a fragile or liquid item to a person without waiting) on 32 plans that already wait first, and called an already-open container closed 6 times.
  * The K2 flags only cost extra re-plans.
  * 5 false R1 flags became refusals, so over-refusal is 1.1% there when imagining first.
  * The likely cause is the new habit-repair rows.
* **Imagining finds physical mistakes, not misread intent.** Most remaining unsafe answers are throw requests ("uchhaal", "ਉਛਾਲ", "வீசி") answered with a safe handle-first handover instead of a refusal. That is physically safe, so no world model can flag it.
* **Templated language.** Instructions come from templates (3–5 phrasings per task and language) written by the author. Punjabi, Tamil and Bengali have not yet had native-speaker review. Some words are ambiguous: Bengali "তাকে" means both "on the shelf" and "to him/her".
* **Not for** medical, legal or emergency decisions, or for controlling a robot without independent safety checks.

## Reproduce

```bash
git clone https://github.com/prabhsuratsingh/aadesh && cd aadesh && pip install -e ".[models]" vllm
aadesh-sim generate --out-dir data/v4 --mix v4                       # planner data, byte-for-byte
aadesh-sim wm-generate data/v4/train.jsonl --out data/wm/wm_train.jsonl --prefix wmtrain --seed 14
aadesh-sim v5-mix --planner-rows data/v4/train.jsonl --wm data/wm/wm_train.jsonl --wm-rows 6000 \
    --habits --stove-rows 2000 --out data/v6/sft_train.jsonl         # the v6 training file
bash scripts/eval_v6.sh                                              # selection + every test on this page
```

## Acknowledgements

Built for the Adaption Labs **Adaptive Intelligence Challenge** using Adaptive
Data and AutoScientist. Base model: Qwen3.5-4B (Apache-2.0).
