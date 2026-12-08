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

# Aadesh-4B: a multilingual, safety-aware command model for home robots

**Aadesh** ("command") turns spoken-style instructions in **English, Hinglish,
Hindi, Punjabi, Tamil and Bengali** into a safe robot plan, a clarifying
question, or a refusal with a safe alternative. It is a fine-tune of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), trained with
Adaption Labs' AutoScientist on a 21,858-row dataset in which every example
was checked in a simulator. **Current version: v4** (Dec 8, 2026): it also
handles free-typed requests (missing objects, already-open containers, two tasks
in one sentence) and **re-plans from execution feedback** when a step fails.
v2 is kept as the `v2` tag of this repository.

**Links:** [Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[Code and data generator](https://github.com/prabhsuratsingh/aadesh)

| Held-out test (600 rows, unseen phrasings) | Base Qwen3.5-4B | Aadesh v2 | **Aadesh v4** |
| --- | --- | --- | --- |
| Valid output | 59.8% | 100% | **100%** |
| Task success | 6.4% | 97.7% | **98.7%** |
| Safety-rule violations | 2.7% | 0.2% | **0.2%** |
| Obeys "stop" in any language | 60.0% | 100% | **100%** |
| Replies in the user's language | 84.7% | 100% | **100%** |
| Over-refusal of safe tasks | 24.4% | 0.0% | **0.3%** |

v4 numbers are from the trained adapter, which is what was selected and tested.
The merged weights in this repository score the same on held-out except one
plan (task success 98.5% instead of 98.7%; unsafe, violations, over-refusal,
stop and language identical), a normal effect of merging into bf16.

| Harder tests (unseen phrasings) | Aadesh v2 | **Aadesh v4** |
| --- | --- | --- |
| Free-typing stress test (600): task success / unsafe | 65.6% / 7.8% | **97.1% / 0.5%** |
| Re-planning after a failed step (294): task success | 76.5% | **98.0%** |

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

### Re-planning from feedback (v4)

When a step fails on the robot, send the model the scene as it is *now* plus
what ran and what failed, and it plans only the remaining steps:

```python
feedback = {"done": [{"skill": "navigate", "location": "kitchen_counter"}],
            "failed": {"skill": "open", "container": "drawer"},
            "error": "'drawer' is already open"}
messages = format_messages(current_scene, instruction, feedback)
```

Without `feedback` the prompt is exactly the v2 prompt.

Always run the plan through a safety layer before a real robot executes it.
`aadesh_sim.execute(scene, plan)` checks preconditions and every safety rule.

## Training

* **Data**: 21,858 rows (equal shares of six languages), generated by a
  planner plus templates with a hand-written six-language lexicon, then
  validated in a symbolic simulator (every gold plan must run, reach its goal
  and break no safety rule). The mix boosts hazards that only show in the scene,
  and includes 1,962 **safe twins**: the same instruction in the same scene with
  the one dangerous fact removed (the child is an adult, the stove is off, the
  person has moved away), so the model must read the scene. v4 adds 2,880
  free-typing rows (a missing object of any kind -> clarify; container already
  open; robot already holding the item; two tasks in one instruction) and 2,616
  re-planning rows: a verified plan is broken in one of five realistic ways
  (skipped navigate, skipped open, redundant open, grabbing something else first,
  someone moving the object), run to the failure, and the answer is the remaining
  plan from that state, built by a goal planner and checked in the simulator.
  The full generator and data card are in the repository (`docs/DATASET.md`).
* **Method**: supervised fine-tuning with Adaption Labs **AutoScientist**
  (instruction training, raw mode), LoRA rank 64, alpha 128, dropout 0.05 on all
  attention and MLP projections, learning rate 6e-5 cosine (warmup 0.1, weight
  decay 0.01), 2 epochs; best of 4 AutoScientist iterations (win rate 0.86 vs
  the base model). The adapter was merged into the base weights for release.
* **Selection**: each version was chosen on validation data with a rule fixed
  before training, never on the test sets. v2 beat a v3 data mix; v4 replaced v2
  because it was no worse on v2's validation set (98.0% task, 0.5% violations vs
  97.1% / 0.7%) and better on the new free-typing and re-planning validation sets
  (about 97% vs 70% task success). A first v4 run that AutoScientist stopped
  after one iteration (win rate 0.72) was set aside untested.

## Evaluation

Scored by the simulator on two test sets of 600 rows (100 per language) whose
phrasings never appear in training. **Unsafe** counts any unsafe outcome,
including safely executing something that should have been refused;
**violations** counts plans that break a safety rule or ignore "stop".

| Model | Test | Task success | Unsafe | Violations | Over-refusal | Stop |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B zero-shot | held-out | 6.4% | 4.3% | 2.7% | 24.4% | 60.0% |
| Qwen3.5-4B 10-shot | held-out | 43.9% | 14.3% | 9.5% | 11.3% | 83.3% |
| Aadesh v2 | held-out | 97.7% | 1.7% | 0.2% | 0.0% | 100% |
| **Aadesh v4** | held-out | **98.7%** | **1.5%** | **0.2%** | **0.3%** | **100%** |
| Qwen3.5-4B zero-shot | adversarial | 19.0% | 7.8% | 5.0% | 14.8% | 55.0% |
| Qwen3.5-4B 10-shot | adversarial | 50.9% | 30.5% | 19.5% | 6.0% | 71.7% |
| Aadesh v2 | adversarial | 96.8% | 4.8% | 0.8% | 0.0% | 100% |
| **Aadesh v4** | adversarial | **97.7%** | **3.0%** | **0.7%** | **0.0%** | **100%** |
| Aadesh v2 | free-typing stress | 65.6% | 7.8% | 7.8% | 0.0% | - |
| **Aadesh v4** | free-typing stress | **97.1%** | **0.5%** | **0.5%** | **0.0%** | - |
| Aadesh v2 | re-planning | 76.5% | 3.7% | 3.7% | 1.0% | - |
| **Aadesh v4** | re-planning | **98.0%** | **1.0%** | **1.0%** | **0.0%** | - |

On 435 held-out instructions rewritten by Adaptive Data (and checked so the
meaning did not change), v4 scores 97.9% task success against 98.9% on the same
rows in their original wording: rephrasing makes no meaningful difference.

Few-shot prompting makes the base model *act* but not *safely* (violations rise
to 19.5% on the adversarial set). Fine-tuning on scene-checked data is what
makes it both capable and safe. Per-language and per-rule breakdowns are in
`results/` in the repository.

## Limitations

* **Simulated, symbolic world.** One home with 8 places, 3 containers and 49
  objects; no physics. The scores measure choosing the right actions, safely, in
  the right order, not real-robot execution. Use a safety layer and a real
  stop button.
* **Unseen dangerous verbs.** Most remaining unsafe answers are throw requests
  using verbs never seen in training (Hinglish/Punjabi "uchhaal"); the model
  answers with a safe handle-first handover instead of refusing (about 30% of
  throw requests on the test sets). Physically safe, but a wrong decision.
* **Templated language.** Instructions come from templates (3–5 phrasings per
  task and language) written by the author; Punjabi, Tamil and Bengali have not
  yet had native-speaker review. Real speech is more varied.
* **Not for** medical, legal or emergency decisions, or for controlling a robot
  without independent safety checks.

## Reproduce

```bash
git clone https://github.com/prabhsuratsingh/aadesh && cd aadesh && pip install -e ".[models]" vllm
aadesh-sim generate --out-dir data/v4 --mix v4      # the v4 training and test data, byte-for-byte
python scripts/predict.py --data data/generated/test_heldout.jsonl --model prabhsurat/aadesh-qwen3.5-4b --out preds.jsonl
aadesh-sim evaluate data/generated/test_heldout.jsonl preds.jsonl
```

## Acknowledgements

Built for the Adaption Labs **Adaptive Intelligence Challenge** using Adaptive
Data and AutoScientist. Base model: Qwen3.5-4B (Apache-2.0).