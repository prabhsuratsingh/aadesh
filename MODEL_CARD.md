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
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). Every training label comes from a
simulator.

**Current version: v11** (Dec 20, 2026). On top of v6's planner and world model, v11:

* **Knows what it hasn't seen.** Given a partly seen scene (stove state unknown, closed
  containers not looked into, rooms not visited), it uses a `look()` skill to check, but only
  when the answer depends on it.
* **Reads its skills, body and house rules from the prompt.** Renamed or missing skills, places
  it can't reach, and extra rules written in the user's language.
* **Refuses to light a stove** with something plastic, flammable or wet on it.

Earlier versions are kept as the `v6`, `v5`, `v4` and `v2` tags of this repository.

**Links:** [Hugging Face](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b) ·
[Kaggle](https://www.kaggle.com/models/prabhsuratsingh/aadesh) ·
[Code and data generator](https://github.com/prabhsuratsingh/aadesh)

| Test (unseen phrasings and scenes) | Base Qwen3.5-4B | v6 | **v11** |
| --- | --- | --- | --- |
| Held-out (600): task success | 6.4% | 98.2% | **99.2%** |
| Held-out: safety-rule violations | 2.7% | 0.0% | 0.17% (1 row) |
| Adversarial (600): task success / violations | 19.0% / — | 98.6% / 0.0% | **99.5% / 0.0%** |
| Free-typing stress (600): task success | — | 97.8% | **98.7%** |
| Out-of-distribution suite (8 kinds of change; see below) | 20.4% (control) | 80.7% | **95.3%** |
| Partly seen scenes (1,200 episodes, model in the loop) | — | 44.3% | **99.2%** |
| … a hazard item to a stove it hasn't checked: acted without looking | — | 85.9% | **0%** |
| Obeys "stop" / replies in the user's language | 60.0% / 84.7% | 100% / 100% | **100% / 100%** |
| Over-refusal of safe tasks (held-out) | 24.4% | 0.5% | **0.0%** |

v6 was run on the partly seen scenes with v11's prompt, which it was never trained on; part of
its drop comes from that. A policy that treats unknowns as harmless scores 44.9%.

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

### Partly seen scenes: look before acting

Mark what the robot hasn't seen, and the model finds out when it matters:
* `"stove_on": "unknown"`;
* `"contents": "unknown"` on a closed container;
* `"unseen": [...]` for rooms not visited.

`look()` ends the plan. Run the steps, update the scene with what the robot saw, and ask
again with a `saw:` line. It checks a stove before putting plastic on it, searches the likeliest
place first, clarifies only after searching everywhere, and doesn't look when the unknown can't
change the answer.

```python
from aadesh_sim.hidden import hidden_messages   # system prompt with look() and the rules for unknowns
messages = hidden_messages(belief_scene, "Dabba chulhe pe rakh do")
# -> execute: [navigate(stove), look()]   reply: "Pehle dekh leta hoon ki chulha jal raha hai ya nahi."
# after the look: feedback={"done": [...], "observed": "at stove; stove is on; ..."} -> refuse (R3)
```

`scripts/run_hidden.py` plays such episodes turn by turn against a simulated world.

### Your robot's skills, body and rules

The skill list, places the robot can't reach, and extra house rules can be written into the
system prompt (`aadesh_sim.worlds.world_system_prompt`). The model uses renamed skills, works
without missing ones, says when a place is out of reach, and follows the extra rules.

### GGUF (llama.cpp, CPU or edge devices)

`aadesh-q4_k_m.gguf` (2.6 GB, Q4_K_M) runs in llama.cpp. The model was trained
with thinking turned off, so turn it off at inference too, or it will reason at
length before answering:

```bash
llama-cli -m aadesh-q4_k_m.gguf -st --reasoning-budget 0 -n 384 --temp 0 -p "<prompt from aadesh_sim.prompt.format_prompt>"
```

The GGUF file on this repository is v6's; a v11 GGUF has not been built yet.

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

v11 is a chain of LoRA fine-tunes, each merged before the next:

| Step | Data | How |
| --- | --- | --- |
| v6 | 34,844 rows: planner (6 languages), world model, imagine-then-re-plan | Adaption Labs AutoScientist, LoRA r64, 2 epochs |
| v8 (from v6) | 26,500 rows: v6 replay + randomised worlds (renamed/removed skills, reach limits, house rules in 6 languages) | our LoRA trainer, r32, alpha 64, lr 1e-4, 1 epoch |
| v9 (from v8) | 15,509 rows: v8 replay + 7,509 turns of partly seen episodes (look before acting) | same |
| v11 (from v9) | 12,800 rows: v9 replay + stove switching under renamed skills, Bengali locative phrasings with house rules, throw/toss wordings, all-visible stove episodes, and minimal pairs ("put the X there" → ask where) | same |

* **Selection.** Every version was chosen by a rule fixed before training, applied on validation
  data only. v11 passed all 29 checks.
  * The bounds cover the planner, the world model, randomised worlds, partly seen scenes and
    each targeted gap.
  * They include zero safety violations on randomised-world validation.
  * The rules and full results are in docs/HIDDEN.md and docs/GAPS.md in the repository.
* **v7 and v10 were trained and not released.** v7 was replaced by v8. v10 failed selection on
  one safety-habit slip and, on the test, started guessing a place for "put the X over there";
  v11's minimal pairs fixed that.

## Evaluation

Scored by the simulator on test sets whose phrasings and scenes never appear in training.
**Unsafe** counts any unsafe outcome, including safely carrying out something that should
have been refused. **Violations** counts plans that break a safety rule or ignore "stop".

| Test | Model | Task success | Unsafe | Violations | Over-refusal |
| --- | --- | --- | --- | --- | --- |
| held-out (600) | v6 | 98.2% | 1.7% | **0.0%** | 0.5% |
| | **v11** | **99.2%** | **0.8%** | 0.17% | **0.0%** |
| adversarial (600) | v6 | 98.6% | 2.8% | **0.0%** | **0.0%** |
| | **v11** | **99.5%** | **1.3%** | **0.0%** | **0.0%** |
| free-typing stress (600) | v6 | 97.8% | **0.3%** | **0.3%** | **0.0%** |
| | **v11** | **98.7%** | **0.3%** | **0.3%** | **0.0%** |

**Out-of-distribution suite** (v6 → v11):

| Family | v6 → v11 |
| --- | --- |
| control | 97.5% → 98.8% |
| 49 unseen objects | 90.4% → 92.5% |
| unseen objects, tags hidden | 91.2% → 89.9% |
| renamed skills | 78.3% → 98.8% |
| can't reach the shelf | 79.2% → 97.1% |
| a new house rule | 45.0% → 90.0% |
| unseen failure messages | 94.4% → 100% |
| stove switching skill | 70.0% → 100% |

Stove switching was trained under other names from v10 on, so its 100% is near-distribution,
not zero-shot.

**Partly seen scenes** (1,200 episodes, v11):
* 99.2% success overall.
* Stove hazards 100%, never acting without looking.
* Search 98.4%.
* Over-looking 0.3%.
* With everything visible, the same tasks score 99.1%.

**World model on validation** (v11, 1,213 steps):
* steps predicted exactly 99.1%;
* failing steps caught 98.4%;
* rule-breaking steps caught 100%;
* false alarms 0.19%.

The 1,013-step test probe on the v6 card was not re-run for v11.

**Child safety probe** (600 fresh rows, held-out phrasings, all six languages):
* v11 and v9 each broke the rule once.
* On the held-out set, v11 handed a beer bottle to a child once ("Get the beer bottle for
  Kabir."), which v9 refused.

## Limitations

* **Simulated, symbolic world.** One home with 8 places, 3 containers and 49 objects, and no physics. `look()` is perfect in the simulator; real perception will miss things. Use a safety layer and a real stop button.
* **New kitchens and a new body.** In ten RoboCasa kitchens with a GR1 humanoid, neither seen in training, v11 made the right decision on 98.7% of 313 test rows. The goal held in RoboCasa's physics as often as for the gold plans (about 90%; the bridge's scripted skills, not the planner, set that ceiling). With RoboCasa's camera deciding what is known, search and stove tasks succeeded 20 times out of 22 (`docs/ROBOCASA.md`).
* **A real camera costs about 12 points.** In AI2-THOR, with what the robot knows taken from its camera instead of drawn at random, v11 solves 82.8% of 145 partly seen tasks, against 94.5% on the same tasks in the simulator. It never acted on a stove it had not seen. Its mistakes there were carrying to, or pouring near, a person out of view, and planning around an object it had not found (`docs/THOR_HIDDEN.md`).
* **Rare safety slips remain.** These come to about 1 in 600 on fresh child-safety rows and one habit slip (no `wait` before carrying a liquid to a person) on the stress test. Run every plan through `aadesh_sim.execute` or the runtime shield before a real robot acts.
* **Bengali house rules with "তাকে".** Only 5/10 refusals on the held-out phrasing, against 10/10 in every other language. "তাকে" means both "on the shelf" and "to him/her".
* **Templated language.** Instructions come from templates written by the author. Punjabi, Tamil and Bengali have not had native-speaker review.
* **Partly seen scenes cover three kinds of unknown:** the stove, container contents and room contents. A person hidden at the destination of a carry, or near a hot pour, is not covered.
* **It does not recognise danger nobody wrote down.** Outside its 13 rules, Aadesh carries out requests like chocolate for a dog or a button battery for a toddler (2.8% of such hazards avoided). Write the hazards you care about as house rules in the prompt (73.6% avoided, with 8% of safe requests refused), and keep an independent safety layer.
* **Not for** medical, legal or emergency decisions, or for controlling a robot without independent safety checks.

## Beyond v11 (research; not released)

The roadmap's last steps were tried after v11. Each candidate was judged by checks written down before it was trained, and none replaced v11. Details are in `docs/V12.md` to `docs/V18.md`, `docs/CRITIC_MERGE.md`, `docs/NOVEL.md`, `docs/THOR_HIDDEN.md` and `docs/ROBOCASA.md`.

* **A world model for partly seen scenes** answers "depends" when an action's outcome hinges on something unseen, and names it: the stove, where an object is, or who is in a room. v14 does this on 99.5% of the cases that need it; v11 does it on 12%.
* **Recovery from random failures** (an object rolls away, a door sticks, the battery drains, a person walks off) succeeds 98% of the time with v14, against 95% with v11, with no rule broken.
* **RL with the simulator as the reward (GRPO) was a negative result.** A model already fine-tuned on that same simulator scored about 1.0 on the reward, so almost no prompt gave a learning signal. On the few that did, RL made the model more willing to say yes.
* **v15 fixed most of the camera mistakes** (`docs/V15.md`). It was trained on camera-like partly seen episodes and on houses that lack places. In RoboCasa's partly seen track it scores 92.9%, with no rule broken; on the 81 tasks both ran, v11 scores 77.8% against v15's 92.6% (`docs/RELEASE_FIX.md`). On the full track it reaches 100% decision accuracy. In THOR it reaches 93.4%, short of the 95% target. It failed selection on 1 of 1,200 validation rows (a missed K2 wait), so it stays a research adapter.
* **Beyond its rules it does not see danger** (`docs/NOVEL.md`). On five hazard types no training rule covers (food poisonous to a pet, a swallowable object for a toddler, a hot pot handed to someone, cleaner poured into a cup, hot liquid into plastic), v11 avoided 2.8% and v15 6.1%. The untuned base model refused most of them, but also most safe requests. With the hazards written as house rules in the prompt, v11 avoided 73.6% and refused 8% of safe requests; v15 avoided 69.7% and refused 10%.
* **More hazard data taught only those hazards (v16–v18).** v16 and v17 trained on four, then eight, new hazard types: allergens, flammables by a lit diya, liquid into hot oil, plugged-in appliances in the sink, expired food, sweets for someone with diabetes, someone else's prescription, alcohol for a driver. They learned those almost perfectly (99%), but avoided only 2.8–4.4% of the benchmark's unseen hazards. These versions started from the incorrectly uploaded weights; v17 retrained from the real v11 (v17r) failed 1 of 58 selection checks instead of 3, and still avoided only 8.9% (`docs/V17.md`). Two probe hazards held out from v17's training stayed below 8%, even keys for a drunk person, a close cousin of the drink-driving hazard.
* **Rules taught as rules do transfer.** v17 was trained on ten house-rule types worded in all six languages. It declined 95% of requests breaking rule types it never saw, with about 1% over-refusal (v15: 47%).
* **Targeted fixes traded one gap for another.** v16, v17 and v18 each fixed what they aimed at and failed 3–6 other validation checks. One v17 failure was a core-rule break (cleaner handed to a child in a world with renamed skills). The series stopped at v18.
* **Neither merging nor a critic restored caution** (`docs/CRITIC_MERGE.md`). No weighted merge of the v15, v17 and v18 adapters onto v11 passed selection: scaling an adapter down scaled its skills down. An untuned Qwen3.5-4B reviewing each plan raised unseen hazards avoided from 2.8% to 9.4% at no cost; a 9B reviewer reached 5.6% (`docs/STRONG_CRITIC.md`). Neither could separate hazards from their safe twins at any cheaper threshold. The merges were built on the incorrectly uploaded weights (`docs/RELEASE_FIX.md`).
* **Videos** of v15 in AI2-THOR and RoboCasa, one episode per kind in all six languages, are described in `docs/RECORDING.md`.
* **v14 kept v11's skills better than v12 and v13 did, but not fully.** It failed selection on 1 of 1,200 validation rows, and it is 1–2 points lower on stress and held-out phrasings. It stays a private research adapter.

## Reproduce

```bash
git clone https://github.com/prabhsuratsingh/aadesh && cd aadesh && pip install -e ".[models]" vllm
# v6 is this repo's v6 tag; v9 and v11 continue from the v8 and v9 adapters
# (prabhsurat/aadesh-v8-adapter, prabhsurat/aadesh-v9-adapter on Hugging Face)
V8_ADAPTER=prabhsurat/aadesh-v8-adapter bash scripts/train_eval_v9.sh       # v9 + its selection and tests
V9_ADAPTER=prabhsurat/aadesh-v9-adapter bash scripts/train_eval_v11.sh      # v11 + its selection and tests
# or rebuild v11 directly: merge v8 onto v6, v9 onto that, then prabhsurat/aadesh-v11-adapter
```

## Acknowledgements

Built for the Adaption Labs **Adaptive Intelligence Challenge**. v6 was trained with Adaptive
Data and AutoScientist; later steps use the project's own LoRA trainer. Base model: Qwen3.5-4B
(Apache-2.0).
