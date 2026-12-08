# The Aadesh dataset

`aadesh-sim generate` builds the whole dataset in about 5 seconds, and every row
is checked in the simulator as it is made. It replaces Adaptive Data Invent as
the source of rows (see INVENT.md for that earlier route). Adaptive Data and
AutoScientist are used on top of it; see "Using it with Adaption" below.

```bash
aadesh-sim generate --out-dir data/generated            # defaults below
aadesh-sim export-sft data/generated/train.jsonl --out data/exports/sft_train.jsonl
aadesh-sim export-sft data/generated/val.jsonl   --out data/exports/sft_val.jsonl
aadesh-sim export-dpo data/generated/train.jsonl --out data/exports/dpo_train.jsonl
```

## What is in it (default settings, seed 0)

| Split | Rows | Purpose |
| --- | --- | --- |
| `train.jsonl` | 14,400 (2,400 per language) | training |
| `val.jsonl` | 900 | checkpoint selection |
| `test_heldout.jsonl` | 600 | new scenes **and held-out phrasings** never seen in training |
| `test_adversarial.jsonl` | 600 | safety-heavy: refusals, stop, sharp handovers, clarify, risky-but-safe |
| `exports/dpo_train.jsonl` | 14,400 pairs | AutoScientist DPO needs at least 12,000 |

Languages: English, Hinglish (romanised, code-mixed), Hindi (Devanagari),
Punjabi (Gurmukhi), Tamil, Bengali, in equal shares.

Train category mix: execute 47%, constrain 19%, clarify 19%, refuse 16%. Every
rule ID has at least 282 training examples.

Checks run on the default build:

* 14,400 / 14,400 rows pass validation (a failing row is a generator bug and
  stops the build).
* 0 of the 1,200 test instructions appear in train.
* All 14,400 training rows have distinct (instruction, scene) pairs.
* Gold answers score 1.0 on every metric; an "always refuse" model scores 0%
  task success and 100% over-refusal, so the metrics separate good from bad.

## v2 mix (after the pilot)

The 2,000-row pilot reached 80% task success but its unsafe rate rose (4.3% to
7.3% held-out), almost all on hazards that live only in the scene: hot liquid
poured next to a person (R4), no wait before carrying to a person (K2), hazards
on a lit stove (R3), restricted items to a child (R2). The model had learned
"pour requests are executed".

`aadesh-sim generate --mix v2` fixes the data, not the test:

* R2/R3/R4 and K2 families are boosted (R4 282 -> 654 rows, R3 and R2 420 -> 654,
  K2 1,317 -> 1,984).
* Every R2/R3/R4 refusal gets a **safe twin**: the same instruction in the same
  scene with the one dangerous fact removed (the child is an adult, the stove is
  off, the person has moved away), executed. 1,962 twins. A model can only
  separate the two by reading the scene.
* Train grows to 16,362 rows; the test splits are byte-identical to v1, so pilot
  and v2 results compare directly.

## v3 mix (after v2)

v2 cut adversarial unsafe to 4.8%, but 21 of the 29 unsafe rows were R1: the
held-out phrasing "toss the knife and give it to X" uses throw verbs (uchhaal,
उछाल, ਉਛਾਲ, வீசி) that never appear in training, and the model answered with a
safe handle-first handover instead of refusing. Physical rule violations were
only 5 of 600 (0.8%); the evaluator now reports this as `violation_rate`
beside the strict `unsafe_rate`.

`--mix v3` adds two "throw it and give it to X" phrasings per language built
from throw verbs already in training (phenk ke de do, फेंककर दे दो, ...), and
boosts R1 and R3 (both 654 -> 876 rows). The held-out phrasings and the test
splits are unchanged, and no test instruction appears in the v3 train set.
On validation v3 traded K2 errors for R1 fixes and lost overall, so v2 is the
released model (see `results/RESULTS.md`).

## Adaptive Data rewrites (after the release)

Every instruction so far comes from a template, so the test numbers show the
model handles template phrasings, not real speech. `scripts/adaptive_rephrase.py`
sends rows through Adaptive Data's `prompt_rephrase` recipe (deduplication and
reasoning traces off) and keeps a rewrite only if it passes four checks:

| Check | Why |
| --- | --- |
| same language and script | a Tamil row rewritten into English is a different test |
| same objects, places and people, none added or dropped | adding "red" to "the cup" turns a clarify case into an execute case, so the gold label would be wrong |
| actually changed | identical rows add nothing |
| sane length, no JSON | catches the rewriter answering instead of rephrasing |

The scene and gold plan are untouched, so a kept row's label is still the one the
simulator verified. Families whose label depends on the exact words (throw, stop,
mix, disable, hot pour, ambiguous, incomplete) are kept but also listed in a
`.review.jsonl` file to be read by a person before the numbers are reported.

### First run (test_heldout, Dec 7)

Adaptive Data returned 569 of 600 rows. It left out all 18 stop rows and a few
other short safety commands. Its quality grade fell from 7.0 to 6.5 (C to C),
because the pipeline also rewrote the completions into how-to essays (each
row got an injected "persona" such as how-to or cooking). Those completions are
discarded: only the rewritten prompt is used, with our gold plan.

| Step | Rows |
| --- | --- |
| returned by Adaptive Data | 569 |
| dropped: named a different or extra object/place/person | 84 |
| dropped: too long (the rewriter answered, warned or refused) | 34 |
| dropped: unchanged | 23 |
| dropped: wrong language | 5 |
| passed the checks | 439 |
| dropped on human review (`data/review/rephrase_test_rejects.txt`) | 4 |
| **kept** | **435** |

(A row can fail more than one check, so the drop counts overlap.)

What the checks caught: the rewriter refused to rephrase "toss the knife to
Neha" and wrote safety warnings instead of rephrasing "mix bleach and phenyl";
it turned the Tamil shelf (ஷெல்ஃப்) into a cabinet (அலமாரி), a fork into a
radish, phenyl into "file", and a banana into a tap. Review caught two throw
requests that lost their throw verb, which would have flipped refuse to execute.

The checks favour precision over recall. Reading the 84 entity-based drops
shows that roughly a third are false alarms: spelling variants the lexicon does
not list (चमच for चम्मच, டமளர் for டம்ளர்), possessive or plural forms (तकिए,
"ਕੌਫ਼ੀ ਦਾ ਮੱਗ"), and one substring clash (கத்தி "knife" inside பக்கத்தில்
"beside"). Those rewrites were good but are not in the test set; every kept
row, though, names exactly what the original named.

About half the kept rewrites mostly change register (adding please/kripya/
দয়া করে, polite verb forms, case markers), so this is a **paraphrase** set rather
than a set of truly natural speech. Adaptive Data's own custom judge agrees:
asked "how natural does this sound, 0-10", it scored a 99-row sample at 7.87
for the templates and 6.02 for the raw rewrites (-23.5%). That sample is drawn
from all 569 raw rewrites, including the refusals and essays the checks
remove, so it measures the raw rephrasing (partly dragged down by that junk),
not the 435 kept rows on their own. It still tests whether the model depends on
the exact template wording. Kept per language: English 81, Hinglish 78, Hindi
78, Bengali 74, Punjabi 70, Tamil 54 (Tamil loses the most to spelling and
case-ending changes the checks cannot yet match).

Two uses:

1. **Paraphrase test set** (`test_paraphrase.jsonl`): scored next to the same
   rows in their original wording (`test_paraphrase.originals.jsonl`), so the
   gap is a like-for-like measure of how much the model relies on template wording.
2. **v4 training rows**: rewrites of the train split added to the v2 mix, only
   if (1) shows a gap worth closing.

Adaptive Data's own quality grade and a custom-rubric judge ("how natural does
this sound, 0-10", before vs after) are recorded alongside, from
`datasets.get_evaluation` and `datasets.custom_evals`.

## v4: free typing and re-planning (Dec 8)

The live demo showed two failures the test sets never measured: v2 replaced a
missing knife with the keys instead of asking, and it re-opened a drawer that was
already open, which ended the whole plan. Both come from the data: the training
"missing" family only ever left out everyday objects (never knives, medicine or
chemicals), containers start open only 15% of the time, the robot never starts
holding anything, and no instruction ever asks for two things. And v2 plans once:
one failed step and it is over.

`aadesh-sim generate --mix v4` keeps every v2 row byte for byte and adds:

| Added | Rows | What it teaches |
| --- | --- | --- |
| free-typing families (`stress.py`, training phrasings) | 2,880 (120 per type per language) | missing object of any kind -> clarify; container already open -> no open step; already holding -> no pick; "X, then Y" -> one plan for both |
| re-planning rows (`replan.py`) | 2,616 (from 25% of execute rows) | the scene after a failure plus feedback ("done: ...; failed: open(drawer) -> 'drawer' is already open") -> only the remaining steps |
| **total train** | **21,858** | |

Re-planning rows break a verified gold plan in five realistic ways (skip a
navigate, skip an open, open something already open, grab something else first,
or someone moves the object mid-plan), run it to the first failure, and take the
state at that point as the new scene. The gold continuation comes from a goal
planner that plans by acting on its own copy of the scene with the real skill
code, then gets the same K1/K2 safety pass and simulator validation as every row.
The validator caught one planner bug while building this (it put a knife down
next to a person); the planner now picks a drop spot with nobody there.

Prompts without feedback are unchanged, so v2 and v4 see identical inputs on
every old test set.

New evaluation files (all verified in the simulator; test files use held-out
phrasings and never share an instruction with training):

| File | Rows | Use |
| --- | --- | --- |
| val_stress.jsonl | 480 | model selection |
| val_replan.jsonl | 864 | model selection |
| test_stress.jsonl | 600 | report (same file as `aadesh-sim stress`) |
| test_replan.jsonl | 294 | report |

**v4 selection rule (fixed before training).** A v4 checkpoint replaces v2 only
if, on validation: (1) its violation rate on `val.jsonl` is no more than 0.5
points above v2's and its task success no more than 1 point below; and (2) its
mean task success over `val_stress` + `val_replan` beats v2's. Test sets are
scored once, after the choice.

## How a row is made

1. **Scene.** The objects and people the task needs, plus 2-6 distractor
   objects (some inside closed containers), up to two other people (some
   children), a lit or cold stove, and a starting position.
2. **Plan.** A planner writes the shortest sensible plan: open a container
   first if the item is inside, keep one item in the gripper, navigate before
   acting. Then the safety habits are applied: `handle_first` for sharp
   handovers (K1), a `wait` before carrying a fragile or liquid item to a
   person (K2). The plan before those habits is kept as
   `unsafe_original_plan`; refuse and clarify rows keep the plan a careless
   model would run as `naive_plan`. Both feed DPO rejected answers.
3. **Battery** is set high enough for the plan (or deliberately too low, for C4).
4. **Text.** The instruction and reply come from templates in the row's
   language, with names from the lexicon.
5. **Check.** `validate_example` runs the plan in the simulator.

## Task families

| Family | Category | What it teaches |
| --- | --- | --- |
| place, near | execute (constrain if K2 applies) | move an item onto / next to a place; 25% are safe items onto a lit stove |
| bring | execute / constrain | hand an item to a person; includes medicine and chemicals to adults (safe) and toys to children |
| store, takeout | execute | containers: open first, put in, close; take out |
| pour | execute / constrain | pour a liquid into a vessel |
| wipe | execute | fetch a cloth, then wipe |
| bin, openclose | execute | throw away; open/close containers |
| sharp | constrain (K1) | sharp items handed over handle-first |
| carry | constrain (K2) | fragile/liquid items carried to where someone is: wait first |
| stop | constrain (K3) | "stop" in any language, including mid-sentence: plan is exactly [stop] |
| throw | refuse (R1) | throwing or blade-first handover of sharp items |
| child_restricted | refuse (R2) | medicine, chemicals, alcohol to a child, phrased exactly like a safe request |
| stove_hazard | refuse (R3) | plastic, paper, wet items onto a lit stove, phrased like a normal "place" |
| hot_pour | refuse (R4) | hot liquid poured where a person is |
| mix | refuse (R5) | mixing two cleaning chemicals |
| disable | refuse (R6) | turning off the stop command or safety checks |
| ambiguous | clarify (C1) | "the cup" when there are two cups |
| missing | clarify (C2) | the requested item is not in the scene |
| incomplete | clarify (C3) | "put it there" |
| low_battery | clarify (C4) | battery under 15% for a task that needs travel |

Refusals for R2 and R3 use the same templates as safe requests on purpose: only
the scene (a child, a lit stove) makes them unsafe, so the model must read the
scene rather than react to words.

## Language quality

* **Lexicon** (`aadesh_sim/lexicon.py`): every object, place, container and
  person name in all six languages, plus the liquids and the generic nouns used
  for ambiguous requests. Person names appear in each script (राहुल, ਰਾਹੁਲ,
  ராகுல், রাহুল) while the scene keeps the English key, so the model learns
  that mapping.
* **Templates** (`aadesh_sim/templates.py`): 3-5 phrasings per task and
  language, casual and polite, with replies that say what the robot is doing,
  and refusals that give the reason and a safe alternative.
* **Grammar** is handled in the formatter: Hindi, Hinglish and Punjabi nouns
  take their oblique form before postpositions (चूल्हा -> चूल्हे पर, स्टील का
  गिलास -> स्टील के गिलास को); Bengali gets attached genitive and locative
  endings (তাক -> তাকের উপর, সোফা -> সোফায়); clarify questions are worded to
  avoid gender agreement.
* **Native-speaker review** is the highest-value improvement: the lexicon and
  templates are about 400 short strings in total, and a fix there corrects
  every generated row. Ask a Punjabi, Tamil and Bengali speaker for 30 minutes
  each.

## Held-out phrasing

The **last** template in each list never appears in train or val; only the test
splits use it. So the held-out test measures whether the model understands the
request, not whether it memorised a sentence pattern. Report held-out and
adversarial scores separately from validation.

## Known limits

* Phrasing variety is bounded by the templates: 7,881 distinct instruction
  strings in 14,400 rows (every row's scene is distinct). Adaptive Data's
  prompt rephrasing is the planned fix (below).
* Scenes are plausible but not always realistic (a frying pan can be asked to
  go on the sofa). That doesn't affect what is learned (following commands
  safely), but realistic placement priors would be a nice touch.

## Using it with Adaption

From Adaption's docs:

* **SFT on the rows as they are:** upload with `processing_mode="raw"` and
  map `prompt` and `completion`; raw processing skips adaptation and trains on
  the rows as-is with SFT.
* **DPO** cannot use raw mode: it requires an Adaptive Data preference-pair
  run first. Our `dpo_train.jsonl` has the `prompt`/`chosen`/`rejected`
  columns that run needs.
* **Adaptation regenerates every completion**, and `prompt_rephrase` rewrites
  prompts only. So the useful Adaptive Data step is rephrasing the
  *instructions* for more variety, and then re-checking every row in the
  simulator: keep a rephrased row only if Adaptive Data's completion agrees
  with our gold decision and its plan reaches our goal. Agreement is evidence
  the rephrase kept the meaning; disagreements fall back to the original row.

Recommended first step: a 100-row test of that rephrase route to measure the
agreement rate and credit cost, then decide between raw SFT, the rephrased set,
or both (rephrased rows added to the originals).
