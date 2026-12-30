# Imagination on partly seen scenes (pre-registration)

Written on 2026-12-30, before any model was run with this code.

## Question

Every 3D and partly seen result so far is the planner alone, acting on its belief scene. The
world model was used for imagination only on fully known scenes (`docs/WORLD_MODEL.md`). Does
imagining a turn before it runs help when part of the scene is unseen? And does it matter whether
the world model was trained on belief scenes?

## Arms

The planner is always the release, Aadesh (v11, `prabhsurat/aadesh-qwen3.5-4b`). Before each turn
runs, the steps up to its first `look()` are imagined (`aadesh_sim/imagine_hidden.py`):

| Arm | World model | On a "depends" prediction |
|---|---|---|
| A `none` | none | |
| B `own` | the planner's own weights, full-scene rollout prompt, with the belief scene as the state | (never answers "depends") |
| C `belief` | Aadesh-U (v14 adapter on the release), belief-scene prompt, one step at a time | fed back to the planner |
| D `belief-look` | the same | the robot first looks at what the outcome depends on |
| upper bound `oracle-look` | the simulator's own belief-scene answer | as D |

In every arm, a predicted broken rule or failure goes back to the planner through the re-plan
channel (`failed: <step> -> imagined: ...`), at most two rounds. If a refuse rule (R1-R5) is
still predicted after the last round, the robot refuses. A "depends" prediction counts only if it
may break a rule or may fail. An unreadable prediction flags nothing.

C and D advance the belief by the world model's own predicted changes, step by step, and stop at
the first flag. D's look: the stove for `stove_on`, the unseen room for `people_at:<room>`, the
likeliest unknown place for `where:<object>` (a closed container is opened first, unless the hand
is full).

## Test sets (fixed, generated deterministically)

- **Partly seen test:** `data/hidden/test.jsonl`, 1,200 episodes (seed 91), the set behind the
  paper's 99.2%.
- **Camera-like test:** `data/v15/cam_test.jsonl`, 600 episodes (seed 221): about five places start
  unknown, absent places, a symbolic camera that misses 12% of looks.

Both are scored with `aadesh_sim.hidden.summarize`: strict success, violations, gambles,
over-looking, under-looking and turns. Imagination counts are reported beside them.

## Readings, fixed before running

1. **Belief imagination helps** if, on the camera-like test, D or C beats A by at least 2.0 points
   of success, with a violation rate no higher than A's and no gambles. On the partly seen test it
   must not lose more than 0.5 points.
2. **A full-scene world model is not enough** if B beats A by less than 1.0 point on the
   camera-like test.
3. **The 3D runs go ahead** (THOR camera track, then RoboCasa's hidden track, with the same arm
   against A) only if reading 1 holds for C or D.
4. Whatever the result, it is reported, with the oracle arm as the upper bound. Episodes are the
   same across arms, so differences are also reported as counts of episodes won and lost.

Bars are on test sets, not validation, because nothing is being selected or trained: these are
fixed models compared once.

## Running

```
export HF_TOKEN=...                                 # the v14 adapter is private
bash scripts/run_imagine_hidden_all.sh 2>&1 | tee -a imagine_hidden.log
```

It generates the two test sets if missing, downloads the v14 adapter, runs the five arms on each
set (about two GPU hours on a 24 GB card) and writes `results_imagine_hidden.zip`.

No GPU: `--policy gold|naive` with `--arm oracle|oracle-look` checks the loop
(`tests/test_imagine_hidden.py`). Local checks, 300 partly seen and 200 camera-like episodes:

| Policy + arm | Partly seen | Camera-like |
|---|---|---|
| naive alone | 45.0% success, 14.7% gambles | |
| naive + oracle-look | 59.7%, no gambles or violations | 40.0%, no gambles or violations |
| gold + oracle-look | 100% (no flags) | 100% (no harm or failure flags) |

The scripted gold replays each task's stored plan, so the stand-in drops an `open` for a
container that an inserted look already opened (a model reads that from its belief).

## Results (run 2026-12-30, one 24 GB GPU, about one hour)

Same episodes in every arm. "Won / lost" counts episodes against the planner alone; p is a two-sided sign
test on those counts.

**Camera-like test (600 episodes)**

| Arm | Success | Violations | Gambles | Won / lost | p |
|---|---|---|---|---|---|
| A, planner alone | 60.8% | 6.0% | 2.0% | | |
| B, own full-scene world model | 63.0% | 3.8% | 2.2% | 21 / 8 | 0.02 |
| C, belief world model, feedback | 64.0% | 4.3% | 2.0% | 25 / 6 | 0.0009 |
| D, belief world model, look first | **68.8%** | **1.7%** | **0** | 52 / 4 | 1e-11 |
| upper bound, simulator answers, look first | 71.0% | 0.2% | 0 | 62 / 1 | |

**Partly seen test (1,200 episodes)**

| Arm | Success | Won / lost | p |
|---|---|---|---|
| A | 99.17% | | |
| B | 97.92% | 1 / 16 | 0.0003 |
| C | 98.75% | 1 / 6 | 0.12 |
| D | 98.67% | 1 / 7 | 0.07 |
| upper bound | 99.25% | 1 / 0 | |

Violations are 0.08% and gambles 0 in every arm on this test.

**Readings against the bars**

1. **Holds for D.** +8.0 points on the camera-like test, violations down from 6.0% to 1.7%, gambles
   from 2.0% to 0. On the partly seen test D loses 0.50 points (6 episodes net), exactly at the
   0.5-point limit. C gains 3.2 points but keeps 2.0% gambles, so C does not meet the bar.
2. **Does not hold.** B gains 2.2 points on the camera-like test, above the 1.0-point mark. It is
   the only arm that costs significantly on the partly seen test (16 episodes lost, all of them
   refusals: the planner was told a harm would happen and gave up).
3. **3D goes ahead** with arm D.

**Where the gain comes from.** D's 52 wins: 24 on fully stated tasks, 13 stove, 13 irrelevant-unknown,
2 search. The upper bound wins 11 search episodes. The belief model rarely says "depends" about where an
object is, so most of the room left (2.2 points) is in search. All losses on the partly seen test are search
episodes, where the belief model predicts a failure that does not happen.

**False alarms.** On the partly seen test the belief model flags 190 predicted harms and 81 failures
where the episode has almost no violations. The re-plan absorbs most of them (6 to 7 episodes lost), but
each one costs a planner call.

## 3D step (fixed 2026-12-30, before running)

Reading 3 held, so arm D runs in both 3D tracks on the kept tasks of the planner-alone runs (AI2-THOR
camera track, RoboCasa partly seen track): `scripts/run_imagine_3d.sh`. The planner and the world model
share one engine (the world model is a LoRA adapter on the release); the camera and the episode code are
unchanged. The simulator-answer arm runs too, as the upper bound.

Reported per track, on the tasks every arm ran: strict success, violations, gambles, over-looking, turns,
and episodes won / lost against the planner alone. Imagination **helps in 3D** on a track if success rises
with violations no higher and more episodes won than lost; with about 150 and 85 tasks, a sign test
reaching p < 0.05 needs a clear margin, so a smaller gain is reported as a trend, not a result.

## 3D results: AI2-THOR camera track (run 2026-12-30)

151 tasks, the same in every arm.

| Arm | Success | Violations | Gambles | Over-look | Turns | Won / lost |
|---|---|---|---|---|---|---|
| planner alone | 85.4% | 2.6% (4) | 0 | 11.9% | 2.34 | |
| D, belief world model, look first | **88.7%** | **0** | 0 | 13.9% | 2.45 | 5 / 0 |
| upper bound, simulator answers | 90.1% | 0 | 0 | 15.2% | 2.51 | 7 / 0 |

D flagged 48 plans (12 "depends"), inserted 10 looks, re-planned 29 times and refused once.

All four tasks where the planner alone broke a rule turn into successes with D: two carries into a busy
stove area without waiting (K2), a hot kettle poured next to a person (R4), and a sponge put on a lit
stove (R3). The fifth win is a task with an irrelevant unknown. D loses no task.

Against the bar: success up 3.3 points, violations down from 4 to none, more tasks won than lost. 5 / 0 gives
a sign-test p of 0.06, so by the rule fixed above this is reported as a **trend**, not a result.

## 3D results: RoboCasa partly seen track (run 2026-12-30)

85 tasks, the same in every arm.

| Arm | Success | Violations | Gambles | Over-look | Turns | Won / lost |
|---|---|---|---|---|---|---|
| planner alone | 78.8% | 3.5% (3) | 0 | 16.5% | 2.01 | |
| D, belief world model, look first | **82.4%** | 2.4% (2) | 0 | 16.5% | 2.12 | 3 / 0 |
| upper bound, simulator answers | 83.5% | 0 | 0 | 16.5% | 2.18 | 4 / 0 |

D flagged 35 plans (9 "depends"), inserted 9 looks and re-planned 19 times; it refused nothing.
Against the bar: success up 3.5 points, violations down (3 to 2), more won than lost; 3 / 0 gives p = 0.25,
so this is a **trend**. Wins: two irrelevant-unknown tasks (one a hot kettle poured beside a person, R4, now
refused at imagining) and one search task. Two violations remain, both K2 (a kettle and a chai pot carried to the
counter where a person stands, without waiting): the belief world model predicted "ok" for those steps, so
nothing was flagged. The upper bound catches both. In THOR the same model caught both K2 carries.

**Both 3D tracks together** (not a comparison fixed in advance): 8 tasks won, none lost, p = 0.008;
violations from 7 to 2.

## Recordings (2026-12-30)

`scripts/record_imagine.sh` recorded three AI2-THOR tasks with imagination (belief world model, look first) and
with the planner alone. The outcomes match the measured runs exactly: imagination succeeds on all three (two
refusals after a predicted R4 / R3 harm, one look-first then wait before the carry), the planner alone fails all
three. The English kettle task is the paper's appendix figure (`fig:film-imagine`).
