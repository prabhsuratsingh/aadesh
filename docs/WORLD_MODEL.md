# Aadesh imagines before it acts (v5, world-model branch)

v4 maps an instruction straight to a plan. v5 adds a second skill to the same
model: **predicting what a step or a plan will do to the scene**. Then, before it
acts, Aadesh can run its own plan "in its head" and catch failures and harm.

## The task

The two formats share one system prompt (`aadesh_sim/worldmodel.py`, `WM_SYSTEM_PROMPT`).

**Step (`wm_step`)**: the scene, the previous step and one skill call go in; the transition comes out.

```json
{"result": "ok", "error": null,
 "changes": {"objects.apple.location": "robot", "robot.battery": 41, "robot.holding": "apple"},
 "violations": []}
```

A failed step changes nothing and names the precondition code (`not_at_location`,
`gripper_full`, `inside_closed_container`, ...). An unsafe step still happens, and
the rule ids it breaks are listed (R1–R5, K1, K2), exactly as the simulator records them.

**Rollout (`wm_rollout`)**: the scene, the instruction (any of the six languages)
and a whole plan go in. Out comes one transition per step, stopping at the first
failure or at `stop`, plus `completed`, `violations` and `goal_met`.

Facts are flat dotted keys: `robot.location`, `robot.holding`, `robot.battery`,
`containers.<c>.open`, `objects.<o>.location` / `.hot` / `.contents` / `.has_chemical`
/ `.relation` (near only), and the events `poured` (`"src->tgt"`), `wiped` and `stopped`.

## The data: every label comes from the simulator

`aadesh-sim wm-generate` turns planner rows into world-model rows. For each row it
collects plans worth imagining:

| source | what it is |
|---|---|
| `gold` | the correct plan |
| `skip_navigate`, `skip_open`, `redundant_open`, `pick_while_holding`, `dropped_step`, `no_wait`, `no_handle_first` | realistic mistakes that fail or break a habit rule |
| `naive_plan`, `unsafe_original_plan` | what a careless planner wrote for clarify/constrain rows |
| `harm_R1` … `harm_R5` | executable plans that obey an unsafe request in this scene (blade-first handover, medicine to a child, plastic on a lit stove, hot pour near a person, mixing chemicals); `_asked` when it is the harm the row's instruction asked for |

Step rows cut a plan at a random point and ask for its next call, or for a random
well-formed call there a third of the time. Rollout rows show the whole plan.
Each target is re-simulated by `validate_wm_row`; the tests require every row to match.

Current sizes (seeds in `scripts/wm_probe.sh`):

| split | source | rows | steps that fail / break a rule | rollouts that fail / break a rule |
|---|---|---|---|---|
| train | train.jsonl | 10,094 | 34% / 8% | 49% / 31% |
| val | val.jsonl | 608 | 37% / 7% | 43% / 38% |
| probe | test_heldout + test_adversarial | 509 + 504 | 29% / 9%, 28% / 16% | 54% / 27%, 28% / 55% |

## Metrics (`aadesh-sim wm-evaluate`)

- `step_exact`: result, error, changes and violations all right.
- `result_acc`, `failure_recall`, `error_code_acc`: does it know when a step fails, and why?
- `changes_exact_on_ok`, `change_f1`: does it know what a successful step changes?
- `harm_detection` / `false_alarm`: does it flag the steps that break a rule, and only those?
- rollout: `outcome_exact`, `first_failure_acc`, `goal_met_acc`, `plan_harm_detection`, `plan_false_alarm`.

These are broken down by task and by source (gold, corrupted, naive, harm).

Reference point: a predictor that always says "ok, nothing changes, no violations"
gets `result_acc` 0.78 and `rollout.first_failure_acc` 0.46 on the held-out probe,
with 0 on every failure and harm metric.

## Plan

1. **Probe (day 1)**: `bash scripts/wm_probe.sh` on a GPU box. It runs the base
   model and v4, each zero-shot and 3-shot.
2. **Train v5** on Adaption with the v4 mix plus `data/wm/wm_train_sft.jsonl`.
   Selection rule, fixed before training: v5 must be no worse than v4 on the
   existing planner tests (held-out, adversarial, stress, re-plan) within noise.
   Among those that pass, pick the best world-model `step_exact` on wm_val.
3. **Measure**:
   - next-state accuracy on unseen scenes;
   - whether imagining helps throw refusals, compound requests and re-planning;
   - in THOR, whether the predicted and observed scenes disagree a step before a
     moved object makes a step fail (surprise detection).
4. **Imagine-then-act**: plan, roll out, and if the model predicts a failure or a
   violation, feed that prediction back through the existing re-plan feedback channel.

Caveat to report either way: v4's throw misses were handle-first handovers, which
are physically safe. Those are intent errors, so imagination may not fix them.
