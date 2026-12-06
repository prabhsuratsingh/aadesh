# Limitations

The simulator is a scoring tool, not a physics engine. Be upfront about these in
the write-up; judges trust a clear scope more than an overclaim.

**No geometry or physics.** Locations are named places with no distances or
paths, grasps always succeed, and nothing spills or falls. The simulator checks
whether the model chose the right actions in a valid order, not whether a real
arm could perform them. MuJoCo or Isaac is used only to replay chosen plans
visually.

**People don't move or react.** A `wait` satisfies K2 by convention ("pause
until the path is clear"); the simulator does not model the person moving away.

**"Near a person" means "at the same location".** R4 and K1 trigger when a
person is at the location in question. Finer notions of reach are not modelled.

**Decision rules depend on gold labels.** R6, C1-C4 and K3 are judged by
comparing decisions with the label, so their scores are only as good as the
labels. This is why the native-written test set and a manual look at
generated clarify/refuse rows matter.

**One fixed world.** Eight locations, three containers, 49 catalogued objects
(scenes can add more with explicit tags). A model trained here will not
generalise to unseen skills or rooms; that is outside the project's claim.

**Plan vs instruction meaning is not checked.** The simulator confirms a plan
is possible, safe and reaches its stated goal, not that the goal matches what
the user asked. Generated rows need a human spot-check for that.

**Repair is rule-based.** It only renames, unwraps and resolves names already
in the row, and applies the two K safety fixes. Every change is logged in
`repairs`; unresolvable rows are dropped, never guessed.

**Templated phrasing.** The generated dataset's variety is bounded by its
templates (see DATASET.md); Adaptive Data rephrasing is the planned remedy, and
the held-out templates keep the test honest in the meantime.

**Heuristic language detection.** Script detection is exact; English vs Hinglish
is a word-list heuristic and can misjudge very short replies.

**Goals accept any valid plan, but only judge the end state.** A plan that
reaches the goal by a strange route still succeeds; the reward's small step
penalty is the only pressure toward short plans.

**Not yet run on a GPU.** `scripts/predict.py` and `scripts/grpo_trl_example.py`
follow current vLLM, transformers and TRL APIs but have not been run; check
argument names against your installed versions and Qwen 3.5 support on first
use. The simulator package itself is fully tested (41 tests), and the Invent pipeline has run against the live API.
