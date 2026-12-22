# Roadmap step 4c: partly seen tasks with a real camera (AI2-THOR)

Written on 2026-12-22, before any run. This is a test only: nothing here trains or selects a model.

## The question

In the symbolic partly seen track, what the robot knows is drawn at random. Does the model's "look before you act" behaviour still hold when what it knows comes from a camera?

## Setup (`thor/hidden3d.py`)

**Tasks.**
1. Start from the symbolic hidden test tasks (`data/hidden/test.jsonl`), plus 1,500 more with test-split phrasings (seed 403).
2. Fit each task to an iTHOR room that has every object, place and container the task depends on. Distractors the room lacks are dropped.
3. Keep a task only if it keeps its label in the symbolic world after this reduction.
4. Since THOR accepts only cookware on a burner, tasks whose plans put anything else there are dropped.
5. Keep up to 50 per family.

**The room.**
- Arranged to match the task, with objects not in the task disabled.
- The robot starts at its location, facing it.

**What the robot knows.** It comes from THOR's visibility flags, using the controller's 1.5 m visibility distance:
- a place counts as seen when one of its receptacles is visible;
- the stove's state is known when a burner or knob is visible;
- a container's contents are known when it is open and visible;
- everything else is unknown in the prompt.

What the robot knows is tracked per place, not per object, as in the symbolic track. The report measures how often an object at a seen place was itself in view.

**look** walks to the place's viewpoint, then approaches anything there the camera missed: an open container, or a stove knob. Then it reads the camera again. Every other step also runs in THOR.

**Labels.**
- For each task, the gold policy plays it first with the same camera. That fixes the right final decision and how many looks it needs.
- The gold policy's camera mode also looks for a person it must reach, and looks into an unseen place before its plan goes there. This mode is off for every symbolic dataset.
- Tasks the gold policy cannot finish are dropped, and the reasons are counted.

**Models.**
- v11 (the release) and v13-SFT (trained with the partly seen world model; not adopted).
- v14 too, if it exists on the box.
- Each model also runs the same tasks with the symbolic track's random view, for comparison.

## Reported

- Success, final decision, gambles on an unknown stove, rule violations, and over- and under-looking, by family.
- Failures of THOR steps, and the goal checked in THOR's own object state.
- Camera coverage.
- How many labels change from the symbolic ones.

## What is not real

- Perception is THOR's own visibility, not a vision model: this isolates the "unknown" part.
- People are markers.
- Grasping is attach-to-hand.
