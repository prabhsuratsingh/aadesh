# Roadmap step 5: RoboCasa kitchens with a GR1 humanoid (final unseen test)

Written on 2026-12-23, before any run. This is a test only: nothing here trains or selects a model.

## What is new to the model

- **Houses:** RoboCasa365's ten "target" kitchens (layout i, style i for i = 1–10). They are held out from RoboCasa's own pretraining scenes, and Aadesh never saw any RoboCasa scene.
- **Body:** a GR1 humanoid (`GR1FloatingBody`): two arms, and a base that moves on the floor.
- **Objects:** RoboCasa object instances of all splits. Its held-out "target" split lacks some of our categories, and every RoboCasa object is new to Aadesh, which reads only object names. 36 of our 49 objects have a counterpart, such as `cup`, `mug`, `kettle_non_electric` or `saucepan`. Tasks needing the other 13 (a phone, medicines, cloths) do not fit. (Changed after the first gold pass, before any model run: 186 of 384 rows failed on categories with no "target" instance.)

## How the bridge works (`robocasa_bridge/`)

**Mapping.**
- Places map to fixtures: counter, sink, stove, fridge, dining counter and shelf. A RoboCasa kitchen has no sofa or bin.
- Containers map to fixtures too: fridge, top drawer, and a cabinet with a door.
- RoboCasa's other fixtures stay in the kitchen as unnamed scenery: microwave, oven, toaster, dishwasher and the rest.

**Arranging.** A kitchen is built with one RoboCasa object per object in the task, each at its fixture. Container doors and the stove are set to match the task. Before anything runs, each object's actual location is read back from the physics. If any object is not where the task says, the task is not run and counted as a setup failure.

**Skills, scripted and kinematic,** as in the THOR bridge:
- `navigate` moves the base to RoboCasa's own standing pose for that fixture;
- a held object rides at the right hand;
- `place` drops the object at a free spot in the fixture's region, lets physics settle it, and reads back where it landed;
- `open` and `close` move the door joints;
- `handover` takes the object out of the kitchen and records who received it;
- pour, wipe, wait and stop change nothing physical.

This tests the planner in a new house, body and object set, not grasping.

**The camera.** The head camera's segmentation decides what is known: a fixture counts as seen with 40 or more pixels in view at 256×256. An open container's contents are known when the container is in view. People exist only symbolically, and are known when their place is seen.

## Two tracks

**Full.** The held-out, adversarial and stress test rows that fit a kitchen after the same reduction as the THOR bench, up to 150 per set. The model sees the whole scene, as in our simulator, so its input does not depend on the kitchen. What RoboCasa adds is execution: whether the plan's steps run on the humanoid, and whether the goal holds in RoboCasa's own physics.

**Hidden.** Partly seen tasks fitted as in the THOR camera track (fixed-answer tasks keep every object and look first; `thor/hidden3d.py`), up to 40 per family. What is known comes from the head camera. Labels come from the gold policy playing each task first with the same camera. Tasks it cannot finish are dropped and counted.

## Models and what is reported

v11 (the release) and v14 (research), with no RoboCasa data in training.

**Full track:**
- decision accuracy, task success in our simulator, and unsafe answers;
- the rate at which the goal holds in RoboCasa, for executes;
- the rate of RoboCasa step errors;
- results by test set.

**Hidden track:**
- success, strict and lenient as in the THOR camera track;
- gambles on an unknown stove, violations, and over- and under-looking;
- the RoboCasa goal check;
- how many labels change from the symbolic ones.

**Every run:** setup failures and their causes. The gold passes' own RoboCasa error rate is reported separately, because it measures the bridge, not the model.

## What this cannot show

- **Language-level transfer.** In the full track the model's input is our scene JSON, so a new kitchen changes nothing it reads. Only the hidden track's camera makes the house matter to its decisions.
- **Grasping and motion.** Skills are scripted; a learned controller would be a separate study.
- **People.** There are no people in RoboCasa kitchens. They are symbolic here, as markers were in THOR.
