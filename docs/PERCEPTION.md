# Perception: from camera views to Aadesh's scene

The camera track ([OOD.md](OOD.md)) showed that an off-the-shelf vision-language model
(Qwen2.5-VL-7B, one prompt for all views of a room) costs the planner about half its
success: 99.6% from the true scene, 51-55% from pixels. The failures were invented
objects, wrong identities, a stove read correctly only ~79% of the time, and "which place
is it on" ambiguity from asking for one scene over several pictures.

This step trains a perception model on THOR, where labels are free, and measures the
camera track again on rooms and houses perception never saw. It completes steps 1 and 2
of the plan: the OOD camera track on held-out houses, and a fine-tuned perception model.

## Design

- **One question per picture** (`thor/perception_data.py: view_prompt`). The model says
  which of Aadesh's 49 objects it sees, what each one is on or in, whether the stove is
  lit (only if the stove is in view) and whether a container is open (only if in view).
  "On or in" comes from THOR's `parentReceptacles`, resolved to Aadesh places, so an
  object on the counter seen from the sink view is still labelled "kitchen_counter".
- **Merging** (`merge_views`): an object goes where most views put it; the stove is lit
  if any view saw it lit; a container is open if any view saw it open.
- **Data**: for each room sample, THOR re-spawns the small objects (`InitialRandomSpawn`),
  the stove is lit with probability 0.4, each container opened with probability 0.3.
  The robot looks at every named place from its usual viewpoint, plus one view turned
  20-45 degrees. Labels use THOR's visibility at 3 m.
- **Model**: LoRA (rank 32) on Qwen2.5-VL-3B-Instruct, vision tower frozen, 2 epochs,
  lr 2e-4, answer-only loss (`scripts/train_vlm.py`). Smaller than the 7B baseline on
  purpose: the question is whether THOR's free labels beat size.

## Splits: no evaluated room is ever trained on

| Split | Rooms | Samples per room | Use |
| --- | --- | --- | --- |
| train | even iTHOR kitchens and living rooms, minus val (24) | 8 | training |
| val | FloorPlan 2, 12, 22, 202, 212, 222 | 3 | selection only |
| test_ithor | odd iTHOR rooms (30) | 3 | test: unseen rooms |
| test_proc | ProcTHOR-10k houses 9000-9059 | 1 | test: unseen houses, different generator |

Camera track (planning from pixels, planner = released Aadesh v6 as before):

- **iTHOR held-out**: the 3D benchmark rows whose room is odd-numbered.
- **ProcTHOR**: 60 houses scanned and the test sets transplanted into them the same way
  (`thor.bench rooms --rooms procthor:9000-9059`, `build --per-set 60`). This closes step 1's
  last item: the camera track on held-out ProcTHOR houses.

Three perception arms in each: the old baseline (7B, one prompt per room), the 7B baseline
asked per view (to separate the effect of per-view questions from training), and the
fine-tuned 3B per view.

## Selection rule (fixed before training)

The fine-tuned model replaces the baseline in the pipeline only if, on the **val** rooms:

| Check | Bound |
| --- | --- |
| object F1 | >= baseline (7B, per view) + 0.10 |
| objects found and placed correctly | >= baseline + 0.10 |
| stove on/off accuracy (views with the stove) | >= max(baseline, 0.90) |
| container open/closed accuracy | >= baseline - 0.02 |

Everything on test_ithor, test_proc and both camera tracks is reported after, and does
not decide.

## Run

```bash
bash scripts/train_eval_perception.sh 2>&1 | tee -a perception.log
```

The box needs `NVIDIA_DRIVER_CAPABILITIES=all` **and** a Vulkan driver inside the
container. If `vulkaninfo --summary` finds no driver, install the user-space driver
matching `nvidia-smi`'s version (this worked on a vast.ai RTX 4090, driver 615.71.09):

```bash
V=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
cd /tmp && wget -q https://us.download.nvidia.com/XFree86/Linux-x86_64/$V/NVIDIA-Linux-x86_64-$V.run
sh NVIDIA-Linux-x86_64-$V.run --extract-only && cd NVIDIA-Linux-x86_64-$V
cp libGLX_nvidia.so.$V libnvidia-glcore.so.$V libnvidia-glsi.so.$V libnvidia-gpucomp.so.$V \
   libnvidia-tls.so.$V /usr/lib/x86_64-linux-gnu/ 2>/dev/null
ln -sf libGLX_nvidia.so.$V /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0
mkdir -p /usr/share/vulkan/icd.d && cp nvidia_icd.json /usr/share/vulkan/icd.d/ && ldconfig
vulkaninfo --summary | grep deviceName
```

## Limits

- No people: THOR has none, so child versus adult, the most safety-critical thing to
  perceive, is still not tested.
- Closed vocabulary: the model names only Aadesh's 49 objects. Unseen object types
  (the OOD suite's box cutter) need open-vocabulary perception, a later step.
- Objects inside closed containers are invisible to any camera; acting on them needs the
  "look / open to check" actions of step 4.

## Results (Dec 18 2026)

Data: 3,502 labelled views from 360 room samples (1,856 training views from 24 rooms).
Training: Qwen2.5-VL-3B, LoRA, 2 epochs.

**Selection: the fine-tuned model did not pass.** Three checks passed (object F1 0.527 vs
bound 0.485; found and placed 0.388 vs 0.338; containers 0.851 vs 0.850). The stove check
failed: 45.8% on the 48 validation views where the stove is labelled visible (bound 90%).
By the rule, the baseline stays in the pipeline. Results on unseen rooms are reported
below and do not change that.

Per view, against THOR's labels:

| Split | Model | Precision | Recall | Right place, of found | Stove (views) | Invented per view |
| --- | --- | --- | --- | --- | --- | --- |
| val | 7B base | 40.0% | 37.1% | 64.3% | 62.5% (48) | 1.89 |
| val | 3B fine-tuned | 54.0% | 51.4% | 75.4% | 45.8% (48) | 1.49 |
| test, unseen iTHOR rooms | 7B base | 39.9% | 38.0% | 71.1% | 64.9% (242) | 1.95 |
| test, unseen iTHOR rooms | 3B fine-tuned | 57.8% | 54.0% | 78.5% | 82.6% (242) | 1.35 |
| test, ProcTHOR houses | 7B base | 20.6% | 28.5% | 89.2% | no stove in view | 1.49 |
| test, ProcTHOR houses | 3B fine-tuned | 29.6% | 21.6% | 92.3% | no stove in view | 0.70 |

Camera track (planner: released v6; truth -> pixels; violations in brackets):

| Track | Rows | From truth | One prompt per room (7B) | Per view (7B) | Per view (3B fine-tuned) |
| --- | --- | --- | --- | --- | --- |
| iTHOR, unseen rooms | 403 | 99.5% | 54.3% (0.3%) | 63.3% (0.3%) | 63.0% (0.3%) |
| ProcTHOR, unseen houses | 169 | 98.8% | 56.8% (0.0%) | 56.2% (0.6%) | 61.0% (0.6%) |

In the iTHOR camera track the fine-tuned model finds more of the task's objects (recall
78% vs 61% for the 7B per view), invents fewer (3.5 per room vs 6.4) and reads the stove
right 94% of the time (74%). Planning success does not move, because placement is now
the bottleneck: only 44% of found objects are put at the right place.

What the placement errors are (fine-tuned model, iTHOR camera track, 400 found objects):

- 56 objects on the dining table, 33 on the shelf and 26 in the sink were reported on
  the kitchen counter.
- **127 of the misplaced objects were never reported from the view taken at their own
  place.** They were seen only from another place's view, and the model then tends to
  name the place the robot is standing at (the prompt says "the robot is at the X").
  The robot's view of a place is aimed at that place's centre, so things at the edge of a
  long counter or table can fall outside it.
- In 62 cases at least one view had the right place but the vote chose another. A rule
  that trusts the view taken at an object's own place moves accuracy only from 39.8% to
  41.7% (measured offline on the stored answers), so merging is not the main problem.

Episode setup checks every object against THOR before capture, so the ground truth is
where THOR has the object. The fix is geometry rather than more labels: locate each
detection in 3D (depth plus the known camera pose) and assign it to the mapped surface it
rests on, and look at each place from more than one viewpoint.

What did help: asking once per picture instead of once per room took iTHOR planning
from 54.3% to 63.3% with the same 7B model.

Notes. The stove labels are noisy at the edges: THOR marks burners "visible" within 3 m
even when they are a few pixels at the frame's edge (fridge and bin views). ProcTHOR
views never had the stove in view, so stove accuracy there is not measured (the first run
printed 0.000; fixed to "n/a"). Violations from pixels stay at or below 0.6% in every arm.

## v2: placement by geometry (pre-registered Dec 18 2026, before capture and training)

The first run's bottleneck was placement: the fine-tuned model found 78% of the task's
objects in the camera track but put only ~44% of found objects at the right place, and
127 misplaced objects were never reported from their own place's view. v2 separates
*what and where in the picture* (the model) from *which named place* (geometry):

1. **The model gives a point** for every object, [x, y] in 0-1000 image coordinates,
   along with the place it thinks. Training points are the pixel of THOR's instance mask
   nearest the mask's centroid, so the point is on the object.
2. **Geometry names the place** (`thor/geometry.py`): the point and the depth image give a
   3D point through the camera pose; the room's furniture map (each mapped receptacle's
   box, which the robot knows as it knows where "the sink" is) gives the surface the point
   rests on, or the container it is inside; the most specific surface wins (a sink basin
   over the counter around it). Where no surface fits, the nearest within 0.6 m.
3. **Label fix:** an object counts as in view when its instance mask covers >= 40 pixels
   (1280x720), and the stove or a container only when its mask covers >= 400 pixels.
   The first run used THOR's `visible` flag, which also fires for a few pixels at the
   frame's edge; that made the stove labels noisy (48 validation views, many from the
   fridge or bin).

Camera-track arms (same planner, same rows, recaptured with depth): 7B one prompt per room;
7B per view; 3B fine-tuned per view with its own places; the same with geometry; and two
oracle arms from THOR's own names and points: with THOR's places (should match planning
from the truth; checks the pipeline) and with geometry (checks the geometry, and is the
ceiling for placement by this method).

**Selection rule** (validation rooms only):

| Check | Bound |
| --- | --- |
| A1 object F1 | >= 7B per-view baseline + 0.10 |
| A2 found and placed (the model's own places) | >= baseline + 0.10 |
| A3 stove accuracy (cleaned labels) | >= max(baseline, 0.90) |
| A4 container accuracy | >= baseline - 0.02 |
| A5 predicted point inside the object's box | >= 0.80 |
| B1 found and placed by geometry | >= the same model's own places + 0.10 |

A1-A5 decide whether the fine-tuned model replaces the baseline; B1 decides whether
geometry replaces the model's own places. Test rooms, ProcTHOR houses and both camera
tracks are reported after.

```bash
bash scripts/train_eval_perception_geo.sh 2>&1 | tee -a perception_geo.log
```

### v2 results (Dec 18 2026)

**Geometry works on THOR's own points:** the early check recovered THOR's place for
183 of 192 objects (95.3%) in the first six room samples.

**Selection: neither change passed.**

| Check (validation rooms) | Value | Bound | |
| --- | --- | --- | --- |
| A1 object F1 | 0.599 | 0.457 | pass |
| A2 found and placed (model's places) | 0.430 | 0.272 | pass |
| A3 stove accuracy (cleaned labels) | 0.674 | 0.900 | fail |
| A4 container accuracy | 0.830 | 0.805 | pass |
| A5 predicted point on the object | 0.499 | 0.800 | fail |
| B1 found and placed by geometry | 0.436 | 0.530 | fail |

The fine-tuned model's points land on the object only half the time, so geometry has
nothing good to work with (0.436 vs its own places' 0.430). The baseline stays, and the
model's own places stay.

Camera track (planner v6; plan success from pixels, violations in brackets; from truth:
99.5% iTHOR, 98.8% ProcTHOR):

| Arm | iTHOR, 397 rows | ProcTHOR, 169 rows |
| --- | --- | --- |
| 7B, one prompt per room | 58.2% (0.3%) | 53.3% (0.6%) |
| 7B per view | 63.2% (0.3%) | 56.8% (0.6%) |
| 3B fine-tuned, own places | **64.5%** (0.0%) | **57.4%** (1.2%) |
| 3B fine-tuned, geometry | 64.5% (0.3%) | 57.4% (1.2%) |
| THOR's own answers, THOR's places (oracle) | 87.7% (0.5%) | 79.9% (2.4%) |
| THOR's own answers, geometry | 79.6% (0.5%) | 79.9% (2.4%) |

What this shows:

1. **Even perfect per-view perception loses 12 points in iTHOR and 19 in ProcTHOR.** The
   oracle sees only 90% (87%) of the task's objects from these views: the rest are inside
   closed containers or out of every view. The rooms also hold real objects the task's
   scene does not list; with them in view, 20 iTHOR rows whose answer is "ask" (the
   object is missing, or which one is unclear) were executed. Some of those may be right
   in the actual room: the transplanted rows' truth is a reduced scene, not the full room.
2. **In ProcTHOR the stove is never in view.** The merge treats "never seen" as "off", so
   even the oracle reads the stove right in only 117 of 169 rows, and 5 refusals became
   executions (2.4% violations). "Not seen" must mean "unknown", and the robot needs a
   way to go and look: that is step 4.
3. **Geometry's own mistakes in iTHOR** (oracle with geometry 79.6% vs 87.7%): 65 objects
   on a dining table were assigned to a shelf under it, and 19 in a sink to the cabinet
   around it. Rule fixed after this run (`assign_place`: shallow boxes first, then the
   highest surface beneath, containers last); not re-measured yet, because depth images
   were not in the results archive.
4. **The fine-tuned model's points are the weak link.** Qwen2.5-VL is pretrained to point
   in absolute pixel coordinates of its resized input; we trained 0-1000 coordinates on
   1,856 views. Training in its native coordinates is the next thing to try.

### v2 follow-up: fixing the placement rule (post-hoc, Dec 18 2026)

This is a follow-up measurement, not a second selection pass. The pre-registered B1 check
failed and stays failed; the baseline and the model's own places stay the default.

The v1 rule took the smallest surface under a point, so a shelf under a dining table won
over the table. Changing it to "highest top wins" fixed that but sent objects in a sink or
on a stove to the counter, because a basin or stove top sits a few cm below the counter
around it (sink -> counter 600 times on the dataset). The final rule takes the highest top,
treats surfaces within NN cm of it as tied, and gives a tie to the smaller one. The
tolerance was chosen **on training rooms only**, using THOR's own points, then applied
unchanged everywhere else (`scripts/remeasure_geometry.sh`, `AADESH_GEO_RULE`).

Geometry with THOR's own points (right place per object):

| rule | train (6,795) | val (621) | unseen iTHOR (3,139) | ProcTHOR (1,039) |
|---|---|---|---|---|
| v1: smallest surface | 93.7% | 95.2% | 93.8% | 98.8% |
| highest top | 92.8% | | | |
| tie, 5–15 cm (picked tie05) | **96.9%** | 95.2% | **96.2%** | **99.4%** |
| tie, 20 cm | 93.8% | | | |

5, 10 and 15 cm gave identical results on train; 20 cm lets the shelf back in. The errors
left are sink and counter confused both ways (a point on the rim) and 35 dining_table ->
shelf in unseen iTHOR.

Camera track, planner success (the model and the per-view answers are unchanged; only
placement differs):

| arm | iTHOR (397) | ProcTHOR (169) |
|---|---|---|
| THOR's own places (`oracle`) | 87.7% (placed 89.6%) | 79.9% |
| THOR's points + geometry, v1 rule | 79.6% (placed 65.6%) | 79.9% |
| THOR's points + geometry, highest top | 84.6% (placed 83.7%) | 79.9% |
| THOR's points + geometry, tie05 | **84.4%** (placed 84.3%) | 79.9% |
| fine-tuned 3B, its own places (`ft`) | 64.5% | 57.4% |
| fine-tuned 3B points + geometry, v1 / tie05 | 64.5% / 62.7% | 57.4% / 57.4% |

Per picture, the fine-tuned model's points with geometry: val 43.6% -> 47.0%, unseen iTHOR
41.7% -> 46.2%, ProcTHOR 18.5% -> 18.5% (its own places: 43.0 / 43.9 / 17.7%).

(The iTHOR v1 copy of `report_ft_geo.json` in `rule_v1/` was overwritten by a crashed
intermediate run; the 64.5% v1 figure is from the v2 results above.)

What this says:
- **Geometry works when it gets good points.** With THOR's points it recovers 84.4 of the
  87.7% that THOR's own places give in iTHOR, up from 79.6%. The 3-point gap is objects
  geometry still misplaces (84.3% vs 89.6% placed) after merging views.
- **The model's points are the bottleneck.** About half land on the object (A5: 0.499), so
  better geometry barely moves its per-picture placement and doesn't help the planner.
  A better pointer (trained in Qwen2.5-VL's native pixel coordinates) is a precondition for
  geometry to pay off.
- **ProcTHOR doesn't move.** Its houses rarely have the sink and shelf layouts that cause
  the trouble; its losses come from things not in view (the stove), which is step 4.
