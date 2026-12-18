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

## Results

Not run yet.
