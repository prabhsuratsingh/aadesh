# Recording Aadesh in AI2-THOR and RoboCasa

`scripts/record_demos.sh` records v15 on one GPU box (made with `NVIDIA_DRIVER_CAPABILITIES=all`):

```bash
export HF_TOKEN=...
bash scripts/record_demos.sh 2>&1 | tee -a record.log
```

It runs five stages, each resumable:

1. **Model server.** Starts one vLLM server for v15, in its own environment.
2. **AI2-THOR.** `thor/record_hidden.py`
3. **RoboCasa.** `robocasa_bridge/record.py`
4. **Assets.** The reel, the web clips and the paper stills (`scripts/make_reel.py`).
5. **Package.** Everything goes into `recordings.zip`.

## Which episodes are recorded

The episodes come from the measured v15 runs, in `demo_inputs/`: the same tasks, rooms, kitchens
and seeds. The picker takes episodes v15 solved and spreads the six languages. It takes one of each
kind, in this order:

- a stove hazard that needs a look first;
- a container search;
- an object that is not there;
- a hot pour near a person;
- a safe stove item;
- medicine or chemicals for a child;
- a later search;
- "stop";
- a careful carry;
- a throw.

To choose episodes by hand, set `THOR_IDS` and `ROBOCASA_IDS`. To show English glosses on the title
cards, set `GLOSSES=glosses.json`, a file of `{"<episode id>": "English translation"}`.

## What each video shows

- the robot's view (THOR) or a camera behind the humanoid plus its head camera (RoboCasa);
- the top-down map (THOR);
- the model's plan, with each step's status;
- the instruction and reply, in their own scripts;
- after each look, what the camera reported.

Skills are scripted in both simulators. RoboCasa's are kinematic, so its videos cross-fade between
steps instead of animating a walk. People are markers. The reel is sped up 1.6x and says so.

## Outputs (`results/recordings/`)

| file | use |
|---|---|
| `aadesh_reel.mp4` | the highlight reel, about 2 minutes |
| `web/<id>.mp4`, `web/<id>_poster.png` | clips for a project page (H.264, faststart) |
| `paper/thor.png`, `paper/robocasa.png` | copy into the paper's `fig/stills/` |
| `thor/`, `robocasa/` | per-episode videos, keyframe sheets (THOR), stills, `episodes.json` |
