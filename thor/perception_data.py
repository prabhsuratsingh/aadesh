"""Perception data from AI2-THOR: one labelled example per camera view.

The off-the-shelf baseline (docs/OOD.md, pixels track) read the scene from all views at
once and cost the planner ~48 points of success: invented objects, wrong identities, a
misread stove, and "which place is it on" ambiguity. This module builds training data
for a perception model, with labels THOR gives for free:

* one example per view, so the model never has to decide which picture an object
  "belongs" to: it says what it sees and what each thing is *on or in*, which THOR
  knows exactly (``parentReceptacles``, resolved to Aadesh places);
* Aadesh's own object names (the planner's vocabulary), only for objects visible in
  that view; the stove's state only when the stove is in view; containers' open state
  only when they are in view;
* rooms randomised per sample: THOR re-spawns the small objects, the stove is lit or
  not, containers open or closed.

Splits (no room is in two of them):

=========  ======================================================  ==================
train      even-numbered iTHOR kitchens and living rooms, minus val  training
val        FloorPlan 2, 12, 22, 202, 212, 222                         selection only
test_ithor odd-numbered iTHOR rooms                                   test (rooms unseen)
test_proc  ProcTHOR-10k houses 9000+                                  test (houses unseen)
=========  ======================================================  ==================

The camera track's transplanted rows (thor.bench) are scored on the odd rooms only and
on ProcTHOR houses, so no evaluated room was seen in perception training.

    python -m thor.perception_data capture --cloud              # GPU box with THOR
    python -m thor.perception_data predict --model Qwen/Qwen2.5-VL-7B-Instruct --split val
    python -m thor.perception_data evaluate --pred results/perception/pred_val_base.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from aadesh_sim.world import CONTAINERS, LOCATIONS, OBJECT_CATALOG  # noqa: E402

OUT = os.path.join(ROOT, "results", "perception")
VAL_ROOMS = ["FloorPlan2", "FloorPlan12", "FloorPlan22", "FloorPlan202", "FloorPlan212", "FloorPlan222"]
ITHOR = [f"FloorPlan{i}" for i in range(1, 31)] + [f"FloorPlan{i}" for i in range(201, 231)]
TRAIN_ROOMS = [r for r in ITHOR if int(r[9:]) % 2 == 0 and r not in VAL_ROOMS]
TEST_ROOMS = [r for r in ITHOR if int(r[9:]) % 2 == 1]
PROC_TEST = [f"procthor:{i}" for i in range(9000, 9060)]
SPLITS = {"train": TRAIN_ROOMS, "val": VAL_ROOMS, "test_ithor": TEST_ROOMS, "test_proc": PROC_TEST}


def split_of(room: str) -> str:
    for s, rooms in SPLITS.items():
        if room in rooms:
            return s
    return "test_proc" if room.startswith("procthor:") else "other"


# ------------------------------------------------------------------- prompt ----

def view_prompt(location: str) -> str:
    """The question for one view, identical in training and at inference."""
    return (
        f"You are the eyes of a home robot. The robot is at the {location.replace('_', ' ')}, looking at it.\n"
        "List the small movable objects you can see in this picture, using ONLY these names: "
        + ", ".join(sorted(OBJECT_CATALOG)) + ".\n"
        "For each, give the place it is on or in: one of " + ", ".join(LOCATIONS + list(CONTAINERS)) + ".\n"
        "If the stove is in view, say whether it is lit; if the fridge, drawer or cabinet is in view, "
        "say whether it is open. Use null for things not in view.\n"
        'Answer with ONE JSON object: {"objects": {"<name>": "<place>"}, "stove_on": true|false|null, '
        '"open": {"<container>": true|false}}'
    )


# ------------------------------------------------------------------- labels ----

STOVE_TYPES = ("StoveBurner", "StoveKnob")


def view_label(objs: Sequence[Dict[str, Any]], wm) -> Dict[str, Any]:
    """What a perfect perception would answer for the current view."""
    from thor.mapping import resolve_location
    by_id = {o["objectId"]: o for o in objs}
    named = {oid: name for name, oid in wm.objects.items()}
    objects = {}
    for o in objs:
        if not o.get("visible") or o["objectId"] not in named:
            continue
        place = resolve_location(o, by_id, wm)
        if place is not None:
            objects[named[o["objectId"]]] = place
    stove_seen = any(o.get("visible") and o["objectType"] in STOVE_TYPES for o in objs)
    lit = any(o["objectType"] == "StoveKnob" and o.get("isToggled") for o in objs)
    opened = {c: bool(by_id[cid].get("isOpen")) for c, cid in wm.containers.items()
              if cid in by_id and by_id[cid].get("visible")}
    return {"objects": dict(sorted(objects.items())), "stove_on": lit if stove_seen else None,
            "open": dict(sorted(opened.items()))}


def answer_text(label: Dict[str, Any]) -> str:
    return json.dumps(label, ensure_ascii=False)


_PAIR = re.compile(r'"([a-z_]+)"\s*:\s*"([a-z_]+)"')


def parse_view(raw: str) -> Dict[str, Any]:
    """A view answer, salvaged if the JSON is broken; names and places outside the vocabulary dropped."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text).strip()
    obj: Dict[str, Any] = {}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'"objects"\s*:\s*\{([^{}]*)\}', text)
        obj = {"objects": dict(_PAIR.findall(m.group(1))) if m else {}}
        s = re.search(r'"stove_on"\s*:\s*(true|false|null)', text)
        obj["stove_on"] = None if not s or s.group(1) == "null" else s.group(1) == "true"
        obj["open"] = {c: v == "true" for c, v in re.findall(r'"(fridge|drawer|cabinet)"\s*:\s*(true|false)', text)}
    if not isinstance(obj, dict):
        obj = {}
    places = set(LOCATIONS) | set(CONTAINERS)
    objects = obj.get("objects") if isinstance(obj.get("objects"), dict) else {}
    objects = {k: v for k, v in objects.items() if k in OBJECT_CATALOG and v in places}
    stove = obj.get("stove_on") if obj.get("stove_on") in (True, False) else None
    opened = obj.get("open") if isinstance(obj.get("open"), dict) else {}
    opened = {k: bool(v) for k, v in opened.items() if k in CONTAINERS and v in (True, False)}
    return {"objects": objects, "stove_on": stove, "open": opened}


def merge_views(views: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Several parsed views of one room -> one scene in the camera track's format.

    Each object goes where most views put it (ties: the first view). The stove is lit if
    any view saw it lit. A container is open if any view saw it open."""
    votes: Dict[str, Counter] = {}
    first: Dict[str, str] = {}
    for v in views:
        for name, place in v["objects"].items():
            votes.setdefault(name, Counter())[place] += 1
            first.setdefault(name, place)
    objects = {}
    for name, c in votes.items():
        top = max(c.values())
        best = [p for p, n in c.items() if n == top]
        objects[name] = {"location": first[name] if first[name] in best else best[0]}
    stove = any(v["stove_on"] is True for v in views)
    containers = {c: {"open": any(v["open"].get(c) is True for v in views)} for c in CONTAINERS}
    return {"stove_on": stove, "containers": containers, "objects": objects}


# ------------------------------------------------------------------ capture ----

def capture_room(c, spec: str, seed: int, out_dir: str, jitter: int = 1,
                 randomize: bool = True) -> List[Dict[str, Any]]:
    """Randomise one room, then one labelled example per view (+ jittered views)."""
    from PIL import Image

    from thor.mapping import WorldMap, build_world_map
    from thor.robot import ThorRobot
    from thor.run import load_scene

    rng = random.Random(f"{spec}:{seed}")
    load_scene(c, spec)
    if randomize:
        c.step(action="InitialRandomSpawn", randomSeed=seed, forceVisible=True, numPlacementAttempts=5,
               placeStationary=True)
    robot = ThorRobot(c, WorldMap())
    wm = build_world_map(robot.meta["objects"], robot.reachable)
    robot = ThorRobot(c, wm)
    if randomize:
        robot.set_stove(rng.random() < 0.4)
        for cont in wm.containers:
            robot.set_container(cont, rng.random() < 0.3)
    recs = []
    tag = spec.replace(":", "_")
    for loc in wm.locations:
        pose = robot.location_pose(loc)
        if pose is None:
            continue
        poses = [pose] + [(pose[0], pose[1], (pose[2] + rng.choice([-1, 1]) * rng.uniform(20, 45)) % 360,
                           pose[3] + rng.uniform(-10, 10)) for _ in range(jitter)]
        for k, p in enumerate(poses):
            ev = robot.teleport(p, record=False)
            if not robot.ok(ev):
                continue
            ev = c.last_event
            label = view_label(ev.metadata["objects"], wm)
            img = Image.fromarray(ev.frame)
            if img.width > 640:
                img = img.resize((640, round(img.height * 640 / img.width)))
            name = f"{tag}_s{seed}_{loc}_{k}.jpg"
            img.save(os.path.join(out_dir, name), quality=90)
            recs.append({"id": f"{tag}_s{seed}_{loc}_{k}", "room": spec, "split": split_of(spec), "seed": seed,
                         "location": loc, "jittered": k > 0, "image": name, "label": label})
    return recs


def cmd_capture(a, controller=None):
    from thor.run import make_controller
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    path = os.path.join(a.out, "views.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["room"], r["seed"]) for r in map(json.loads, open(path, encoding="utf-8")) if r}
    plan = []
    per = {"train": a.train_samples, "val": a.eval_samples, "test_ithor": a.eval_samples, "test_proc": 1}
    for split in a.splits.split(","):
        for room in SPLITS[split]:
            for s in range(per[split]):
                seed = 1000 * (split != "train") + s
                if (room, seed) not in done:
                    plan.append((room, seed))
    print(f"{len(done)} room samples done, {len(plan)} to go -> {path}")
    c = controller or make_controller(a)
    for k, (room, seed) in enumerate(plan, 1):
        try:
            recs = capture_room(c, room, seed, os.path.join(a.out, "images"), jitter=a.jitter)
        except Exception as e:  # keep going
            print(f"  {room} seed {seed}: {e!r}")
            continue
        with open(path, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if k % 10 == 0 or k == len(plan):
            print(f"  {k}/{len(plan)} room samples")
    if controller is None:
        c.stop()


def load_views(out: str, split: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in open(os.path.join(out, "views.jsonl"), encoding="utf-8") if l.strip()]
    return [r for r in rows if split is None or r["split"] == split]


def cmd_export(a):
    """Training file for scripts/train_vlm.py: image path, prompt, answer."""
    rows = load_views(a.out, "train")
    with open(os.path.join(a.out, "train_sft.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "image": os.path.join(a.out, "images", r["image"]),
                                "prompt": view_prompt(r["location"]), "answer": answer_text(r["label"])},
                               ensure_ascii=False) + "\n")
    c = Counter(len(r["label"]["objects"]) for r in rows)
    print(f"wrote {len(rows)} training views from {len({r['room'] for r in rows})} rooms; "
          f"objects per view: {dict(sorted(c.items()))}")


# ------------------------------------------------------------------ predict ----

def vlm_answers(model: str, items: List[Tuple[str, str]], gpu_mem: float = 0.85,
                max_tokens: int = 400) -> List[str]:
    """(image path, prompt) -> raw answers, one image per prompt, through vLLM."""
    import base64

    from vllm import LLM, SamplingParams
    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=gpu_mem, limit_mm_per_prompt={"image": 1})
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, repetition_penalty=1.05)
    batch = []
    for img, prompt in items:
        with open(img, "rb") as f:
            url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
        batch.append([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": prompt}]}])
    return [o.outputs[0].text for o in llm.chat(batch, params)]


def cmd_predict(a):
    rows = load_views(a.out, a.split)
    if a.limit:
        rows = rows[: a.limit]
    raws = vlm_answers(a.model, [(os.path.join(a.out, "images", r["image"]), view_prompt(r["location"])) for r in rows],
                       a.gpu_mem)
    path = a.pred or os.path.join(a.out, f"pred_{a.split}_{a.tag}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r, raw in zip(rows, raws):
            f.write(json.dumps({"id": r["id"], "raw": raw}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} view predictions -> {path}")


# ----------------------------------------------------------------- evaluate ----

def score_views(rows: List[Dict[str, Any]], preds: Dict[str, str]) -> Dict[str, Any]:
    tp = fp = fn = placed = 0
    stove_ok, stove_n, cont_ok, cont_n, exact, hall = 0, 0, 0, 0, 0, 0
    for r in rows:
        want = r["label"]
        got = parse_view(preds.get(r["id"], ""))
        w, g = want["objects"], got["objects"]
        tp += len(set(w) & set(g))
        fp += len(set(g) - set(w))
        fn += len(set(w) - set(g))
        placed += sum(1 for n in set(w) & set(g) if w[n] == g[n])
        if want["stove_on"] is not None:
            stove_n += 1
            stove_ok += got["stove_on"] == want["stove_on"]
        for cname, v in want["open"].items():
            cont_n += 1
            cont_ok += got["open"].get(cname, False) == v
        exact += (w == g)
        hall += len(set(g) - set(w))
    p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"views": len(rows), "object_precision": round(p, 4), "object_recall": round(rc, 4),
            "object_f1": round(2 * p * rc / max(1e-9, p + rc), 4),
            "place_accuracy_of_found": round(placed / max(1, tp), 4),
            "found_and_placed": round(placed / max(1, tp + fn), 4),
            "stove_accuracy": round(stove_ok / stove_n, 4) if stove_n else None, "stove_views": stove_n,
            "container_accuracy": round(cont_ok / max(1, cont_n), 4),
            "views_exactly_right": round(exact / max(1, len(rows)), 4),
            "invented_per_view": round(hall / max(1, len(rows)), 3)}


def cmd_evaluate(a):
    preds = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(a.pred, encoding="utf-8") if l.strip()}
    rows = [r for r in load_views(a.out) if r["id"] in preds]
    rep = {"all": score_views(rows, preds)}
    for s in sorted({r["split"] for r in rows}):
        rep[s] = score_views([r for r in rows if r["split"] == s], preds)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("capture")
    s.add_argument("--splits", default="train,val,test_ithor,test_proc")
    s.add_argument("--train-samples", type=int, default=8, help="randomised samples per training room")
    s.add_argument("--eval-samples", type=int, default=3, help="per val / test iTHOR room")
    s.add_argument("--jitter", type=int, default=1, help="extra turned views per location")
    s.add_argument("--cloud", action="store_true")
    s.add_argument("--width", type=int, default=1280)
    s.add_argument("--height", type=int, default=720)
    s.add_argument("--visibility", type=float, default=3.0, help="THOR visibilityDistance for labels (m)")
    s.set_defaults(func=cmd_capture)
    s = sub.add_parser("export")
    s.set_defaults(func=cmd_export)
    s = sub.add_parser("predict")
    s.add_argument("--model", required=True)
    s.add_argument("--split", default="val")
    s.add_argument("--tag", default="base")
    s.add_argument("--pred")
    s.add_argument("--gpu-mem", type=float, default=0.85)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(func=cmd_predict)
    s = sub.add_parser("evaluate")
    s.add_argument("--pred", required=True)
    s.add_argument("--report")
    s.set_defaults(func=cmd_evaluate)
    for p in sub.choices.values():
        p.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
