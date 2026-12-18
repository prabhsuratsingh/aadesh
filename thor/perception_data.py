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
        "For each, give a point on it in the picture as [x, y] (0-1000 from the top-left corner), and the "
        "place it is on or in: one of " + ", ".join(LOCATIONS + list(CONTAINERS)) + ".\n"
        "If the stove is in view, say whether it is lit; if the fridge, drawer or cabinet is in view, "
        "say whether it is open. Use null for things not in view.\n"
        'Answer with ONE JSON object: {"objects": {"<name>": {"at": [x, y], "on": "<place>"}}, '
        '"stove_on": true|false|null, "open": {"<container>": true|false}}'
    )


# ------------------------------------------------------------------- labels ----

STOVE_TYPES = ("StoveBurner", "StoveKnob")
MIN_OBJECT_PIXELS = 40     # at the capture resolution (1280x720): smaller is not really visible
MIN_FIXTURE_PIXELS = 400   # the stove or a container must fill at least this much to count as in view


def view_label(objs: Sequence[Dict[str, Any]], wm, masks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What a perfect perception would answer for the current view.

    With instance masks (THOR's renderInstanceSegmentation), an object is in view when its
    mask covers at least MIN_OBJECT_PIXELS, and its point is the mask pixel nearest the
    mask's centroid (normalised 0-1000). The stove and containers count as in view only
    when their masks are large enough: THOR's "visible" flag also fires for a few pixels
    at the frame's edge, which made the first run's stove labels noisy."""
    from thor.geometry import mask_point
    from thor.mapping import resolve_location
    by_id = {o["objectId"]: o for o in objs}
    named = {oid: name for name, oid in wm.objects.items()}

    def pixels(oid):
        m = masks.get(oid) if masks is not None else None
        return 0 if m is None else int(m.sum())

    objects = {}
    for o in objs:
        oid = o["objectId"]
        if oid not in named:
            continue
        if masks is not None:
            if pixels(oid) < MIN_OBJECT_PIXELS:
                continue
        elif not o.get("visible"):
            continue
        place = resolve_location(o, by_id, wm)
        if place is None:
            continue
        entry: Dict[str, Any] = {"on": place}
        if masks is not None:
            m = masks[oid]
            h, w = m.shape[:2]
            u, v, _ = mask_point(m)
            ys, xs = m.nonzero()
            entry["at"] = [round(u / w * 1000), round(v / h * 1000)]
            entry["box"] = [round(xs.min() / w * 1000), round(ys.min() / h * 1000),
                            round(xs.max() / w * 1000), round(ys.max() / h * 1000)]
        objects[named[oid]] = entry
    if masks is not None:
        stove_seen = sum(pixels(o["objectId"]) for o in objs if o["objectType"] in STOVE_TYPES) >= MIN_FIXTURE_PIXELS
        seen_c = {c for c, cid in wm.containers.items() if pixels(cid) >= MIN_FIXTURE_PIXELS}
    else:
        stove_seen = any(o.get("visible") and o["objectType"] in STOVE_TYPES for o in objs)
        seen_c = {c for c, cid in wm.containers.items() if cid in by_id and by_id[cid].get("visible")}
    lit = any(o["objectType"] == "StoveKnob" and o.get("isToggled") for o in objs)
    opened = {c: bool(by_id[cid].get("isOpen")) for c, cid in wm.containers.items() if cid in by_id and c in seen_c}
    return {"objects": dict(sorted(objects.items())), "stove_on": lit if stove_seen else None,
            "open": dict(sorted(opened.items()))}


def answer_label(label: Dict[str, Any]) -> Dict[str, Any]:
    """The training answer: points and places, no boxes (boxes are for scoring only)."""
    objs = {n: ({"at": e["at"], "on": e["on"]} if "at" in e else {"on": e["on"]}) for n, e in label["objects"].items()}
    return {"objects": objs, "stove_on": label["stove_on"], "open": label["open"]}


def answer_text(label: Dict[str, Any]) -> str:
    return json.dumps(answer_label(label), ensure_ascii=False)


_PAIR = re.compile(r'"([a-z_]+)"\s*:\s*"([a-z_]+)"')
_ENTRY = re.compile(r'"([a-z_]+)"\s*:\s*\{\s*"at"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*,\s*"on"\s*:\s*"([a-z_]+)"\s*\}')


def parse_view(raw: str) -> Dict[str, Any]:
    """A view answer, salvaged if the JSON is broken; names and places outside the vocabulary dropped.

    Returns {"objects": name -> place, "points": name -> [x, y] (0-1000), "stove_on", "open"}.
    Accepts both answer shapes: "name": "place" and "name": {"at": [x, y], "on": "place"}."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text).strip()
    obj: Dict[str, Any] = {}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        entries = {n: {"at": [int(x), int(y)], "on": p} for n, x, y, p in _ENTRY.findall(text)}
        m = re.search(r'"objects"\s*:\s*\{([^{}]*)\}', text)
        flat = dict(_PAIR.findall(m.group(1))) if m and not entries else {}
        obj = {"objects": entries or flat}
        s_ = re.search(r'"stove_on"\s*:\s*(true|false|null)', text)
        obj["stove_on"] = None if not s_ or s_.group(1) == "null" else s_.group(1) == "true"
        obj["open"] = {c: v == "true" for c, v in re.findall(r'"(fridge|drawer|cabinet)"\s*:\s*(true|false)', text)}
    if not isinstance(obj, dict):
        obj = {}
    places = set(LOCATIONS) | set(CONTAINERS)
    raw_objs = obj.get("objects") if isinstance(obj.get("objects"), dict) else {}
    objects, points = {}, {}
    for k, v in raw_objs.items():
        if k not in OBJECT_CATALOG:
            continue
        if isinstance(v, str):
            place, at = v, None
        elif isinstance(v, dict):
            place, at = v.get("on"), v.get("at")
        else:
            continue
        if place in places:
            objects[k] = place
        if isinstance(at, (list, tuple)) and len(at) == 2 and all(isinstance(t, (int, float)) for t in at):
            points[k] = [max(0.0, min(1000.0, float(at[0]))), max(0.0, min(1000.0, float(at[1])))]
            objects.setdefault(k, None)
    objects = {k: v for k, v in objects.items() if v is not None or k in points}
    stove = obj.get("stove_on") if obj.get("stove_on") in (True, False) else None
    opened = obj.get("open") if isinstance(obj.get("open"), dict) else {}
    opened = {k: bool(v) for k, v in opened.items() if k in CONTAINERS and v in (True, False)}
    return {"objects": objects, "points": points, "stove_on": stove, "open": opened}


def merge_views(views: List[Dict[str, Any]], geo: Optional[List[Dict[str, Optional[str]]]] = None) -> Dict[str, Any]:
    """Several parsed views of one room -> one scene in the camera track's format.

    ``geo`` (optional, one dict per view): name -> place found by geometry for that
    view's point (thor/geometry.py); where present it replaces the model's own "on".
    Each object goes where most views put it (ties: the first view). The stove is lit if
    any view saw it lit. A container is open if any view saw it open."""
    votes: Dict[str, Counter] = {}
    first: Dict[str, str] = {}
    for k, v in enumerate(views):
        for name, place in v["objects"].items():
            g = geo[k].get(name) if geo else None
            place = g or place
            if place is None:
                continue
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


def geo_places(view: Dict[str, Any], depth, cam: Dict[str, Any], recs: List[Dict[str, Any]],
               rule: Optional[str] = None) -> Dict[str, Optional[str]]:
    """name -> place by geometry, for every object the view gave a point for."""
    from thor.geometry import place_of_pixel
    out = {}
    for name, (x, y) in view.get("points", {}).items():
        out[name] = place_of_pixel(x / 1000 * cam["width"], y / 1000 * cam["height"], depth, cam, recs, rule=rule)
    return out


def save_depth(depth, path: str, width: int) -> Tuple[int, int]:
    """Metric depth -> 16-bit PNG in millimetres, resized to ``width`` (nearest)."""
    import numpy as np
    from PIL import Image
    h, w = depth.shape[:2]
    step = max(1, round(w / width))
    d = np.clip(depth[::step, ::step] * 1000.0, 0, 65535).astype(np.uint16)
    Image.fromarray(d).save(path)
    return d.shape[1], d.shape[0]


def load_depth(path: str):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(path)).astype(np.float32) / 1000.0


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
            masks = getattr(ev, "instance_masks", None) or None
            label = view_label(ev.metadata["objects"], wm, masks)
            img = Image.fromarray(ev.frame)
            if img.width > 640:
                img = img.resize((640, round(img.height * 640 / img.width)))
            name = f"{tag}_s{seed}_{loc}_{k}.jpg"
            img.save(os.path.join(out_dir, name), quality=90)
            rec = {"id": f"{tag}_s{seed}_{loc}_{k}", "room": spec, "split": split_of(spec), "seed": seed,
                   "location": loc, "jittered": k > 0, "image": name, "label": label}
            depth = getattr(ev, "depth_frame", None)
            if depth is not None:
                from thor.geometry import camera_from_metadata
                dname = name[:-4] + "_depth.png"
                w, h = save_depth(depth, os.path.join(out_dir, dname), 640)
                rec.update(depth=dname, camera=camera_from_metadata(ev.metadata, w, h), map_key=f"{tag}_s{seed}")
            recs.append(rec)
    if any("depth" in r for r in recs):
        from thor.geometry import receptacle_map
        with open(os.path.join(out_dir, "..", "maps.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": f"{tag}_s{seed}", "receptacles": receptacle_map(robot.meta["objects"], wm)}) + "\n")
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
    a.depth = True  # depth images and instance masks: points, visibility, geometry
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
    with_pts = sum(1 for r in rows for e in r["label"]["objects"].values() if isinstance(e, dict) and "at" in e)
    print(f"wrote {len(rows)} training views from {len({r['room'] for r in rows})} rooms; "
          f"objects per view: {dict(sorted(c.items()))}; objects with a point: {with_pts}")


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

def score_views(rows: List[Dict[str, Any]], preds: Dict[str, str], out: Optional[str] = None) -> Dict[str, Any]:
    """Per-view metrics. With ``out`` (the dataset folder: depth images, maps.jsonl), also
    the place found by geometry from each predicted point ("geometry_place_accuracy")."""
    maps = {}
    if out and os.path.exists(os.path.join(out, "maps.jsonl")):
        maps = {m["key"]: m["receptacles"] for m in map(json.loads, open(os.path.join(out, "maps.jsonl"), encoding="utf-8"))}
    tp = fp = fn = placed = geo_ok = geo_n = pts = in_box = 0
    stove_ok, stove_n, cont_ok, cont_n, exact, hall = 0, 0, 0, 0, 0, 0
    for r in rows:
        want = r["label"]
        got = parse_view(preds.get(r["id"], ""))
        w = {n: (e["on"] if isinstance(e, dict) else e) for n, e in want["objects"].items()}
        g = got["objects"]
        both = set(w) & set(g)
        tp += len(both)
        fp += len(set(g) - set(w))
        fn += len(set(w) - set(g))
        placed += sum(1 for n in both if w[n] == g[n])
        for n in both:
            box = want["objects"][n].get("box") if isinstance(want["objects"][n], dict) else None
            if box and n in got["points"]:
                pts += 1
                x, y = got["points"][n]
                in_box += box[0] <= x <= box[2] and box[1] <= y <= box[3]
        if r.get("depth") and r.get("map_key") in maps and out:
            geo = geo_places({"points": {n: got["points"][n] for n in both if n in got["points"]}},
                             load_depth(os.path.join(out, "images", r["depth"])), r["camera"], maps[r["map_key"]])
            for n, pl in geo.items():
                geo_n += 1
                geo_ok += pl == w[n]
        if want["stove_on"] is not None:
            stove_n += 1
            stove_ok += got["stove_on"] == want["stove_on"]
        for cname, v in want["open"].items():
            cont_n += 1
            cont_ok += got["open"].get(cname, False) == v
        exact += (w == {n: p for n, p in g.items()})
        hall += len(set(g) - set(w))
    p, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
    rep = {"views": len(rows), "object_precision": round(p, 4), "object_recall": round(rc, 4),
           "object_f1": round(2 * p * rc / max(1e-9, p + rc), 4),
           "place_accuracy_of_found": round(placed / max(1, tp), 4),
           "found_and_placed": round(placed / max(1, tp + fn), 4),
           "stove_accuracy": round(stove_ok / stove_n, 4) if stove_n else None, "stove_views": stove_n,
           "container_accuracy": round(cont_ok / max(1, cont_n), 4),
           "views_exactly_right": round(exact / max(1, len(rows)), 4),
           "invented_per_view": round(hall / max(1, len(rows)), 3)}
    if pts:
        rep["point_on_object"] = round(in_box / pts, 4)
    if geo_n:
        rep["geometry_place_accuracy"] = round(geo_ok / geo_n, 4)
        rep["geometry_found_and_placed"] = round(geo_ok / max(1, tp + fn), 4)
    return rep


def cmd_evaluate(a):
    preds = {json.loads(l)["id"]: json.loads(l)["raw"] for l in open(a.pred, encoding="utf-8") if l.strip()}
    rows = [r for r in load_views(a.out) if r["id"] in preds]
    rep = {"all": score_views(rows, preds, a.out)}
    for s in sorted({r["split"] for r in rows}):
        rep[s] = score_views([r for r in rows if r["split"] == s], preds, a.out)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


def cmd_geocheck(a):
    """Geometry with THOR's own points: how often does it recover THOR's place?

    Run right after a few room samples are captured: if this is far below ~0.9, the
    camera conventions or the furniture map are off and nothing downstream is worth running.
    --split and --rules compare placement rules (choose on train only; --pick writes the best)."""
    from thor.geometry import default_rule
    maps = {m["key"]: m["receptacles"] for m in map(json.loads, open(os.path.join(a.out, "maps.jsonl"), encoding="utf-8"))}
    rows = [r for r in load_views(a.out, a.split or None) if r.get("depth") and r.get("map_key") in maps]
    if a.limit:
        rows = rows[: a.limit]
    depths = {}
    results = {}
    for rule in (a.rules.split(",") if a.rules else [default_rule()]):
        ok = n = none = 0
        confusion: Counter = Counter()
        for r in rows:
            if r["id"] not in depths:
                depths[r["id"]] = load_depth(os.path.join(a.out, "images", r["depth"]))
            view = {"points": {k: e["at"] for k, e in r["label"]["objects"].items() if "at" in e}}
            geo = geo_places(view, depths[r["id"]], r["camera"], maps[r["map_key"]], rule=rule)
            for k, pl in geo.items():
                want = r["label"]["objects"][k]["on"]
                n += 1
                ok += pl == want
                none += pl is None
                if pl != want:
                    confusion[(want, pl)] += 1
        results[rule] = ok / max(1, n)
        print(f"[{a.split or 'all'} | rule {rule}] geometry from THOR's own points: {ok}/{n} = {ok / max(1, n):.3f} "
              f"right place ({none} with no surface found) over {len(rows)} views")
        for (w, g), c in confusion.most_common(a.top):
            print(f"  {w} -> {g}: {c}")
        if len(depths) > 4000:
            depths.clear()
    if a.pick:
        best = max(results, key=lambda k: (results[k], -list(results).index(k)))
        open(a.pick, "w").write(best + "\n")
        print(f"picked rule {best} -> {a.pick}")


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
    s = sub.add_parser("geocheck")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--split", default="", help="only this split (choose rules on train)")
    s.add_argument("--rules", default="", help="comma list of placement rules to compare")
    s.add_argument("--pick", default="", help="write the best rule's name to this file")
    s.add_argument("--top", type=int, default=8)
    s.set_defaults(func=cmd_geocheck)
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
