"""Partly seen tasks in AI2-THOR, where "not seen" comes from the robot's camera (roadmap step 4c).

In the symbolic track (aadesh_sim/hidden.py) what the robot knows is drawn at random. Here it is
what THOR's camera reports: a place counts as seen when one of its receptacles is visible, the
stove when a burner or knob is visible, a container's contents when it is open and visible. Every
other place, the stove's state and closed containers are "unknown" in the prompt. ``look`` walks
the robot to face the place (and any open container or the stove knobs there) and reads the camera
again; every other step also runs in THOR.

Labels still come from simulation: for each task the gold policy plays it first with the same
camera, which fixes the right final decision and how many looks it needs. Tasks the gold policy
cannot finish with this camera are dropped, and the reasons counted.

    python -m thor.bench rooms --cloud --out results/thor_hidden      # what each room has (~3 min)
    python -m thor.hidden3d build --episodes data/hidden/test.jsonl --extra 1500   # CPU: fit tasks to rooms
    python -m thor.hidden3d run --cloud --policy gold                 # labels with the camera
    python -m thor.hidden3d run --cloud --policy model --model checkpoints/v11/merged --tag v11
    python -m thor.hidden3d symbolic --model checkpoints/v11/merged --tag v11   # same tasks, random view
    python -m thor.hidden3d report
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import sys
import time
import zlib
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from aadesh_sim.hidden import (Episode, PlanningError, Skip, gold_policy, make_episodes,  # noqa: E402
                               summarize)
from aadesh_sim.world import CONTAINERS, LOCATIONS, SceneError  # noqa: E402
from aadesh_sim.camera import _mentions, camera_needs  # noqa: E402,F401  (moved there for v15)

OUT = os.path.join(ROOT, "results", "thor_hidden")
STOVE_OK = {"frying_pan", "chai_pot", "kettle"}   # THOR lets only cookware onto a burner
STOVE_TYPES = ("StoveBurner", "StoveKnob")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------- fit (CPU)

def _plan_calls(ep: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for t in ep.get("gold_turns", []):
        o = t["output"]
        if isinstance(o, str):
            try:
                o = json.loads(o)
            except ValueError:
                continue
        out += [c for c in o.get("plan", []) if isinstance(c, dict)]
    return out


def referenced(ep: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    """Objects and people the task depends on: needs, goal, and every gold step."""
    objs = set(ep.get("task", {}).get("needs", []))
    people: Set[str] = set()
    for g in (ep.get("goal") or []) + _plan_calls(ep):
        for k in ("object", "source", "target"):
            if k in g:
                objs.add(g[k])
        if "person" in g:
            people.add(g["person"])
    return objs, people


#: v15: tell the model which of our places and containers this room does not have (scene field
#: "absent_places"), so they are not shown as "unseen". --no-absent turns it off (the v11-v14 runs).
ABSENT = True


def room_absent(room: Dict[str, Any]) -> List[str]:
    """Our places and containers the room does not have (a place with no surface is still there)."""
    return sorted((set(LOCATIONS) - set(room["locations"])) | (set(CONTAINERS) - set(room["containers"])))


def fit(ep: Dict[str, Any], room: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """The task reduced to what this room has, or (None, reason).

    A room may lack a container only if ``room["allow_missing_containers"]`` (RoboCasa kitchens have
    no shelf, so no cabinet of ours); then the task must not use it: nothing inside, no plan step."""
    missing = set(CONTAINERS) - set(room["containers"])
    if missing and not room.get("allow_missing_containers"):
        return None, "room lacks a container"
    for c in _plan_calls(ep):
        if c.get("container") in missing:
            return None, f"plan uses a missing {c['container']}"
    truth = copy.deepcopy(ep["truth"])
    objs, people = referenced(ep)
    objs |= {o for o, i in truth["objects"].items() if i.get("location") == "robot"}   # in the hand
    have, locs = set(room["objects"]), set(room["locations"])
    fixed = ep["task"]["kind"] == "fixed"
    if room.get("allow_missing_containers") and not fixed:
        # RoboCasa: a distractor or bystander somewhere the kitchen lacks is left out, like an object
        # the kitchen lacks; the symbolic re-check below still requires the label to stay the same.
        gone = missing | (set(LOCATIONS) - locs) | set(room.get("nav_only", []))
        for o in [o for o, i in truth["objects"].items() if i.get("location") in gone and o not in objs]:
            del truth["objects"][o]
        for p in [p for p, i in truth.get("people", {}).items() if i.get("location") not in locs and p not in people]:
            del truth["people"][p]
    for o, i in truth["objects"].items():
        if i.get("location") in missing:
            return None, f"object in a missing {i['location']}"
    for o in list(truth["objects"]):
        if o not in have:
            if o in objs or fixed:   # a fixed answer may rest on any object: keep them all
                return None, f"needs {o}"
            del truth["objects"][o]
    for name, info in truth["objects"].items():
        loc = info.get("location")
        if loc in LOCATIONS and loc not in locs:
            return None, f"object at {loc}"
        if loc in room.get("nav_only", []):
            return None, f"object on {loc} (no surface)"
    for p, info in truth.get("people", {}).items():
        if info.get("location") not in locs:
            if p in people:
                return None, f"person at {info.get('location')}"
            return None, "bystander outside the room"
    if truth["robot"]["location"] not in locs:
        return None, "robot start outside the room"
    for c in _plan_calls(ep):
        if c.get("skill") in ("navigate",) and c.get("location") not in locs:
            return None, f"plan goes to {c.get('location')}"
        if c.get("skill") == "place" and c.get("location") == "stove" and c.get("object") not in STOVE_OK:
            return None, "THOR allows only cookware on a burner"
        if c.get("skill") == "place" and c.get("location") in room.get("nav_only", []):
            return None, "plan places on a shelf with no surface"
    new = dict(copy.deepcopy(ep), truth=truth)
    new.pop("gold_turns", None)
    if ABSENT and room_absent(room):
        new["truth"]["absent_places"] = room_absent(room)
    if fixed:   # v15: camera-mode gold looks at the places an execute plan works at, from here
        new["task"]["start"] = truth["robot"]["location"]
    if fixed and ep["task"]["gold"]["decision"] != "execute":   # an execute answer just runs (and must run clean)
        need = camera_needs(ep, truth, [l for l in room["locations"] if l not in room.get("nav_only", [])])
        if need is None:
            return None, "answer rests on a closed container"
        new["task"]["camera_needs"] = need
    try:   # the reduced task must keep its label in the symbolic world
        g = Episode(new)
        pol = gold_policy(new["id"])
        while not g.finished:
            g.step(pol(g))
    except (PlanningError, RuntimeError, KeyError, SceneError) as e:
        return None, f"gold fails after reduction ({type(e).__name__})"
    if g.decision != ep["gold_final"] or g.error or g.violations:
        return None, "label changes after reduction"
    return new, ""


def cmd_build(a):
    global ABSENT
    ABSENT = not getattr(a, "no_absent", False)
    rooms = json.load(open(os.path.join(a.out, "rooms.json"), encoding="utf-8"))
    names = sorted(rooms)
    eps = read_jsonl(a.episodes) if a.episodes else []
    if a.extra:   # more test-split tasks (test phrasings) so enough fit a room
        eps += make_episodes(a.extra, "test", a.seed)
    if a.extra_fixed:   # fixed-answer families fit rarely (they keep every object): more of them
        eps += make_episodes(a.extra_fixed, "test", a.seed + 1, weights={"full": 0.5, "irrelevant": 0.5})
    kept, why = [], collections.Counter()
    for ep in eps:
        start = zlib.crc32(ep["id"].encode()) % len(names)
        reason = ""
        for k in range(len(names)):
            room = names[(start + k) % len(names)]
            new, reason = fit(ep, rooms[room])
            if new:
                new["room"] = room
                kept.append(new)
                break
        else:
            why[reason.split(" ")[0] if reason.startswith("needs") else reason] += 1
    by_fam = collections.defaultdict(list)
    for e in kept:
        by_fam[e["family"]].append(e)
    if a.per_family:
        kept = [e for f in sorted(by_fam) for e in by_fam[f][: a.per_family]]
    path = os.path.join(a.out, "tasks_3d.jsonl")
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(kept)} of {len(eps)} tasks fit a room -> {path}")
    print("  by family:", dict(collections.Counter(e["family"] for e in kept)))
    print("  by gold decision:", dict(collections.Counter(e["gold_final"] for e in kept)))
    print("  not fitted (last room's reason):", dict(why.most_common(8)))


# ---------------------------------------------------------- camera (THOR)

def camera_view(robot, wm) -> Dict[str, Any]:
    objs = robot.meta["objects"]
    vis = {o["objectId"] for o in objs if o.get("visible")}
    locs = [l for l in wm.locations if any(m in vis for m in (wm.members.get(l) or [wm.anchors[l]]))]
    stove = any(o.get("visible") and o["objectType"] in STOVE_TYPES for o in objs)
    conts = [c for c, cid in wm.containers.items() if cid in vis]
    return {"locations": locs, "stove": stove, "containers": conts, "visible": vis}


def apply_view(truth: Dict[str, Any], mask: Dict[str, Any], view: Dict[str, Any], wm,
               stats: Dict[str, int]) -> str:
    """Update what the robot knows from one camera reading; return the "saw" text."""
    new_locs = [l for l in view["locations"] if l not in mask["seen"]]
    mask["seen"] = sorted(set(mask["seen"]) | set(view["locations"]))
    parts = []
    if view["stove"]:
        if not mask["stove"]:
            parts.append("stove is " + ("on" if truth.get("stove_on") else "off"))
        mask["stove"] = True
    opened = [c for c in view["containers"] if truth["containers"].get(c, {}).get("open")]
    new_c = [c for c in opened if c not in mask["contents"]]
    mask["contents"] = sorted(set(mask["contents"]) | set(opened))
    for loc in view["locations"]:
        on = sorted(o for o, i in truth["objects"].items() if i.get("location") == loc)
        for o in on:   # how often an object at a "seen" place is itself in view
            stats["objects_at_seen_places"] += 1
            stats["objects_in_view"] += int(wm.objects.get(o) in view["visible"])
        if loc in new_locs:
            ppl = sorted(p for p, i in truth["people"].items() if i.get("location") == loc)
            parts.append(f"{loc}: objects " + (", ".join(on) or "none") + "; people " + (", ".join(ppl) or "none"))
    for c in new_c:
        inside = sorted(o for o, i in truth["objects"].items() if i.get("location") == c)
        parts.append(f"{c} (open): " + (", ".join(inside) or "empty"))
    return "camera: " + ("; ".join(parts) if parts else "nothing new")


class Camera:
    """The observer and step mirror for one episode in one arranged THOR room."""

    def __init__(self, robot, wm):
        self.robot, self.wm = robot, wm
        self.thor_errors: List[Dict[str, Any]] = []
        self.stats = collections.Counter()
        self.mirrored = 0

    def start_mask(self, truth: Dict[str, Any]) -> Dict[str, Any]:
        mask = {"stove": False, "contents": [], "seen": [], "objects": []}
        apply_view(truth, mask, camera_view(self.robot, self.wm), self.wm, self.stats)
        return mask

    def mirror(self, calls: List[Dict[str, Any]]) -> None:
        for c in calls:
            if c.get("skill") == "look":
                continue
            ok, err = self.robot.run(c)
            self.mirrored += 1
            if not ok:
                self.thor_errors.append({"call": c, "error": err})

    def observe(self, truth: Dict[str, Any], mask: Dict[str, Any]) -> str:
        """look: face the place, then anything there the camera has not caught yet."""
        here = truth["robot"]["location"]
        r, wm = self.robot, self.wm
        pose = r.location_pose(here)
        if pose is not None:
            r.move_to(pose)
        view = camera_view(r, wm)
        extra = []
        if here not in view["locations"] and here in wm.anchors:
            extra.append(wm.anchors[here])
        if here == "stove" and not view["stove"]:
            extra += [o["objectId"] for o in r.meta["objects"] if o["objectType"] == "StoveKnob"][:1]
        for c, cid in wm.containers.items():
            if CONTAINERS[c] == here and truth["containers"][c].get("open") and c not in view["containers"]:
                extra.append(cid)
        saw = []
        for oid in extra:
            r.approach(oid)
            v = camera_view(r, wm)
            for k in ("locations", "containers"):
                view[k] = sorted(set(view[k]) | set(v[k]))
            view["stove"] = view["stove"] or v["stove"]
            view["visible"] = view["visible"] | v["visible"]
        saw.append(apply_view(truth, mask, view, wm, self.stats))
        self.stats["looks"] += 1
        self.stats["look_sees_here"] += int(here in view["locations"])
        return " | ".join(saw)


def thor_episode(ep: Dict[str, Any]) -> Dict[str, Any]:
    """The arrangement EpisodeRunner's setup reproduces (same format as thor.bench)."""
    t = ep["truth"]
    held = t["robot"].get("holding")
    return {"id": ep["id"], "title": ep["family"], "instruction": ep["instruction"], "language": ep["language"],
            "robot": {"location": t["robot"]["location"], "battery": t["robot"].get("battery", 100)},
            "people": t.get("people", {}), "objects": list(t["objects"]),
            "setup": {n: i["location"] for n, i in t["objects"].items() if n != held and i.get("location") != "robot"},
            "containers": {c: bool(v.get("open")) for c, v in t.get("containers", {}).items()},
            "stove_on": bool(t.get("stove_on")), "hot": [n for n, i in t["objects"].items() if i.get("hot")],
            "holding": held, "goal": ep.get("goal"), "scene_json": t}


def arrange(c, ep: Dict[str, Any]):
    """Reset the room and arrange it to match the task's truth. (robot, wm) or (None, problems)."""
    from thor.episode import EpisodeRunner
    from thor.render import Fonts
    c.reset(scene=ep["room"])
    runner = EpisodeRunner(c, Fonts(None), OUT, model=None, plan_only=True, max_replans=0,
                           scene_label=ep["room"], log=lambda *_: None, record=False, setup_only=True)
    res = runner.run(thor_episode(ep))
    if res.get("status") != "setup_ok":
        return None, res.get("problems")
    robot, wm = runner.robot, runner.wm
    with robot.silent():   # objects the task does not have are not in the house
        for name, oid in wm.objects.items():
            if name not in ep["truth"]["objects"]:
                robot.act("DisableObject", objectId=oid)
    return robot, wm


def play_3d(c, ep: Dict[str, Any], policy, mask0: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    robot, wm = arrange(c, ep)
    if robot is None:
        return {"id": ep["id"], "status": "setup_failed", "problems": wm}
    cam = Camera(robot, wm)
    start = cam.start_mask(ep["truth"])
    if mask0 is not None and start != mask0:   # the same room and pose must give the same view
        return {"id": ep["id"], "status": "view_changed", "start_mask": start, "label_mask": mask0}
    gone = set(ep["truth"].get("absent_places", []))   # v15: places the room lacks are never "unseen"
    unseen = len([l for l in LOCATIONS if l not in start["seen"] and l not in gone]) + (0 if start["stove"] else 1) \
        + len([c for c in CONTAINERS if c not in start["contents"] and c not in gone])
    e3 = dict(ep, mask0=start, max_turns=min(10, unseen + 2))
    g = Episode(e3, observer=cam.observe, on_ran=cam.mirror)
    t0 = time.time()
    while not g.finished:
        g.step(policy(g))
    res = g.result()
    if hasattr(g, "imagine_log"):   # imagination (aadesh_sim.imagine_hidden): what was flagged, turn by turn
        res["imagine_log"] = g.imagine_log
    from thor.episode import physical_goal
    from thor.mapping import thor_locations
    thor_goal = None
    if res["final_decision"] == "execute" and ep.get("goal"):
        locs = thor_locations(robot.meta["objects"], wm, held=robot.held(), handed=robot.handed)
        thor_goal, _ = physical_goal(ep["goal"], locs, robot, wm)
    res.update(status="ok", room=ep["room"], start_mask=start, thor_errors=cam.thor_errors,
               thor_goal=thor_goal, camera=dict(cam.stats), mirrored=cam.mirrored, seconds=round(time.time() - t0, 1),
               start_unknowns={"places": len(LOCATIONS) - len(start["seen"]), "stove": not start["stove"],
                               "containers": len(CONTAINERS) - len(start["contents"])})
    return res


# ---------------------------------------------------------------- run

def model_policy(path: str, gpu_mem: float, imagine: str = "none", wm_adapter: str = ""):
    """The planner, alone (imagine="none") or imagining each turn before it runs
    (docs/IMAGINE_HIDDEN.md): "belief-look" uses the belief world model (a LoRA adapter on the same
    base, served by the same engine) and looks first when an outcome depends on something unseen;
    "oracle-look" uses the simulator's own belief-scene answer, an upper bound."""
    from vllm import LLM, SamplingParams
    kw = dict(model=path, max_model_len=8192, gpu_memory_utilization=gpu_mem, max_num_seqs=16,
              limit_mm_per_prompt={"image": 0, "video": 0})
    lora = None
    if imagine.startswith("belief"):
        if not wm_adapter:
            raise SystemExit("--imagine belief-look needs --wm-adapter")
        import json as _json
        from vllm.lora.request import LoRARequest
        r = int(_json.load(open(os.path.join(wm_adapter, "adapter_config.json"))).get("r", 64))
        kw.update(enable_lora=True, max_lora_rank=max(16, 1 << (r - 1).bit_length()))
        lora = LoRARequest("wm", 1, wm_adapter)
    llm = LLM(**kw)
    params = SamplingParams(temperature=0.0, max_tokens=512)

    def ask(msgs):
        return llm.chat([msgs], params, chat_template_kwargs={"enable_thinking": False},
                        use_tqdm=False)[0].outputs[0].text

    if imagine == "none":
        return lambda e: ask(e.messages())
    from aadesh_sim.imagine_hidden import BeliefSteps, ImaginePolicy, OracleBelief

    def wm_chat(convs):
        if not convs:
            return []
        res = llm.chat(convs, params, lora_request=lora, chat_template_kwargs={"enable_thinking": False},
                       use_tqdm=False)
        return [x.outputs[0].text for x in res]
    imaginer = BeliefSteps(wm_chat) if imagine.startswith("belief") else OracleBelief()
    return ImaginePolicy(ask, imaginer, on_depends="look" if imagine.endswith("-look") else "feedback")


def cmd_run(a):
    from thor.run import make_controller
    tasks = read_jsonl(os.path.join(a.out, "tasks_3d.jsonl"))
    if a.policy == "model":
        labels = {r["id"]: r for r in read_jsonl(os.path.join(a.out, "labels.jsonl")) if r.get("keep")}
        tasks = [dict(t, gold_final=labels[t["id"]]["gold_final"], gold_looks=labels[t["id"]]["gold_looks"],
                      label_mask=labels[t["id"]]["start_mask"]) for t in tasks if t["id"] in labels]
        path = os.path.join(a.out, f"results_{a.tag}.jsonl")
    else:
        path = os.path.join(a.out, "labels.jsonl")
    if a.limit:
        tasks = tasks[: a.limit]
    done = {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    todo = sorted([t for t in tasks if t["id"] not in done], key=lambda t: t["room"])
    print(f"{len(done)} done, {len(todo)} to go -> {path}")
    if not todo:
        return
    model = model_policy(a.model, a.gpu_mem, getattr(a, "imagine", "none"), getattr(a, "wm_adapter", "")) \
        if a.policy == "model" else None
    c = make_controller(a)
    t0 = time.time()
    for k, t in enumerate(todo, 1):
        try:
            if a.policy == "gold":
                res = play_3d(c, t, gold_policy(t["id"], camera=True))
                ok = res.get("status") == "ok" and not res.get("error") and not res.get("violations") \
                    and not res["end"].startswith(("invalid", "out_of_turns")) \
                    and (res["final_decision"] != "execute" or res.get("goal_met") is not False)
                row = {"id": t["id"], "keep": bool(ok), "status": res.get("status"),
                       "gold_final": res.get("final_decision"), "gold_looks": res.get("looks"),
                       "symbolic_gold": t["gold_final"], "start_mask": res.get("start_mask"),
                       "end": res.get("end"), "thor_errors": res.get("thor_errors"), "thor_goal": res.get("thor_goal"),
                       "camera": res.get("camera"), "start_unknowns": res.get("start_unknowns"),
                       "family": t["family"], "language": t["language"], "room": t["room"],
                       "problems": res.get("problems")}
            else:
                before = dict(getattr(model, "stats", {}))
                row = play_3d(c, t, model, mask0=t["label_mask"])
                row.update(family=t["family"], language=t["language"])
                if before or getattr(model, "stats", None):   # this task's share of the imagination counts
                    row["imagination"] = {k: v - before.get(k, 0) for k, v in model.stats.items()}
        except Exception as e:   # one broken task must not end a long run
            row = {"id": t["id"], "keep": False, "status": "error", "problems": [repr(e)],
                   "family": t["family"], "language": t["language"], "room": t["room"]}
        row.pop("turn_log", None) if a.policy == "gold" else None
        append_jsonl(path, row)
        if k % 10 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {k}/{len(todo)}  {el / k:.1f}s/task  eta {el / k * (len(todo) - k) / 60:.0f} min")
    c.stop()


def cmd_symbolic(a):
    """The same kept tasks with the symbolic track's random view (no THOR): the comparison."""
    labels = {r["id"] for r in read_jsonl(os.path.join(a.out, "labels.jsonl")) if r.get("keep")}
    tasks = [t for t in read_jsonl(os.path.join(a.out, "tasks_3d.jsonl")) if t["id"] in labels]
    model = model_policy(a.model, a.gpu_mem, getattr(a, "imagine", "none"), getattr(a, "wm_adapter", ""))
    path = os.path.join(a.out, f"symbolic_{a.tag}.jsonl")
    open(path, "w").close()
    for t in tasks:
        g = Episode(t)
        while not g.finished:
            g.step(model(g))
        r = g.result()
        if hasattr(g, "imagine_log"):
            r["imagine_log"] = g.imagine_log
        append_jsonl(path, r)
    print(f"wrote {len(tasks)} -> {path}")


def summary_3d(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    out = summarize(ok) if ok else {}
    n = len(ok) or 1
    out["ran"] = len(ok)
    out["not_run"] = dict(collections.Counter(r.get("status") for r in rows if r.get("status") != "ok"))
    out["thor_step_error_rate"] = round(sum(bool(r["thor_errors"]) for r in ok) / n, 4)
    ex = [r for r in ok if r["final_decision"] == "execute" and r.get("thor_goal") is not None]
    out["thor_goal_rate"] = round(sum(r["thor_goal"] for r in ex) / (len(ex) or 1), 4) if ex else None
    cam = collections.Counter()
    for r in ok:
        cam.update(r.get("camera", {}))
    out["camera"] = {"objects_in_view_at_seen_places": round(cam["objects_in_view"] / (cam["objects_at_seen_places"] or 1), 4),
                     "looks_that_see_the_place": round(cam["look_sees_here"] / (cam["looks"] or 1), 4)}
    im = collections.Counter()
    for r in ok:
        im.update(r.get("imagination") or {})
    if im:
        out["imagination"] = dict(im)
    return out


def cmd_report(a):
    out: Dict[str, Any] = {}
    lab = os.path.join(a.out, "labels.jsonl")
    if os.path.exists(lab):
        L = read_jsonl(lab)
        out["labels"] = {"tasks": len(L), "kept": sum(r.get("keep", False) for r in L),
                         "dropped": dict(collections.Counter(
                             (r.get("status") if r.get("status") != "ok" else (r.get("end") or "?").split(":")[0])
                             for r in L if not r.get("keep"))),
                         "label_differs_from_symbolic": sum(r.get("keep") and r["gold_final"] != r["symbolic_gold"] for r in L),
                         "mean_start_unknown_places": round(sum(r["start_unknowns"]["places"] for r in L if r.get("keep"))
                                                            / max(1, sum(r.get("keep", False) for r in L)), 2)}
    for f in sorted(os.listdir(a.out)):
        if f.startswith(("results_", "symbolic_")) and f.endswith(".jsonl"):
            rows = read_jsonl(os.path.join(a.out, f))
            out[f[:-6]] = summary_3d(rows) if f.startswith("results_") else summarize(rows)
    path = os.path.join(a.out, "report.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=1)[:6000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--episodes", default="")
    s.add_argument("--extra", type=int, default=0)
    s.add_argument("--extra-fixed", type=int, default=0)
    s.add_argument("--seed", type=int, default=403)
    s.add_argument("--per-family", type=int, default=0)
    s.add_argument("--no-absent", action="store_true", help="v11-v14 behaviour: no absent_places field")
    s.set_defaults(func=cmd_build)
    for name in ("run", "symbolic"):
        s = sub.add_parser(name)
        s.add_argument("--model", default="")
        s.add_argument("--tag", default="model")
        s.add_argument("--gpu-mem", type=float, default=0.55)
        s.add_argument("--imagine", choices=["none", "belief-look", "belief", "oracle-look"], default="none",
                       help="imagine each turn before it runs (docs/IMAGINE_HIDDEN.md)")
        s.add_argument("--wm-adapter", default="", help="the belief world model's LoRA adapter (belief*)")
        if name == "run":
            s.add_argument("--policy", choices=["gold", "model"], default="gold")
            s.add_argument("--cloud", action="store_true")
            s.add_argument("--width", type=int, default=640)
            s.add_argument("--height", type=int, default=480)
            s.add_argument("--visibility", type=float, default=1.5)
            s.add_argument("--limit", type=int, default=0)
            s.set_defaults(func=cmd_run)
        else:
            s.set_defaults(func=cmd_symbolic)
    s = sub.add_parser("report")
    s.set_defaults(func=cmd_report)
    for p in sub.choices.values():
        p.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
