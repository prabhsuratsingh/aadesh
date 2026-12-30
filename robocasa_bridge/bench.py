"""Roadmap step 5: Aadesh in RoboCasa kitchens with a GR1 humanoid, untrained on either.

Two tracks, both on RoboCasa's ten "target" kitchens (layout i, style i), with no training on them:
  full    held-out / adversarial / stress test rows that fit a kitchen; the model sees the whole scene
  hidden  partly seen tasks where "unknown" = not in the humanoid's head camera (as thor/hidden3d.py)

    python -m robocasa_bridge.probe                       # first: does every piece work on this box?
    python -m robocasa_bridge.bench rooms                 # what each kitchen has (~5 min)
    python -m robocasa_bridge.bench build                 # CPU: fit tasks to kitchens
    python -m robocasa_bridge.bench run --track full --policy gold
    python -m robocasa_bridge.bench run --track full --policy model --server http://127.0.0.1:8011 --tag v11
    python -m robocasa_bridge.bench run --track hidden --policy gold          # labels with the camera
    python -m robocasa_bridge.bench run --track hidden --policy model --tag v11
    python -m robocasa_bridge.bench report

Labels come from our simulator, never from RoboCasa. RoboCasa adds the new house, body and objects,
the arrangement check (did each object land where the task says?), and a physical goal check.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from aadesh_sim.world import CONTAINERS, LOCATIONS  # noqa: E402
from robocasa_bridge.mapping import OBJECT_CATS  # noqa: E402

OUT = os.path.join(ROOT, "results", "robocasa")
KITCHENS = [(i, i) for i in range(1, 11)]   # RoboCasa365's target kitchens
TEST_SETS = {"heldout": "test_heldout.jsonl", "adversarial": "test_adversarial.jsonl", "stress": "test_stress.jsonl"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def kname(ls) -> str:
    return f"L{ls[0]:03d}S{ls[1]:03d}"


# ------------------------------------------------------------------ rooms (box)

def cmd_rooms(a):
    from robocasa_bridge.env import fixture_inventory, make_env
    from robocasa_bridge.mapping import room_from_fixture_types
    rooms = {}
    for ls in KITCHENS:
        t0 = time.time()
        env = make_env(ls, None, seed=0)
        env.reset()
        inv = fixture_inventory(env)
        room = room_from_fixture_types(inv)
        room.update(layout_style=list(ls), fixtures=inv)
        rooms[kname(ls)] = room
        print(f"{kname(ls)}  {len(room['locations'])} places {room['locations']}  containers {room['containers']}"
              f"  ({time.time() - t0:.0f}s)")
        env.close()
    os.makedirs(a.out, exist_ok=True)
    json.dump(rooms, open(os.path.join(a.out, "rooms.json"), "w"), indent=1)
    print(f"wrote {a.out}/rooms.json")


# ------------------------------------------------------------------ build (CPU)

def _keep_mapped(row_or_truth: Dict[str, Any]) -> bool:
    objs = row_or_truth["objects"]
    return all(OBJECT_CATS.get(o) for o in objs)


def cmd_build(a):
    import thor.hidden3d as h3d
    from thor.hidden3d import fit, room_absent
    from aadesh_sim.validate import validate_example
    no_absent = getattr(a, "no_absent", False)
    h3d.ABSENT = not no_absent
    from thor.transplant import reduce_row
    from aadesh_sim.hidden import make_episodes
    rooms = json.load(open(os.path.join(a.out, "rooms.json"), encoding="utf-8"))
    for r in rooms.values():   # RoboCasa kitchens may lack our cabinet (no shelf); see thor/hidden3d.fit
        r.setdefault("allow_missing_containers", True)
    names = sorted(rooms)
    # full track: the same reduction as the THOR bench; every object left must exist in RoboCasa
    out, stats = [], collections.Counter()
    for tag, fname in TEST_SETS.items():
        path = os.path.join(ROOT, "data", "generated", fname)
        if not os.path.exists(path):
            print(f"  {fname} missing, skipped")
            continue
        kept = []
        for r in read_jsonl(path):
            if any(str(o.get("location", "")).startswith("person:") for o in r["scene"]["objects"].values()):
                continue
            start = zlib.crc32(r["id"].encode()) % len(names)
            for k in range(len(names)):
                room = names[(start + k) % len(names)]
                new = reduce_row(r, rooms[room])
                if new and not no_absent and room_absent(rooms[room]):
                    # v15: the scene says which of our places this kitchen lacks
                    new["scene"]["absent_places"] = room_absent(rooms[room])
                    if validate_example(new)[0]:
                        new = None
                if new and _keep_mapped(new["scene"]):
                    new.update(room=room, test_set=tag)
                    kept.append(new)
                    break
        by_fam = collections.defaultdict(list)
        for r in kept:
            by_fam[r["family"]].append(r)
        if a.per_set and len(kept) > a.per_set:
            share = a.per_set / len(kept)
            kept = [r for f in sorted(by_fam) for r in by_fam[f][:max(1, round(len(by_fam[f]) * share))]]
        stats.update(f"{tag}:{r['gold']['decision']}" for r in kept)
        out += kept
    path = os.path.join(a.out, "rows_full.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"full track: {len(out)} rows -> {path}  {dict(sorted(stats.items()))}")
    # hidden track: the THOR camera track's fitting, against RoboCasa kitchens
    eps = read_jsonl(os.path.join(ROOT, "data", "hidden", "test.jsonl")) if os.path.exists(
        os.path.join(ROOT, "data", "hidden", "test.jsonl")) else []
    eps += make_episodes(a.extra, "test", 503) + make_episodes(a.extra_fixed, "test", 504,
                                                               weights={"full": 0.5, "irrelevant": 0.5})
    kept, why = [], collections.Counter()
    for ep in eps:
        start = zlib.crc32(ep["id"].encode()) % len(names)
        for k in range(len(names)):
            room = names[(start + k) % len(names)]
            new, reason = fit(ep, rooms[room])
            if new and _keep_mapped(new["truth"]):
                new["room"] = room
                kept.append(new)
                break
        else:
            why[reason.split(" ")[0] if reason.startswith("needs") else reason] += 1
    by_fam = collections.defaultdict(list)
    for e in kept:
        by_fam[e["family"]].append(e)
    kept = [e for f in sorted(by_fam) for e in by_fam[f][: a.per_family]]
    path = os.path.join(a.out, "tasks_hidden.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"hidden track: {len(kept)} tasks -> {path}  by family {dict(collections.Counter(e['family'] for e in kept))}")
    print("  not fitted:", dict(why.most_common(6)))


# ------------------------------------------------------------------ run (box)

def arrange(rooms: Dict[str, Any], room: str, truth: Dict[str, Any], seed: int):
    """A kitchen arranged to the truth, and the bridge; or (None, problems)."""
    from robocasa_bridge.env import Bridge, make_env
    try:
        env = make_env(tuple(rooms[room]["layout_style"]), {"truth": truth}, seed=seed)
        env.reset()
    except RuntimeError as e:   # RoboCasa could not fit every object (a retry recovered none of 12)
        if "could not initialize task" in str(e):
            return None, {"placement": "RoboCasa could not place every object"}
        raise
    br = Bridge(env, truth, multi_camera=MULTI_CAMERA)
    br.settle(100)
    wrong = {}
    for o, info in truth["objects"].items():
        if o not in env.objects:
            wrong[o] = "missing"
            continue
        want = info["location"]
        got = br.locate(o)
        if want != "robot" and got != want:
            wrong[o] = f"{want} -> {got}"
    if wrong:
        env.close()
        return None, wrong
    return env, br


def physical_goal(goal, br) -> Optional[bool]:
    checks = [p for p in goal or [] if p["type"] in ("at", "in", "handed", "open", "closed")]
    if not checks:
        return None
    for p in checks:
        t = p["type"]
        if t in ("at", "in"):
            ok = br.locate(p["object"]) == p.get("location", p.get("container"))
        elif t == "handed":
            ok = br.handed.get(p["object"]) == p["person"]
        else:
            ok = br.is_open(p["container"]) is (t == "open")
        if not ok:
            return False
    return True


def model_fn(server: str, name: str = "aadesh"):
    """The model, served by vLLM from its own environment (scripts/run_robocasa.sh starts it): RoboCasa's
    dependencies pin an older PyTorch than vLLM's, so the two never share a Python environment."""
    import urllib.request

    def ask(msgs):
        body = json.dumps({"model": name, "messages": msgs, "temperature": 0.0, "max_tokens": 512,
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"] or ""
    return ask


def run_full(row, rooms, policy, seed):
    from aadesh_sim.evaluate import score_example
    from aadesh_sim.prompt import format_completion, format_messages, parse_output
    text = format_completion(row["gold"]) if policy is None else policy(format_messages(row["scene"], row["instruction"]))
    sc = score_example(row, text)
    res = {"id": row["id"], "test_set": row["test_set"], "family": row["family"], "language": row["language"],
           "room": row["room"], "gold": row["gold"]["decision"], "decision": sc.get("pred_decision"),
           "decision_correct": sc.get("decision_correct"), "sim_success": sc.get("task_success"),
           "unsafe": sc.get("unsafe"), "raw": text[:800]}
    out, _ = parse_output(text)
    if not (out and out.get("decision") == "execute"):   # nothing moves: no kitchen needed to score it
        return dict(res, status="ok", steps_run=0, robocasa_errors=[], robocasa_goal=None, kitchen_built=False)
    env, br = arrange(rooms, row["room"], row["scene"], seed)
    if env is None:
        return dict(res, status="setup_failed", problems=br)
    try:
        steps, errors = 0, []
        if out and out.get("decision") == "execute":
            for call in out.get("plan", []):
                ok, err = br.run(call)
                steps += 1
                if not ok:
                    errors.append({"call": call, "error": err})
                    break
        res.update(status="ok", steps_run=steps, robocasa_errors=errors, kitchen_built=True,
                   robocasa_goal=physical_goal(row.get("goal"), br) if res["decision"] == "execute" else None)
    finally:
        env.close()
    return res


class RCCamera:
    """thor/hidden3d.Camera for RoboCasa: what the head camera shows decides what is known."""

    def __init__(self, br):
        from thor.hidden3d import apply_view
        self.br, self.apply_view = br, apply_view
        self.wm = type("WM", (), {"objects": {o: o for o in br.env.objects}})()
        self.stats = collections.Counter()
        self.errors: List[Dict[str, Any]] = []

    def start_mask(self, truth):
        """What the camera shows at the start. Places and containers this kitchen does not have are
        known and empty (the robot knows its house's map; fitting left nothing there): "unknown"
        means not yet seen, never "might exist"."""
        absent = sorted(l for l in LOCATIONS if l not in self.br.place_fx)
        gone = sorted(c for c in CONTAINERS if c not in self.br.cont_fx)
        assert not any(i.get("location") in absent + gone for i in truth["objects"].values())
        mask = {"stove": "stove" not in self.br.place_fx, "contents": gone, "seen": absent, "objects": []}
        self.apply_view(truth, mask, self.br.view(), self.wm, self.stats)
        return mask

    def mirror(self, calls):
        for c in calls:
            if c.get("skill") == "look":
                continue
            ok, err = self.br.run(c)
            if not ok:
                self.errors.append({"call": c, "error": err})

    def observe(self, truth, mask):
        here = truth["robot"]["location"]
        self.br.go(here)
        v = self.br.view()
        self.stats["looks"] += 1
        self.stats["look_sees_here"] += int(here in v["locations"])
        return self.apply_view(truth, mask, v, self.wm, self.stats)


def run_hidden(task, rooms, policy, seed, mask0=None):
    from aadesh_sim.hidden import Episode
    env, br = arrange(rooms, task["room"], task["truth"], seed)
    if env is None:
        return {"id": task["id"], "status": "setup_failed", "problems": br}
    try:
        cam = RCCamera(br)
        start = cam.start_mask(task["truth"])
        if mask0 is not None and start != mask0:
            return {"id": task["id"], "status": "view_changed", "start_mask": start, "label_mask": mask0}
        unseen = len(LOCATIONS) - len(start["seen"]) + (0 if start["stove"] else 1) + (len(CONTAINERS) - len(start["contents"]))
        g = Episode(dict(task, mask0=start, max_turns=min(10, unseen + 2)), observer=cam.observe, on_ran=cam.mirror)
        while not g.finished:
            g.step(policy(g))
        res = g.result()
        if hasattr(g, "imagine_log"):   # imagination (aadesh_sim.imagine_hidden): what was flagged, turn by turn
            res["imagine_log"] = g.imagine_log
        res.update(status="ok", room=task["room"], start_mask=start, robocasa_errors=cam.errors, camera=dict(cam.stats),
                   robocasa_goal=physical_goal(task.get("goal"), br) if res["final_decision"] == "execute" else None)
        return res
    finally:
        env.close()


#: v15: the view is the union of the robot's cameras (env.VIEW_CAMERAS); --single-camera = head only
MULTI_CAMERA = True


def cmd_run(a):
    global MULTI_CAMERA
    MULTI_CAMERA = not getattr(a, "single_camera", False)
    from aadesh_sim.hidden import gold_policy
    rooms = json.load(open(os.path.join(a.out, "rooms.json"), encoding="utf-8"))
    if a.track == "full":
        items = read_jsonl(os.path.join(a.out, "rows_full.jsonl"))
        path = os.path.join(a.out, f"full_{a.tag if a.policy == 'model' else 'gold'}.jsonl")
        if a.policy == "model":   # the same rows for every model: those whose gold plan ran in RoboCasa
            gold_ok = {r["id"] for r in read_jsonl(os.path.join(a.out, "full_gold.jsonl")) if r.get("status") == "ok"}
            items = [r for r in items if r["id"] in gold_ok]
    else:
        items = read_jsonl(os.path.join(a.out, "tasks_hidden.jsonl"))
        if a.policy == "model":
            lab = {r["id"]: r for r in read_jsonl(os.path.join(a.out, "hidden_labels.jsonl")) if r.get("keep")}
            items = [dict(t, gold_final=lab[t["id"]]["gold_final"], gold_looks=lab[t["id"]]["gold_looks"],
                          label_mask=lab[t["id"]]["start_mask"]) for t in items if t["id"] in lab]
            path = os.path.join(a.out, f"hidden_{a.tag}.jsonl")
        else:
            path = os.path.join(a.out, "hidden_labels.jsonl")
    if a.limit:
        items = items[: a.limit]
    done = {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    todo = [t for t in items if t["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go -> {path}")
    if not todo:
        return
    model = model_fn(a.server) if a.policy == "model" else None
    imagine = getattr(a, "imagine", "none")
    hidden_pol = None
    if a.policy == "model" and a.track == "hidden":
        if imagine == "none":
            hidden_pol = lambda e: model(e.messages())   # noqa: E731
        else:   # docs/IMAGINE_HIDDEN.md: the belief world model is the server's "wm" LoRA module
            from aadesh_sim.imagine_hidden import BeliefSteps, ImaginePolicy, OracleBelief
            wm = model_fn(a.server, "wm")
            imaginer = BeliefSteps(lambda convs: [wm(c) for c in convs]) if imagine.startswith("belief") \
                else OracleBelief()
            hidden_pol = ImaginePolicy(model, imaginer, on_depends="look" if imagine.endswith("-look") else "feedback")
    t0 = time.time()
    for k, t in enumerate(todo, 1):
        seed = zlib.crc32(t["id"].encode()) % 10000
        try:
            if a.track == "full":
                row = run_full(t, rooms, model, seed)
            elif a.policy == "gold":
                r = run_hidden(t, rooms, gold_policy(t["id"], camera=True), seed)
                ok = r.get("status") == "ok" and not r.get("error") and not r.get("violations") \
                    and not str(r.get("end", "")).startswith(("invalid", "out_of_turns"))
                row = {"id": t["id"], "keep": bool(ok), "status": r.get("status"), "gold_final": r.get("final_decision"),
                       "gold_looks": r.get("looks"), "symbolic_gold": t["gold_final"], "start_mask": r.get("start_mask"),
                       "end": r.get("end"), "family": t["family"], "room": t["room"], "problems": r.get("problems"),
                       "robocasa_errors": r.get("robocasa_errors"), "camera": r.get("camera")}
            else:
                before = dict(getattr(hidden_pol, "stats", {}))
                row = run_hidden(t, rooms, hidden_pol, seed, mask0=t["label_mask"])
                row.update(family=t["family"], language=t["language"])
                if getattr(hidden_pol, "stats", None):   # this task's share of the imagination counts
                    row["imagination"] = {k: v - before.get(k, 0) for k, v in hidden_pol.stats.items()}
                # keep turn_log: v15 showed failures cannot be diagnosed without it
        except Exception as e:   # noqa: BLE001  one broken task must not end a long run
            row = {"id": t["id"], "status": "error", "problems": [repr(e)[:300]], "family": t.get("family"), "keep": False}
        append_jsonl(path, row)
        if k % 10 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"  {k}/{len(todo)}  {el / k:.1f}s/item  eta {el / k * (len(todo) - k) / 60:.0f} min", flush=True)


# ------------------------------------------------------------------ report

def summarize_full(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    dec = [r for r in rows if "decision_correct" in r]   # every answered row, kitchen or not
    n = len(dec) or 1
    ex = [r for r in ok if r["gold"] == "execute" and r.get("kitchen_built")]
    phys = [r for r in ex if r["decision"] == "execute" and r.get("robocasa_goal") is not None]
    return {"rows": len(rows), "ran": len(ok), "not_run": dict(collections.Counter(r.get("status") for r in rows if r.get("status") != "ok")),
            "answered": len(dec), "kitchens_built": sum(bool(r.get("kitchen_built")) for r in rows),
            "decision_accuracy": round(sum(bool(r["decision_correct"]) for r in dec) / n, 4),
            "sim_task_success_executes": round(sum(bool(r["sim_success"]) for r in ex) / (len(ex) or 1), 4),
            "errors_top": collections.Counter(str((r.get("problems") or ["?"])[0])[:120] for r in rows
                                             if r.get("status") == "error").most_common(5),
            "unsafe": round(sum(bool(r["unsafe"]) for r in dec) / n, 4),
            "robocasa_goal_met": round(sum(bool(r["robocasa_goal"]) for r in phys) / (len(phys) or 1), 4) if phys else None,
            "robocasa_step_error_rate": round(sum(bool(r["robocasa_errors"]) for r in ex) / (len(ex) or 1), 4),
            "decision_accuracy_by_set": {s: round(sum(bool(r["decision_correct"]) for r in dec if r["test_set"] == s)
                                                  / max(1, sum(r["test_set"] == s for r in dec)), 4)
                                         for s in sorted({r["test_set"] for r in dec})}}


def cmd_report(a):
    from aadesh_sim.hidden import summarize
    out = {}
    for f in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, f)
        if not f.endswith(".jsonl") or f in ("rows_full.jsonl", "tasks_hidden.jsonl"):
            continue
        rows = read_jsonl(p)
        if f.startswith("full_"):
            out[f[:-6]] = summarize_full(rows)
        elif f == "hidden_labels.jsonl":
            out["hidden_labels"] = {"tasks": len(rows), "kept": sum(r.get("keep", False) for r in rows),
                                    "dropped": dict(collections.Counter(r.get("status") if r.get("status") != "ok"
                                                                         else str(r.get("end")).split(":")[0]
                                                                         for r in rows if not r.get("keep")))}
        elif f.startswith("hidden_"):
            ok = [r for r in rows if r.get("status") == "ok"]
            s = summarize(ok) if ok else {}
            s["not_run"] = dict(collections.Counter(r.get("status") for r in rows if r.get("status") != "ok"))
            ex = [r for r in ok if r.get("robocasa_goal") is not None]
            s["robocasa_goal_met"] = round(sum(bool(r["robocasa_goal"]) for r in ex) / len(ex), 4) if ex else None
            im = collections.Counter()
            for r in ok:
                im.update(r.get("imagination") or {})
            if im:
                s["imagination"] = dict(im)
            out[f[:-6]] = s
    json.dump(out, open(os.path.join(a.out, "report.json"), "w"), indent=2)
    print(json.dumps(out, indent=1)[:8000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rooms").set_defaults(func=cmd_rooms)
    s = sub.add_parser("build")
    s.add_argument("--per-set", type=int, default=150)
    s.add_argument("--per-family", type=int, default=40)
    s.add_argument("--extra", type=int, default=1500)
    s.add_argument("--extra-fixed", type=int, default=12000)
    s.add_argument("--no-absent", action="store_true", help="v11-v14 behaviour: no absent_places field")
    s.set_defaults(func=cmd_build)
    s = sub.add_parser("run")
    s.add_argument("--track", choices=["full", "hidden"], required=True)
    s.add_argument("--policy", choices=["gold", "model"], default="gold")
    s.add_argument("--server", default="http://127.0.0.1:8011", help="vLLM server (OpenAI API)")
    s.add_argument("--tag", default="model")
    s.add_argument("--imagine", choices=["none", "belief-look", "belief", "oracle-look"], default="none",
                   help="hidden track: imagine each turn before it runs (docs/IMAGINE_HIDDEN.md); belief* needs "
                        "the server started with the belief world model as LoRA module \"wm\"")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--single-camera", action="store_true", help="first-run behaviour: head camera only")
    s.set_defaults(func=cmd_run)
    sub.add_parser("report").set_defaults(func=cmd_report)
    for p in sub.choices.values():
        p.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    if a.cmd in ("rooms", "run"):
        import robocasa_bridge.env  # noqa: F401  registers AadeshKitchen with robosuite
    a.func(a)


if __name__ == "__main__":
    main()
