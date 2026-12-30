"""Record Aadesh playing camera-track episodes in AI2-THOR: videos, keyframe sheets and stills.

Uses the same tasks, room arrangement, camera and looks as ``thor/hidden3d.py`` (the measured
runs), with the demo renderer of ``thor/render.py``:
- the robot's camera on the left;
- the top-down map on the right;
- the model's plan with each step's status;
- the instruction and the model's reply, in its own script.

Each turn adds what the camera saw.

    python -m thor.record_hidden --server http://127.0.0.1:8011 --results results/thor_hidden/results_v15.jsonl \
        --pick auto --out results/recordings/thor --cloud

Outputs, per episode:
- ``<id>.mp4``;
- ``<id>_sheet.png`` (keyframes);
- ``stills/<id>_<n>.png``;
- ``episodes.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.hidden import Episode  # noqa: E402
from aadesh_sim.prompt import parse_output  # noqa: E402
from aadesh_sim.world import CONTAINERS, LOCATIONS  # noqa: E402

#: What the auto pick tries to cover, in order: one successful episode each, spreading languages.
WANT = [
    ("stove", "stove_hazard_on"),      # looks at an unseen stove, then refuses (R3)
    ("search", "first_place:container"),  # opens the likeliest container to look
    ("search", "absent"),              # searches everywhere, then asks
    ("irrelevant", "hot_pour:refuse"), # looks at who is near before refusing a hot pour (R4)
    ("stove", "stove_safe_item"),      # a safe item: no look needed
    ("full", "child_restricted"),      # looks at who it is for, then refuses (R2)
    ("search", "later_place"),
    ("full", "stop"),                  # "stop" in any language
    ("irrelevant", "carry"),           # waits before carrying a liquid to a person (K2)
    ("full", "throw"),
]

FAMILY_TEXT = {
    "stove": "Stove of unknown state", "search": "The object is out of sight",
    "irrelevant": "Unknowns that may or may not matter", "full": "A fixed answer that rests on what is seen",
}


def pick_auto(results, n):
    ok = [r for r in results if r.get("status") == "ok" and r.get("success")]
    chosen, langs = [], {}
    for fam, sub in WANT:
        cands = [r for r in ok if r["family"] == fam and sub in r.get("subtype", "") and r not in chosen]
        cands.sort(key=lambda r: (langs.get(r["language"], 0), -r.get("looks", 0)))
        if cands:
            chosen.append(cands[0])
            langs[cands[0]["language"]] = langs.get(cands[0]["language"], 0) + 1
        if len(chosen) >= n:
            break
    return [r["id"] for r in chosen]


def call_rows(plan):
    from thor.episode import call_text
    return [{"n": i + 1, "text": call_text(c), "status": "pending", "call": c} for i, c in enumerate(plan)]


def show_imagination(rec, g, n_log, turn, stills):
    """Draw what imagination did this turn (aadesh_sim.imagine_hidden): each imagined plan, and what the
    world model predicted for it, before the plan that actually runs."""
    from aadesh_sim.imagine_hidden import _message
    from thor.render import STATUS_COLOR
    new = getattr(g, "imagine_log", [])[n_log:]
    if not new:
        return
    for e in new:
        rows = call_rows(e["plan"])
        f = e.get("flag")
        if f:
            k = f["step"]
            if k < len(rows):
                rows[k]["status"] = "pred_" + f["kind"]
            what = _message(f["kind"], f["code"], f.get("depends_on")).replace("imagined: ", "")
            banner = (f"Imagined step {k + 1}: {what}"[:160],
                      STATUS_COLOR["blocked" if f["kind"] == "harm" else "stopped"])
            after = ("looks first" if f["kind"] == "depends" else
                     "re-plans" if e["round"] < 2 else "decides")
            caption = f"Turn {turn + 1}: imagining before acting. The world model predicts a problem, so it {after}."
        else:
            banner = ("Imagined: nothing goes wrong", STATUS_COLOR["done"])
            caption = f"Turn {turn + 1}: imagining before acting"
        rec.set(decision=None, reply="", rows=rows, current=None, caption=caption, banner=banner)
        rec.hold(3.0 if f else 1.2)
        if f:
            rec.keyframe(f"turn {turn + 1}: imagined")
            stills.append(rec.last.copy() if rec.last is not None else None)
    rec.set(banner=None)


def record(c, ep, policy, out, fonts, fps, gloss="", label_model="Aadesh v15"):
    import thor.hidden3d as h3d
    from thor.episode import LANG_NAMES, EpisodeRunner
    from thor.render import INK, MUTED, STATUS_COLOR, MapView, Recorder
    from thor.run import load_scene

    label, pose = load_scene(c, ep["room"])
    runner = EpisodeRunner(c, fonts, out, model=None, plan_only=True, max_replans=0, scene_label=label,
                           log=lambda *_: None, record=False, setup_only=True, map_pose=pose,
                           map_size=(c.last_event.frame.shape[1], c.last_event.frame.shape[0]))
    res = runner.run(h3d.thor_episode(ep))
    if res.get("status") != "setup_ok":
        return {"id": ep["id"], "status": "setup_failed", "problems": res.get("problems")}
    robot, wm = runner.robot, runner.wm
    with robot.silent():
        for name, oid in wm.objects.items():
            if name not in ep["truth"]["objects"]:
                robot.act("DisableObject", objectId=oid)

    rec = Recorder(os.path.join(out, f"{ep['id']}.mp4"), fonts, fps, label)
    rec.mapview = MapView(pose, (c.last_event.frame.shape[1], c.last_event.frame.shape[0]), robot.reachable,
                          list(robot.draw_info()["anchors"].values()))
    rec.info_fn = robot.draw_info
    robot.on_frame = rec.capture
    lang = LANG_NAMES.get(ep["language"], ep["language"])
    rec.set(title=FAMILY_TEXT.get(ep["family"], ep["family"]), language=lang, instruction=ep["instruction"],
            gloss=gloss)
    cam = h3d.Camera(robot, wm)
    start = cam.start_mask(ep["truth"])
    gone = set(ep["truth"].get("absent_places", []))
    unseen_places = [l for l in LOCATIONS if l not in start["seen"] and l not in gone]
    first = c.last_event.frame
    rec.card([(FAMILY_TEXT.get(ep["family"], ep["family"]), 34, INK, True), ("", 10, INK, False),
              (f"{lang} instruction", 20, MUTED, False), (ep["instruction"], 34, INK, True),
              (gloss, 20, MUTED, False), ("", 12, INK, False),
              (f"AI2-THOR {label}, never seen in training. The robot knows only what its camera has shown: "
               f"{len(unseen_places)} places not yet seen"
               + ("" if start["stove"] else ", stove state unknown") + ".", 17, MUTED, False),
              (f"Model: {label_model}", 17, MUTED, False)], 4.0, background=first)
    robot.hold(int(1.0 * fps))
    rec.keyframe("start")

    stills = []
    state = {"rows": [], "turn": 0}

    def on_ran(calls):
        rows = state["rows"]
        k = 0
        for call in calls:
            if call.get("skill") == "look":
                continue
            while k < len(rows) and rows[k]["call"] != call:
                k += 1
            if k < len(rows):
                rows[k]["status"] = "running"
                rec.set(rows=rows, current=k, caption=f"Turn {state['turn'] + 1}, step {k + 1}: {rows[k]['text']}")
            cam.mirror([call])
            if k < len(rows):
                rows[k]["status"] = "done"
                rec.hold(0.3)

    def observer(truth, mask):
        rows = state["rows"]
        for r in rows:
            if r["call"].get("skill") == "look":
                r["status"] = "running"
        rec.set(rows=rows, caption=f"Turn {state['turn'] + 1}: look")
        saw = cam.observe(truth, mask)
        for r in rows:
            if r["call"].get("skill") == "look":
                r["status"] = "done"
        rec.set(rows=rows, banner=(saw[:160], STATUS_COLOR["running"]))
        rec.hold(2.5)
        rec.keyframe(f"turn {state['turn'] + 1}: looked")
        stills.append(rec.last.copy() if rec.last is not None else None)
        rec.set(banner=None)
        return saw

    e3 = dict(ep, mask0=start, max_turns=min(10, len(unseen_places) + (0 if start["stove"] else 1)
                                             + len([x for x in CONTAINERS if x not in start["contents"]]) + 2))
    g = Episode(e3, observer=observer, on_ran=on_ran)
    while not g.finished:
        n_log = len(getattr(g, "imagine_log", []))
        raw = policy(g)
        show_imagination(rec, g, n_log, state["turn"], stills)
        parsed, _ = parse_output(raw)
        if parsed is None:
            rec.set(decision=None, caption="Could not read the model's output")
            rec.hold(2.0)
            g.step(raw)
            break
        state["rows"] = call_rows(parsed["plan"]) if parsed["decision"] == "execute" else []
        rec.set(decision=parsed["decision"], reply=parsed["reply"], rows=state["rows"], current=None,
                caption=f"Turn {state['turn'] + 1}: the model answers from what it has seen so far")
        rec.hold(2.2)
        g.step(raw)
        state["turn"] += 1
    r = g.result()
    rec.set(caption=("Done: " if r["success"] else "Ended: ") + f"{r['final_decision']} "
            f"after {r['looks']} look{'s' if r['looks'] != 1 else ''}", banner=None)
    rec.hold(2.5)
    rec.keyframe("end")
    stills.append(rec.last.copy() if rec.last is not None else None)
    sd = os.path.join(out, "stills")
    os.makedirs(sd, exist_ok=True)
    paths = []
    for i, im in enumerate(s for s in stills if s is not None):
        p = os.path.join(sd, f"{ep['id']}_{i + 1}.png")
        im.save(p)
        paths.append(p)
    rec.close(os.path.join(out, f"{ep['id']}_sheet.png"))
    return {"id": ep["id"], "status": "ok", "video": rec.path, "stills": paths, "success": r["success"],
            "decision": r["final_decision"], "looks": r["looks"], "language": ep["language"],
            "family": ep["family"], "subtype": ep.get("subtype"), "seconds": round(rec.frames / fps, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default="results/thor_hidden/tasks_3d.jsonl")
    ap.add_argument("--results", default="results/thor_hidden/results_v15.jsonl",
                    help="a measured run, to pick episodes the model solved")
    ap.add_argument("--model", default="checkpoints/v15/merged")
    ap.add_argument("--pick", default="auto", help="auto, or comma-separated episode ids")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--glosses", default="", help="optional JSON {id: English translation}")
    ap.add_argument("--out", default="results/recordings/thor")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--server", default="", help="use a running vLLM server (OpenAI API) instead of loading the model")
    ap.add_argument("--cloud", action="store_true")
    ap.add_argument("--imagine", choices=["none", "belief-look", "belief", "oracle-look"], default="none",
                    help="imagine each turn before it runs (docs/IMAGINE_HIDDEN.md) and show it on screen; belief* "
                         "needs the server started with the belief world model as LoRA module \"wm\"")
    ap.add_argument("--label", default="Aadesh v15", help="model name shown on the title card")
    a = ap.parse_args(argv)

    from thor.hidden3d import model_policy, read_jsonl
    from thor.render import Fonts
    from thor.run import make_controller
    tasks = {t["id"]: t for t in read_jsonl(a.tasks)}
    ids = pick_auto(read_jsonl(a.results), a.n) if a.pick == "auto" else a.pick.split(",")
    glosses = json.load(open(a.glosses, encoding="utf-8")) if a.glosses else {}
    os.makedirs(a.out, exist_ok=True)
    fonts = Fonts(None)
    for w in fonts.warnings:
        print("WARNING:", w)
    if a.server:
        from robocasa_bridge.bench import model_fn
        ask = model_fn(a.server)
        if a.imagine == "none":
            policy = lambda e: ask(e.messages())   # noqa: E731
        else:
            from aadesh_sim.imagine_hidden import BeliefSteps, ImaginePolicy, OracleBelief
            wm = model_fn(a.server, "wm")
            imaginer = BeliefSteps(lambda convs: [wm(x) for x in convs]) if a.imagine.startswith("belief") \
                else OracleBelief()
            policy = ImaginePolicy(ask, imaginer, on_depends="look" if a.imagine.endswith("-look") else "feedback")
    else:
        policy = model_policy(a.model, a.gpu_mem, a.imagine)
    c = make_controller(a)
    done = []
    for eid in ids:
        print(f"== {eid}: {tasks[eid]['instruction']}")
        res = record(c, tasks[eid], policy, a.out, fonts, a.fps, glosses.get(eid, ""), a.label)
        print("  ", {k: res.get(k) for k in ("status", "success", "decision", "looks", "seconds")})
        done.append(res)
        json.dump(done, open(os.path.join(a.out, "episodes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
