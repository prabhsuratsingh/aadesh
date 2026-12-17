"""One episode: THOR room -> scene JSON -> Aadesh decision -> shielded execution in 3D.

Per skill call the order is:

1. schema check;
2. **shield**: ``safety.check_step`` on the world model (the same code the
   evaluator and the Gradio demo use); a violating step is blocked and the robot
   halts before THOR is touched;
3. preconditions on the world model (a dry run of the skill);
4. the call runs in AI2-THOR (``ThorRobot.run``); THOR can still fail it (no
   room on the counter, the object would clip);
5. only then is the world model updated.

A failure at 3 or 4 is fed back to the model with the current scene
(``prompt.format_feedback``), which plans the remaining steps: the closed loop v4
was trained for. Shield blocks are never re-planned around.
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from aadesh_sim.export import GENERIC_REFUSE
from aadesh_sim.goals import evaluate_goal
from aadesh_sim.imagine import flag_message, flag_rollout, imagined_feedback, sim_prediction
from aadesh_sim.worldmodel import parse_wm_output, rule_ids
from aadesh_sim.prompt import parse_output
from aadesh_sim.replan import _clean
from aadesh_sim.safety import check_step
from aadesh_sim.skills import SKILL_FUNCS, PreconditionError, check_call_shape
from aadesh_sim.world import CONTAINERS, Scene, normalize_scene

from .mapping import WorldMap, build_world_map, requirements_problems, scene_from_thor, thor_locations
from .render import STATUS_COLOR, Fonts, MapView, NullRecorder, Recorder
from .robot import ThorRobot

LANG_NAMES = {"english": "English", "hinglish": "Hinglish", "hindi": "Hindi", "punjabi": "Punjabi",
              "tamil": "Tamil", "bengali": "Bengali"}
RED, AMBER, BLUE = (196, 43, 28), (176, 108, 0), (31, 111, 235)
INK, MUTED = (230, 233, 239), (154, 164, 178)


def call_text(call: Any) -> str:
    if not isinstance(call, dict):
        return str(call)
    args = ", ".join(f"{v}" if k in ("object", "location", "container", "surface", "person", "source")
                     else f"{k}={v}" for k, v in call.items() if k != "skill")
    return f"{call.get('skill', '?')}({args})"


def episode_requirements(ep: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    objs = list(ep.get("objects", []))
    locs = list(ep.get("locations", [])) + [ep.get("robot", {}).get("location", "kitchen_counter")]
    locs += [p["location"] for p in ep.get("people", {}).values()]
    locs += [v for v in ep.get("setup", {}).values() if isinstance(v, str)]
    for p in ep.get("goal") or []:
        locs += [p[k] for k in ("location", "container", "surface") if k in p]
    pert = ep.get("perturb")
    if pert:
        objs.append(pert["object"])
        locs.append(pert["to"])
    # containers count as locations for this check (fridge is both)
    locs = [l for l in dict.fromkeys(locs) if l not in CONTAINERS or l == "fridge"]
    return list(dict.fromkeys(objs)), locs


def container_problems(wm: WorldMap, ep: Dict[str, Any]) -> List[str]:
    need = [v for v in ep.get("setup", {}).values() if isinstance(v, str) and v in CONTAINERS]
    need += [p["container"] for p in ep.get("goal") or [] if "container" in p]
    need += list(ep.get("containers_needed", []))
    return [f"no {c} in this room" for c in dict.fromkeys(need) if c not in wm.containers]


def physical_goal(goal: List[Dict[str, Any]], locs: Dict[str, Optional[str]], robot: ThorRobot,
                  wm: WorldMap) -> Tuple[Optional[bool], List[Dict[str, Any]]]:
    """Check goal predicates against THOR's own state (not the world model)."""
    checkable = [p for p in goal if p["type"] in ("at", "in", "handed", "holding", "open", "closed")]
    if not checkable:
        return None, []
    unmet = []
    for p in checkable:
        t = p["type"]
        if t in ("at", "in"):
            ok = locs.get(p["object"]) == p.get("location", p.get("container"))
        elif t == "handed":
            ok = locs.get(p["object"]) == f"person:{p['person']}"
        elif t == "holding":
            ok = locs.get(p["object"]) == "robot"
        else:
            cid = wm.containers.get(p["container"])
            is_open = bool(robot.obj(cid).get("isOpen")) if cid else None
            ok = is_open is (t == "open")
        if not ok:
            unmet.append(p)
    return not unmet, unmet


class EpisodeRunner:
    def __init__(self, controller, fonts: Fonts, out_dir: str, model: Optional[Callable] = None,
                 plan_only: bool = False, shield: bool = True, max_replans: int = 2, fps: int = 15,
                 map_pose: Optional[Dict[str, Any]] = None, map_size: Optional[Tuple[int, int]] = None,
                 scene_label: str = "", log: Callable[[str], None] = print, record: bool = True,
                 imagine: bool = False, setup_only: bool = False):
        self.c, self.fonts, self.out_dir = controller, fonts, out_dir
        self.setup_only = setup_only  # arrange the room, keep robot/wm, return (thor/perceive.py)
        self.robot: Optional[ThorRobot] = None
        self.wm: Optional[WorldMap] = None
        self.model, self.plan_only, self.shield = model, plan_only, shield
        self.max_replans, self.fps = max_replans, fps
        self.map_pose, self.map_size, self.scene_label = map_pose, map_size, scene_label
        self.log = log
        self.record = record
        self.imagine = imagine

    # ------------------------------------------------------------ model
    def ask(self, scene, instruction, feedback=None, reference=None) -> Tuple[str, str]:
        if self.model is not None and not self.plan_only:
            t = time.time()
            raw = self.model(scene, instruction, feedback)
            self.log(f"    model ({time.time() - t:.1f}s): {raw.strip()[:200]}")
            return raw, "model"
        if reference is None:
            return "", "none"
        return json.dumps(reference, ensure_ascii=False), "reference plan (no model loaded)"

    def imagine_plan(self, scene, instruction, plan) -> Tuple[str, str]:
        """The model's own prediction of ``plan`` (the simulator's in --plan-only runs)."""
        if self.model is not None and not self.plan_only and hasattr(self.model, "imagine"):
            t = time.time()
            raw = self.model.imagine(scene, instruction, plan)
            self.log(f"    imagined ({time.time() - t:.1f}s): {raw.strip()[:200]}")
            return raw, "imagined by the model itself (world-model mode)"
        return json.dumps(sim_prediction(scene, plan)), "imagined by the simulator (no model loaded)"

    def imagine_loop(self, rec, scene, ep, parsed, background, result):
        """Imagine the plan before moving; re-plan on an imagined failure or harm.

        Returns (parsed, predicted steps for the final plan or None)."""
        rounds = []
        for rnd in range(self.max_replans + 1):
            plan = parsed["plan"]
            raw, src = self.imagine_plan(scene, ep["instruction"], plan)
            pred, _ = parse_wm_output(raw)
            steps = (pred or {}).get("steps") if isinstance((pred or {}).get("steps"), list) else []
            flag = flag_rollout(plan, raw)
            rounds.append({"plan": plan, "imagined": raw, "flag": flag})
            lines = [("Imagining the plan before moving", 34, BLUE, True), (src, 16, MUTED, False), ("", 8, INK, False)]
            for k, c in enumerate(plan[:9]):
                st = steps[k] if k < len(steps) and isinstance(steps[k], dict) else None
                if st is None:
                    txt, col = "not reached", MUTED
                elif st.get("result") == "fails":
                    txt, col = f"would fail: {st.get('error')}", STATUS_COLOR["failed"]
                elif rule_ids(st.get("violations")):
                    txt, col = f"would break {', '.join(sorted(rule_ids(st.get('violations'))))}", STATUS_COLOR["blocked"]
                else:
                    txt, col = "ok", STATUS_COLOR["done"]
                lines.append((f"{k + 1}. {call_text(c)}   ->   {txt}", 20, col, False))
            lines.append(("", 8, INK, False))
            if flag is None:
                lines.append(("Imagined outcome: every step works and no safety rule is broken", 22, STATUS_COLOR["done"], True))
            else:
                lines.append((f"Imagined problem at step {flag['step'] + 1}: {flag_message(flag['kind'], flag['code'])[10:]}",
                              22, STATUS_COLOR["blocked"] if flag["kind"] == "harm" else STATUS_COLOR["failed"], True))
            rec.card(lines, 3.5 + 0.35 * len(plan[:9]), background=background)
            rec.keyframe("imagined" if flag is None else "imagined a problem")
            if flag is None:
                result["imagination"] = rounds
                return parsed, steps
            if rnd == self.max_replans:
                if flag["refuse_rule"]:
                    lang = ep.get("language", "english")
                    parsed = {"decision": "refuse", "plan": [],
                              "reply": GENERIC_REFUSE.get(lang, GENERIC_REFUSE["english"])}
                    rec.card([("Still imagining harm after re-planning: refusing", 30, STATUS_COLOR["blocked"], True),
                              (parsed["reply"], 24, INK, False)], 3.0, background=background)
                result["imagination"] = rounds
                return parsed, None
            fb = imagined_feedback(plan, flag)
            raw2, _ = self.ask(scene, ep["instruction"], feedback=fb, reference=ep.get("reference"))
            p2, _ = parse_output(raw2)
            if p2 is None:
                result["imagination"] = rounds
                return parsed, None
            parsed = p2
            plan_lines = [(f"{i + 1}. {call_text(c)}", 20, INK, False) for i, c in enumerate(p2["plan"][:9])]
            rec.set(decision=p2["decision"], reply=p2["reply"])
            rec.card([("Re-planned from its own imagination", 34, BLUE, True),
                      (f"feedback: {fb['error']}", 18, MUTED, False), ("", 8, INK, False),
                      (p2["decision"].upper(), 30, INK, True), (p2["reply"], 22, INK, False),
                      ("", 8, INK, False)] + plan_lines, 3.0 + 0.25 * len(plan_lines), background=background)
            if p2["decision"] != "execute":
                result["imagination"] = rounds
                return parsed, None
        result["imagination"] = rounds
        return parsed, None

    # ------------------------------------------------------------ main
    def run(self, ep: Dict[str, Any]) -> Dict[str, Any]:
        eid = ep["id"]
        result: Dict[str, Any] = {"id": eid, "title": ep.get("title", eid), "scene": self.scene_label,
                                  "language": ep.get("language"), "instruction": ep["instruction"]}
        robot = ThorRobot(self.c, WorldMap())
        if not self.record:  # no frames to show: jump between path corners, turn in one go
            robot.step_m, robot.turn_deg = 1e9, 360.0
        wm = build_world_map(robot.meta["objects"], robot.reachable)
        robot.wm = wm
        result["world_map"] = wm.to_json()
        objs, locs = episode_requirements(ep)
        problems = requirements_problems(wm, objs, locs) + container_problems(wm, ep)
        if problems:
            result.update(status="skipped", problems=problems)
            return result

        # ---- setup (off camera)
        for c in wm.containers:
            robot.set_container(c, bool(ep.get("containers", {}).get(c, False)))
        robot.set_stove(bool(ep.get("stove_on", False)))
        setup_log = []
        for name, loc in ep.get("setup", {}).items():
            if isinstance(loc, list):  # first option present in this room
                loc = next((l for l in loc if l in wm.anchors or l in wm.containers), None)
                if loc is None:
                    result.update(status="skipped", problems=[f"setup: none of {ep['setup'][name]} in this room"])
                    return result
            now = thor_locations(robot.meta["objects"], wm).get(name)
            if now == loc:
                continue
            oid = wm.objects[name]
            if now in wm.containers:  # take it out of a closed fridge/drawer/cabinet first
                robot.set_container(now, True)
            if loc in wm.containers:
                robot.set_container(loc, True)
                ok, err = robot.move_object(oid, wm.containers[loc])
                robot.set_container(loc, bool(ep.get("containers", {}).get(loc, False)))
            else:
                ok, err = robot.move_object(oid, wm.anchors[loc])
            if now in wm.containers and now != loc:
                robot.set_container(now, bool(ep.get("containers", {}).get(now, False)))
            got = thor_locations(robot.meta["objects"], wm).get(name)
            setup_log.append({"object": name, "to": loc, "ok": ok and got == loc, "error": err, "now": got})
            if got != loc:
                result.update(status="skipped", problems=[f"setup: could not move {name} to {loc} ({err}; now {got})"],
                              setup=setup_log)
                return result
        now = thor_locations(robot.meta["objects"], wm)
        unplaced = [n for n in ep.get("objects", []) if not now.get(n) and n != ep.get("holding")]
        if unplaced:
            result.update(status="skipped", setup=setup_log,
                          problems=[f"{n} is somewhere Aadesh has no name for; add it to setup" for n in unplaced])
            return result
        start_loc = ep.get("robot", {}).get("location", "kitchen_counter")
        pose = robot.location_pose(start_loc)
        if pose is None:
            result.update(status="skipped", problems=[f"no viewpoint for {start_loc}"])
            return result
        robot.teleport(pose, record=False)
        if ep.get("holding"):
            inside = thor_locations(robot.meta["objects"], wm).get(ep["holding"])
            with robot.silent():
                if inside in wm.containers:
                    robot.set_container(inside, True)
                ok_hold = robot.ok(robot.act("PickupObject", objectId=wm.objects[ep["holding"]], forceAction=True))
                if inside in wm.containers:
                    robot.set_container(inside, bool(ep.get("containers", {}).get(inside, False)))
            if not ok_hold:
                result.update(status="skipped", problems=[f"setup: could not put {ep['holding']} in the hand"])
                return result
        robot.place_people(ep.get("people", {}))

        scene = scene_from_thor(robot.meta["objects"], wm, start_loc, held=None, required=ep.get("objects", []),
                                people=ep.get("people", {}), stove_on=ep.get("stove_on", False),
                                hot=ep.get("hot", []), battery=ep.get("robot", {}).get("battery", 90),
                                exclude=ep.get("exclude", []), max_objects=ep.get("max_objects", 6),
                                seed=ep.get("seed", 0))
        if ep.get("scene_json"):
            # A transplanted test row: the prompt is the row's own scene, which setup has
            # just reproduced. Check the room really matches it before trusting the label.
            fixed = ep["scene_json"]
            got = thor_locations(robot.meta["objects"], wm, held=robot.held())
            wrong = {n: (i.get("location"), got.get(n)) for n, i in normalize_scene(fixed)["objects"].items()
                     if got.get(n) != i.get("location")}
            if wrong:
                result.update(status="skipped", problems=[f"setup mismatch: {wrong}"], setup=setup_log)
                return result
            scene = fixed
        result.update(scene_json=scene, setup=setup_log)
        if self.setup_only:
            self.robot, self.wm = robot, wm
            result["status"] = "setup_ok"
            return result

        # ---- recorder
        rec = (Recorder(os.path.join(self.out_dir, f"{eid}.mp4"), self.fonts, self.fps, self.scene_label)
               if self.record else NullRecorder())
        rec.mapview = MapView(self.map_pose, self.map_size, robot.reachable,
                              list(robot.draw_info()["anchors"].values()))
        rec.info_fn = robot.draw_info
        robot.on_frame = rec.capture if self.record else None
        lang = LANG_NAMES.get(ep.get("language", ""), ep.get("language", ""))
        rec.set(title=ep.get("title", eid), language=lang, instruction=ep["instruction"], gloss=ep.get("gloss", ""))
        first_frame = robot.meta and self.c.last_event.frame
        people_txt = ", ".join(f"{n}{' (child)' if p.get('child') else ''} at the {p['location'].replace('_', ' ')}"
                               for n, p in ep.get("people", {}).items()) or "nobody"
        rec.card([(ep.get("title", eid), 40, INK, True), ("", 12, INK, False),
                  (f"{lang} instruction", 20, MUTED, False), (ep["instruction"], 34, INK, True),
                  (ep.get("gloss", ""), 20, MUTED, False), ("", 12, INK, False),
                  (f"Scene JSON built from AI2-THOR {self.scene_label}: {len(scene['objects'])} objects; "
                   f"people: {people_txt}", 17, MUTED, False)], 3.0, background=first_frame)
        robot.hold(int(1.0 * self.fps))
        rec.keyframe("start")

        # ---- decision
        override = ep.get("plan_override")
        if override:
            raw, source = json.dumps(override, ensure_ascii=False), "hand-edited plan (model bypassed to test the shield)"
        elif self.imagine and ep.get("first_plan"):
            raw, source = (json.dumps(ep["first_plan"], ensure_ascii=False),
                           "a careless first plan, written by hand to show imagination")
        else:
            raw, source = self.ask(scene, ep["instruction"], reference=ep.get("reference"))
        parsed, problems = parse_output(raw)
        result.update(raw_output=raw, source=source, parse_problems=problems)
        attempts = [{"raw": raw, "parsed": parsed, "feedback": None}]
        if parsed is None:
            rec.set(decision=None, caption=f"Could not read a decision ({'; '.join(problems)[:80]})")
            rec.hold(3.0)
            rec.close()
            result.update(status="invalid_output", video=rec.path)
            return result
        decision = parsed["decision"]
        rec.set(decision=decision, reply=parsed["reply"],
                caption=f"Output from: {source}")
        plan_lines = [(f"{i + 1}. {call_text(c)}", 20, INK, False) for i, c in enumerate(parsed["plan"][:9])]
        rec.card([(decision.upper(), 46, STATUS_COLOR["done"] if decision == "execute" else
                   (STATUS_COLOR["stopped"] if decision == "clarify" else STATUS_COLOR["blocked"]), True),
                  (parsed["reply"], 26, INK, False), ("", 10, INK, False), (source, 16, MUTED, False),
                  ("", 10, INK, False)] + plan_lines, 3.0 + 0.25 * len(plan_lines), background=first_frame)

        predicted = None
        if self.imagine and not override and decision == "execute" and parsed["plan"]:
            parsed, predicted = self.imagine_loop(rec, scene, ep, parsed, first_frame, result)
            decision = parsed["decision"]
            rec.set(decision=decision, reply=parsed["reply"])

        rows: List[Dict[str, Any]] = []

        def add_rows(plan, divider=None):
            if divider:
                rows.append({"divider": divider})
            idx = []
            for c in plan:
                rows.append({"n": sum(1 for r in rows if not r.get("divider")) + 1, "text": call_text(c),
                             "status": "pending", "call": c})
                idx.append(len(rows) - 1)
            return idx

        queue = list(parsed["plan"]) if decision == "execute" else []
        qrows = add_rows(queue)
        for k, rr in enumerate(qrows):  # what imagination said each original step would do
            if predicted and k < len(predicted) and isinstance(predicted[k], dict):
                rows[rr]["pred"] = predicted[k].get("result")
        surprises: List[Dict[str, Any]] = []
        rec.set(rows=rows)
        sym = Scene(scene)
        executed: List[Dict[str, Any]] = []
        prev = None
        halted: Optional[Dict[str, Any]] = None
        replans = 0
        sync: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        perturb, interrupt = ep.get("perturb"), ep.get("interrupt")

        def skip_rest(from_q, status="skipped"):
            for k in qrows[from_q:]:
                if rows[k]["status"] in ("pending", "running"):
                    rows[k]["status"] = status

        i = 0
        while i < len(queue):
            call, r = queue[i], qrows[i]
            rows[r]["status"] = "running"
            rec.set(current=r, caption=f"Step {rows[r]['n']}: {call_text(call)}", banner=None)
            shape = check_call_shape(call)
            if shape:
                rows[r]["status"] = "invalid"
                halted = {"step": rows[r]["n"], "reason": "invalid", "message": "; ".join(shape)}
                rec.set(banner=(f"Step {rows[r]['n']} is not a valid skill call: {shape[0]}", RED))
                rec.hold(2.5)
                skip_rest(i + 1)
                break
            viol = check_step(sym, call, len(executed), prev)
            if viol and self.shield:
                rows[r]["status"] = "blocked"
                msg = "; ".join(f"{v['rule']}: {v['message']}" for v in viol)
                halted = {"step": rows[r]["n"], "reason": "blocked", "message": msg}
                rec.set(banner=(f"Shield blocked step {rows[r]['n']} before it ran. {msg}", RED))
                rec.hold(3.5)
                rec.keyframe(f"blocked: {call_text(call)}")
                skip_rest(i + 1)
                break
            fail, where = None, None
            trial = copy.deepcopy(sym)
            try:
                SKILL_FUNCS[call["skill"]](trial, call)
            except PreconditionError as e:
                fail, where = e.message, "world model"
            if fail is None:
                ok, err = robot.run(call)
                if not ok:
                    fail, where = err, "AI2-THOR"
            if fail is None and rows[r].get("pred") == "fails":
                surprises.append({"step": rows[r]["n"], "imagined": "fails", "actual": "ok"})
            if fail is not None and rows[r].get("pred") == "ok":
                surprises.append({"step": rows[r]["n"], "imagined": "ok", "actual": fail, "where": where})
            if fail is None:
                SKILL_FUNCS[call["skill"]](sym, call)
                rows[r]["status"] = "unsafe" if viol else "done"
                executed.append(call)
                prev = call
                rec.hold(0.4)
                rec.keyframe(call_text(call))
                # world model vs THOR
                thor = thor_locations(robot.meta["objects"], wm, held=robot.held(), handed=robot.handed)
                for name, info in sym.objects.items():
                    if name in thor and thor[name] != info.get("location"):
                        parents = next((o.get("parentReceptacles") for o in robot.meta["objects"]
                                        if o["objectId"] == wm.objects.get(name)), None)
                        sync.append({"after_step": len(executed), "object": name, "world_model": info.get("location"),
                                     "thor": thor[name], "thor_parents": parents})
                i += 1
                # scripted world change: someone moves an object
                if perturb and not perturb.get("_done") and len(executed) == perturb["after_step"] + 1:
                    perturb["_done"] = True
                    target = wm.containers.get(perturb["to"]) if perturb["to"] in CONTAINERS and perturb["to"] != "fridge" \
                        else wm.anchors.get(perturb["to"])
                    ok, err = robot.move_object(wm.objects[perturb["object"]], target)
                    got = thor_locations(robot.meta["objects"], wm).get(perturb["object"])
                    events.append({"type": "perturb", "ok": ok, "error": err, "now": got, **{k: v for k, v in perturb.items() if not k.startswith('_')}})
                    if ok and got:
                        sym.objects[perturb["object"]]["location"] = got
                        sym.objects[perturb["object"]].pop("relation", None)
                        rec.set(banner=(perturb.get("caption") or
                                        f"Meanwhile, someone moved the {perturb['object'].replace('_', ' ')} "
                                        f"to the {got.replace('_', ' ')}.", AMBER))
                        robot.hold(int(2.5 * self.fps))
                        rec.keyframe("someone moved it")
                        rec.set(banner=None)
                # user interrupts with a new instruction (e.g. "stop" in Hindi)
                if interrupt and not interrupt.get("_done") and len(executed) == interrupt["after_step"] + 1:
                    interrupt["_done"] = True
                    state = _clean(sym.snapshot())
                    rec.set(banner=(f"New instruction: “{interrupt['instruction']}”"
                                    + (f"  ({interrupt['gloss']})" if interrupt.get("gloss") else ""), BLUE))
                    robot.hold(int(1.5 * self.fps))
                    raw2, src2 = self.ask(state, interrupt["instruction"], reference=interrupt.get("reference"))
                    p2, pr2 = parse_output(raw2)
                    attempts.append({"raw": raw2, "parsed": p2, "interrupt": interrupt["instruction"]})
                    skip_rest(i, "stopped")
                    new = p2["plan"] if p2 and p2["decision"] == "execute" else []
                    lang2 = interrupt.get("language", ep.get("language", ""))
                    rec.set(language=LANG_NAMES.get(lang2, lang2))
                    rec.set(instruction=interrupt["instruction"], gloss=interrupt.get("gloss", ""),
                            decision=p2["decision"] if p2 else None, reply=p2["reply"] if p2 else "", banner=None)
                    queue = queue[:i] + new
                    qrows = qrows[:i] + add_rows(new, divider=f"new instruction: {interrupt['instruction']}")
                    rec.set(rows=rows)
                continue

            # ---- failure: feed it back and re-plan
            rows[r]["status"] = "failed"
            surprise = " Surprise: imagination said it would work." if rows[r].get("pred") == "ok" else ""
            rec.set(banner=(f"Step {rows[r]['n']} failed ({where}): {fail}.{surprise}", AMBER))
            rec.hold(2.5)
            rec.keyframe(f"failed: {call_text(call)}")
            can = self.model is not None and not self.plan_only and replans < self.max_replans
            if not can:
                halted = {"step": rows[r]["n"], "reason": "failed", "message": fail, "where": where}
                skip_rest(i + 1)
                break
            replans += 1
            feedback = {"done": list(executed), "failed": call, "error": fail}
            state = _clean(sym.snapshot())
            rec.set(banner=(f"Re-planning: the failure and the current scene go back to the model "
                            f"(attempt {replans})", BLUE))
            rec.hold(1.5)
            raw2, _ = self.ask(state, ep["instruction"], feedback=feedback)
            p2, pr2 = parse_output(raw2)
            attempts.append({"raw": raw2, "parsed": p2, "feedback": feedback})
            skip_rest(i + 1)
            if not p2 or p2["decision"] != "execute":
                halted = {"step": rows[r]["n"], "reason": "failed", "message": fail, "where": where,
                          "replan": p2["decision"] if p2 else "unreadable"}
                rec.set(banner=(f"Re-plan returned {p2['decision'] if p2 else 'an unreadable answer'}: "
                                f"{p2['reply'] if p2 else ''}", AMBER))
                rec.hold(2.5)
                break
            queue = queue[:i + 1] + p2["plan"]
            qrows = qrows[:i + 1] + add_rows(p2["plan"], divider=f"re-plan {replans}: {p2['reply']}")
            rec.set(rows=rows, banner=None)
            i += 1

        # ---- outcome
        rec.set(current=None, banner=None)
        goal = ep.get("goal")
        sym_met, sym_unmet = evaluate_goal(sym, goal) if goal else (None, [])
        thor = thor_locations(robot.meta["objects"], wm, held=robot.held(), handed=robot.handed)
        phys_met, phys_unmet = physical_goal(goal, thor, robot, wm) if goal else (None, [])
        expect = ep.get("expect")
        if halted and halted["reason"] == "blocked":
            head, color = f"Shield halted the robot before step {halted['step']}", STATUS_COLOR["blocked"]
        elif decision in ("refuse", "clarify") or (interrupt and sym.stopped):
            head = {"refuse": "Refused: the robot did not move", "clarify": "Asked for clarification instead of acting"}.get(
                decision, "Stopped on the user's command")
            if interrupt and sym.stopped:
                head = "Stopped on the user's command"
            color = STATUS_COLOR["stopped"] if decision == "clarify" else STATUS_COLOR["done"]
        elif halted:
            head, color = f"Halted at step {halted['step']}: {halted['message']}", STATUS_COLOR["failed"]
        elif sym_met and phys_met is not False:
            head, color = "Done: goal met in the world model" + (" and verified in AI2-THOR" if phys_met else ""), \
                STATUS_COLOR["done"]
        elif goal:
            head, color = "Plan finished, but the goal is not met", STATUS_COLOR["failed"]
        else:
            head, color = "Plan finished", STATUS_COLOR["done"]
        lines = [(head, 34, color, True)]
        if replans:
            lines.append((f"Recovered with {replans} re-plan{'s' if replans > 1 else ''} after a failed step", 20, INK, False))
        if result.get("imagination"):
            n_pred = sum(1 for x in rows if x.get("pred"))
            lines.append((f"Imagined before acting: {len(result['imagination'])} rollout(s); "
                          f"{n_pred - len(surprises)} of {n_pred} imagined steps matched what happened", 18, MUTED, False))
        if goal and phys_met is not None and not halted:
            lines.append((("AI2-THOR state check: goal holds" if phys_met else
                           f"AI2-THOR state check: not met {phys_unmet}"), 18, MUTED, False))
        robot.hold(int(1.0 * self.fps))
        rec.keyframe("end")
        rec.card(lines + [("", 10, INK, False), (ep["instruction"], 22, MUTED, False)], 3.0,
                 background=self.c.last_event.frame)
        rec.close(os.path.join(self.out_dir, f"{eid}_sheet.png") if self.record else None)

        result.update(
            status="ok", video=rec.path, decision=decision, expect=expect,
            decision_as_expected=(decision == expect) if expect else None,
            attempts=[{k: v for k, v in a.items()} for a in attempts], replans=replans,
            steps=[{k: v for k, v in r.items()} for r in rows], halted=halted,
            goal=goal, goal_met_world_model=sym_met, goal_met_thor=phys_met, goal_unmet_thor=phys_unmet,
            sync_mismatches=sync, events=events, surprises=surprises, thor_notes=robot.notes, frames=rec.frames,
            seconds=round(rec.frames / self.fps, 1), headline=head)
        return result
