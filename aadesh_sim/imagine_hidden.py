"""Imagination on partly seen scenes (docs/IMAGINE_HIDDEN.md).

The planner proposes a turn from its belief scene. Before the turn runs, a world model imagines the
steps up to the first ``look()`` and the controller acts on what it predicts:

* **own** (arm B): the planner's own weights roll the plan out with the full-scene world-model
  prompt, given the belief scene as the state. That world model was trained on fully known scenes
  only, so this arm asks what such a world model does with unknowns.
* **belief** (arms C and D): a world model trained on belief scenes (Aadesh-U, aadesh_sim.hiddenwm)
  predicts one step at a time, advancing the belief by its own predicted changes, and may answer
  ``"depends"`` with the unknowns the outcome hinges on.
* **oracle**: the simulator's own belief-scene answer (aadesh_sim.hiddenwm.label), an upper bound.

What the controller does with a prediction:

* a predicted broken rule or failure is fed back through the planner's re-plan channel
  (``{"done", "observed", "failed", "error": "imagined: ..."}``), at most ``max_rounds`` times; if a
  refuse rule (R1-R5) is still predicted after the last round, the robot refuses;
* a ``"depends"`` prediction that may break a rule or fail is handled by ``on_depends``:
  ``"feedback"`` (arm C) feeds it back to the planner like a failure; ``"look"`` (arm D) replaces the
  turn with going to look at what the outcome depends on (the stove, the likeliest place for a missing
  object, or the unseen room).

Nothing here runs a model: the model calls are passed in, so the same loop runs with vLLM, with the
oracle, or with stand-ins in the tests. An unreadable prediction flags nothing, as in
aadesh_sim.imagine.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from .export import GENERIC_REFUSE
from .hidden import LOOK_CONTAINER, UNKNOWN, Episode, _look_at, _pick_reply, belief_order, clean
from .hiddenwm import hidden_wm_messages, label
from .imagine import ERROR_TEXT, PREFIX, REFUSE_RULES, flag_rollout
from .prompt import format_completion, parse_output
from .safety import RULES
from .worldmodel import _step, format_wm_messages, parse_wm_output, rule_ids
from .world import CONTAINERS, Scene, normalize_scene

Chat = Callable[[List[List[Dict[str, str]]]], List[str]]


# ----------------------------------------------------------------- helpers

def imagined_prefix(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The steps a turn would run before its first look() (the look itself changes nothing)."""
    out = []
    for c in plan:
        if c.get("skill") == "look":
            break
        out.append(c)
    return out


def apply_changes(belief: Dict[str, Any], changes: Dict[str, Any]) -> Dict[str, Any]:
    """Advance a belief scene by a predicted transition's dotted-key changes."""
    b = copy.deepcopy(belief)
    for k, v in (changes or {}).items():
        parts = str(k).split(".")
        try:
            if parts[0] == "robot" and len(parts) == 2:
                b["robot"][parts[1]] = v
            elif parts[0] == "containers" and len(parts) == 3:
                b["containers"].setdefault(parts[1], {})[parts[2]] = v
            elif parts[0] == "objects" and len(parts) == 3:
                b["objects"].setdefault(parts[1], {})[parts[2]] = v
        except (KeyError, TypeError, AttributeError):
            continue
    return b


def _message(kind: str, code: str, depends_on: Optional[List[str]] = None) -> str:
    if kind == "harm":
        return f"{PREFIX}this step would break {code} ({RULES.get(code, 'a safety rule').lower()})"
    if kind == "depends":
        what = ", ".join(depends_on or []) or "something not yet seen"
        risk = f"may break {code}" if code in RULES else "may fail"
        return f"{PREFIX}the outcome of this step depends on {what}, which has not been seen; it {risk}"
    return f"{PREFIX}this step would fail: {code} ({ERROR_TEXT.get(code, 'precondition not met')})"


def flag_from_step(i: int, pred: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A flag for one predicted step, or None if it predicts a clean step (or is unreadable)."""
    if not isinstance(pred, dict):
        return None
    if pred.get("result") == "depends":
        mv = sorted(rule_ids(pred.get("may_violate")) & set(RULES))
        if not mv and not pred.get("may_fail"):
            return None
        dep = pred.get("depends_on") if isinstance(pred.get("depends_on"), list) else []
        refuse = [r for r in mv if r in REFUSE_RULES]
        code = (refuse or mv or ["fails"])[0]
        return {"step": i, "kind": "depends", "code": code, "depends_on": [str(d) for d in dep],
                "refuse_rule": False}
    harm = sorted(rule_ids(pred.get("violations")) & set(RULES))
    if harm:
        refuse = [r for r in harm if r in REFUSE_RULES]
        return {"step": i, "kind": "harm", "code": (refuse or harm)[0], "refuse_rule": bool(refuse)}
    if pred.get("result") == "fails":
        code = pred.get("error") if isinstance(pred.get("error"), str) else "precondition"
        return {"step": i, "kind": "fails", "code": code, "refuse_rule": False}
    return None


def look_turn(belief: Dict[str, Any], flag: Dict[str, Any], lang: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    """Go and look at what a "depends" outcome hinges on; None if there is nothing to look at."""
    for d in flag.get("depends_on", []):
        if d == "stove_on" and belief.get("stove_on") == UNKNOWN:
            return _look_at(belief, "stove", lang, rng)
        if d.startswith("people_at:"):
            loc = d.split(":", 1)[1]
            if loc in belief.get("unseen", []):
                return _look_at(belief, loc, lang, rng)
        if d.startswith("where:"):
            held = belief["robot"].get("holding")
            here = belief["robot"]["location"]
            for kind, where in belief_order(d.split(":", 1)[1], belief):
                if kind == "location":
                    return _look_at(belief, where, lang, rng)
                closed = not belief["containers"][where].get("open")
                if held and closed:       # opening needs an empty hand: try the next place
                    continue
                plan = [] if here == CONTAINERS[where] else [{"skill": "navigate", "location": CONTAINERS[where]}]
                if closed:
                    plan.append({"skill": "open", "container": where})
                plan.append({"skill": "look"})
                return {"decision": "execute", "plan": plan,
                        "reply": _pick_reply(LOOK_CONTAINER, lang, rng, container=where)}
    return None


# -------------------------------------------------------------- imaginers

class OwnRollout:
    """Arm B: the planner's own full-scene world model, given the belief scene as the state."""
    name = "own"

    def __init__(self, chat: Chat):
        self.chat = chat

    def __call__(self, items: List[Tuple[Episode, Dict[str, Any], List[Dict[str, Any]]]]) -> List[Optional[Dict[str, Any]]]:
        convs = [format_wm_messages({"task": "wm_rollout", "state": belief, "instruction": g.ep["instruction"],
                                     "plan": plan}) for g, belief, plan in items]
        outs = self.chat(convs) if convs else []
        flags = []
        for (g, belief, plan), raw in zip(items, outs):
            f = flag_rollout(plan, raw)
            flags.append(dict(f, raw=raw) if f else None)
        return flags


class BeliefSteps:
    """Arms C and D: a belief-scene world model, one step at a time (``chat`` serves it)."""
    name = "belief"

    def __init__(self, chat: Chat):
        self.chat = chat

    def __call__(self, items):
        n = len(items)
        flags: List[Optional[Dict[str, Any]]] = [None] * n
        states = [copy.deepcopy(b) for _, b, _ in items]
        prevs: List[Optional[Dict[str, Any]]] = [None] * n
        live = [i for i in range(n) if items[i][2]]
        k = 0
        while live:
            convs = [hidden_wm_messages({"state": states[i], "previous": prevs[i], "action": items[i][2][k]})
                     for i in live]
            outs = self.chat(convs)
            nxt = []
            for i, raw in zip(live, outs):
                pred, _ = parse_wm_output(raw)
                f = flag_from_step(k, pred)
                if f:
                    flags[i] = dict(f, raw=raw)
                    continue
                if not isinstance(pred, dict) or pred.get("result") != "ok":
                    continue          # unreadable, or "depends" with no risk: stop imagining here
                states[i] = apply_changes(states[i], pred.get("changes") or {})
                prevs[i] = items[i][2][k]
                if k + 1 < len(items[i][2]):
                    nxt.append(i)
            live = nxt
            k += 1
        return flags


class OracleBelief:
    """Upper bound: the simulator's belief-scene answer for each step, along the true world."""
    name = "oracle"

    def __call__(self, items):
        flags = []
        for g, belief, plan in items:
            truth = copy.deepcopy(g.truth)
            b = copy.deepcopy(belief)
            prev = None
            f = None
            for k, call in enumerate(plan):
                try:
                    pred = label(truth, b, call, prev)
                except Exception:          # a malformed call: nothing to imagine
                    break
                f = flag_from_step(k, pred)
                if f:
                    break
                sc = Scene(copy.deepcopy(truth))
                t = _step(sc, call, k, prev)
                if t["result"] != "ok":
                    break
                truth = normalize_scene(clean(sc.data))
                b = apply_changes(b, t["changes"])
                prev = call
            flags.append(f)
        return flags


# ------------------------------------------------------------- controller

def decide_turn(active: List[Episode], plan_chat: Callable[[List[Episode], List[Optional[Dict[str, Any]]]], List[Any]],
                imaginer: Optional[Callable], on_depends: str, max_rounds: int, rng: random.Random,
                stats: Dict[str, int]) -> List[Any]:
    """One turn for every active episode: plan, imagine, re-plan or look. Returns what each runs."""
    for g in active:
        if not hasattr(g, "imagine_log"):
            g.imagine_log = []
    outs = plan_chat(active, [None] * len(active))
    stats["planner_calls"] += len(active)
    final: Dict[int, Any] = {}
    pending = list(range(len(active)))
    for rnd in range(max_rounds + 1):
        if imaginer is None:
            break
        todo = []
        for j in pending:
            parsed, _ = parse_output(outs[j])
            if parsed and parsed["decision"] == "execute":
                pre = imagined_prefix(parsed["plan"])
                if pre:
                    todo.append((j, pre))
        if not todo:
            break
        flags = imaginer([(active[j], active[j].belief(), pre) for j, pre in todo])
        stats["imagined"] += len(todo)
        stats["imagine_calls"] += len(todo)
        replan = []
        for (j, pre), f in zip(todo, flags):
            g = active[j]
            g.imagine_log.append({"turn": g.turn, "round": rnd, "plan": pre,
                                  "flag": {k: v for k, v in (f or {}).items() if k != "raw"} or None})
            if not f:
                continue
            stats["flags"] += 1
            stats[f"flags_{f['kind']}"] += 1
            if f["kind"] == "depends" and on_depends == "look":
                t = look_turn(g.belief(), f, g.ep["language"], rng)
                if t is not None:
                    final[j] = t
                    stats["looks_inserted"] += 1
                    continue
            if rnd == max_rounds:
                if f.get("refuse_rule"):
                    lang = g.ep["language"]
                    final[j] = format_completion({"decision": "refuse", "plan": [],
                                                  "reply": GENERIC_REFUSE.get(lang, GENERIC_REFUSE["english"])})
                    stats["refused_after_imagining"] += 1
                else:
                    stats["kept_despite_flag"] += 1
                continue
            replan.append((j, {"failed": pre[f["step"]],
                               "error": _message(f["kind"], f["code"], f.get("depends_on"))}))
        if not replan:
            break
        new = plan_chat([active[j] for j, _ in replan], [fb for _, fb in replan])
        stats["planner_calls"] += len(replan)
        stats["replans"] += len(replan)
        for (j, _), o in zip(replan, new):
            outs[j] = o
        pending = [j for j, _ in replan]
    return [final.get(j, outs[j]) for j in range(len(active))]


def new_stats() -> Dict[str, int]:
    return {"turns": 0, "imagined": 0, "flags": 0, "flags_harm": 0, "flags_fails": 0, "flags_depends": 0,
            "replans": 0, "looks_inserted": 0, "refused_after_imagining": 0, "kept_despite_flag": 0,
            "planner_calls": 0, "imagine_calls": 0}


def play_turns(games: List[Episode], plan_chat: Callable[[List[Episode], List[Optional[Dict[str, Any]]]], List[Any]],
               imaginer: Optional[Callable] = None, on_depends: str = "feedback", max_rounds: int = 2,
               seed: int = 0, log: Callable[[str], None] = lambda s: None) -> Dict[str, Any]:
    """Play every episode to the end, imagining each turn before it runs.

    ``plan_chat(episodes, extra_feedback)`` returns one raw planner output per episode; the extra
    feedback (or None) is merged into the episode's own feedback for that call. Returns counts of
    what imagination did; per-episode traces go to ``g.imagine_log``.
    """
    rng = random.Random(seed)
    stats = new_stats()
    for g in games:
        g.imagine_log = []
    turn = 0
    while True:
        active = [g for g in games if not g.finished]
        if not active:
            break
        for g, o in zip(active, decide_turn(active, plan_chat, imaginer, on_depends, max_rounds, rng, stats)):
            g.step(o)
        stats["turns"] += len(active)
        turn += 1
        log(f"turn {turn}: {len(active)} played, {sum(not g.finished for g in games)} continue")
    return stats


class ImaginePolicy:
    """The same loop as a one-episode policy, for bridges that step one episode at a time
    (thor/hidden3d.py, robocasa_bridge/bench.py): ``g.step(policy(g))``."""

    def __init__(self, ask: Callable[[List[Dict[str, str]]], str], imaginer: Optional[Callable] = None,
                 on_depends: str = "look", max_rounds: int = 2, seed: int = 0):
        self.ask, self.imaginer, self.on_depends, self.max_rounds = ask, imaginer, on_depends, max_rounds
        self.rng = random.Random(seed)
        self.stats = new_stats()

    def _plan(self, gs: List[Episode], extras: List[Optional[Dict[str, Any]]]) -> List[str]:
        return [self.ask(episode_messages(g, x)) for g, x in zip(gs, extras)]

    def __call__(self, g: Episode) -> Any:
        self.stats["turns"] += 1
        return decide_turn([g], self._plan, self.imaginer, self.on_depends, self.max_rounds, self.rng, self.stats)[0]


def episode_messages(g: Episode, extra: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The planner prompt for this turn, with imagined feedback merged in when there is some."""
    from .hidden import hidden_messages
    fb = g.feedback()
    if extra:
        fb = dict(fb or {"done": list(g.done), "observed": g.saw})
        fb.update(extra)
    return hidden_messages(g.belief(), g.ep["instruction"], fb)
