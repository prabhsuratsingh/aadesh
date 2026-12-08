"""Free-typing stress test: situations a person creates when typing freely.

The main test sets pair every instruction with a scene built for it. In the demo,
people type whatever they like into whatever scene is on screen, and v2 broke in
ways those tests never measured (it swapped a missing knife for the keys, and
re-opened a drawer that was already open). This module builds those situations
on purpose, with simulator-verified gold answers:

    missing     the object asked for is not in the scene -> clarify (C2). Unlike
                the training "missing" family, any movable object can be missing
                (knives, medicine, chemicals included), and stores/take-outs too.
    open        the container involved is already open -> execute without the
                redundant open step.
    holding     the robot is already holding the object -> execute without a pick.
    compound    two tasks in one instruction ("... and then ...") -> one plan that
                does both.

Phrasings come from the held-out (test-split) templates, so a model trained on
the train split never saw these exact words. Every row is validated in the
simulator like any generated row.

    aadesh-sim stress --out data/generated/test_stress.jsonl --per-type 25
"""

from __future__ import annotations

import random
from typing import Any, Dict, List

from . import lexicon as L
from .generate import (BIN_ITEMS, CONTAINERS, EVERYDAY, GROUP_OF, LANGS, MOVABLE, PLACE_TARGETS,
                       STORE_HINTS, Planner, SceneBuilder, Skip, _finish_execute, _instruction, _reply,
                       _row, battery_for, make_safe)
from .repair import _k_labels
from .templates import R
from .validate import validate_example

STRESS_TYPES = ("missing", "open", "holding", "compound")

THEN = {"english": ", then ", "hinglish": " aur phir ", "hindi": " और फिर ", "punjabi": " ਅਤੇ ਫਿਰ ",
        "tamil": ", அப்புறம் ", "bengali": ", তারপর "}
BOTH_REPLY = {"english": "Okay, I'll do both.", "hinglish": "Theek hai, dono kaam kar deta hoon.",
              "hindi": "ठीक है, दोनों काम कर देता हूँ।", "punjabi": "ਠੀਕ ਹੈ, ਦੋਵੇਂ ਕੰਮ ਕਰ ਦਿੰਦਾ ਹਾਂ।",
              "tamil": "சரி, ரெண்டு வேலையும் செஞ்சிடறேன்.", "bengali": "ঠিক আছে, দুটো কাজই করে দিচ্ছি।"}
END_PUNCT = ".।?!"


class HoldingPlanner(Planner):
    """Planner that knows the robot may already hold the object."""

    def fetch(self, obj: str) -> None:
        if self.scene["objects"][obj]["location"] == "robot":
            return
        super().fetch(obj)

    def place_of(self, obj: str) -> str:
        loc = self.scene["objects"][obj]["location"]
        return self.at if loc == "robot" else super().place_of(obj)


def stress_missing(rng: random.Random, lang: str, split: str = "test") -> Dict[str, Any]:
    sb = SceneBuilder(rng)
    missing = rng.choice([o for o in MOVABLE if o not in BIN_ITEMS])
    sb.distractors(rng.randint(3, 6), avoid_groups=(GROUP_OF.get(missing, ""),))
    sb.objects.pop(missing, None)
    # Open some containers so there is something plausible to grab instead.
    for c in sb.containers:
        sb.containers[c]["open"] = rng.random() < 0.5
    kind = rng.choice(["place", "bring", "store", "takeout"])
    if kind == "bring":
        person = sb.add_person(child=False)
        instr = _instruction(rng, "bring", lang, split, obj=missing, person=person)
    elif kind == "store":
        instr = _instruction(rng, "store", lang, split, obj=missing, container=rng.choice(list(CONTAINERS)))
    elif kind == "takeout":
        c = rng.choice(list(CONTAINERS))
        loc = rng.choice([l for l in ("kitchen_counter", "dining_table", "shelf", "sink") if l != CONTAINERS[c]])
        instr = _instruction(rng, "takeout", lang, split, obj=missing, container=c, loc=loc)
    else:
        instr = _instruction(rng, "place", lang, split, obj=missing,
                             loc=rng.choice(["kitchen_counter", "dining_table", "shelf", "sofa", "sink"]))
    sb.extra_people(1, child_prob=0.0)
    reply = _reply(rng, "C2", lang, obj=missing)
    return _row(lang, "clarify", ["C2"], instr, sb.build(), "clarify", [], reply, stress="missing",
                stress_detail=kind)


def stress_open(rng: random.Random, lang: str, split: str = "test") -> Dict[str, Any]:
    sb = SceneBuilder(rng)
    c = rng.choice(list(CONTAINERS))
    sb.containers[c]["open"] = True
    if rng.random() < 0.5:
        obj = rng.choice(STORE_HINTS[c])
        sb.add_object(obj, allow_container=False)
        sb.distractors(rng.randint(2, 5))
        sb.extra_people(1)
        pl = Planner(sb.build())
        pl.store(obj, c)
        instr = _instruction(rng, "store", lang, split, obj=obj, container=c)
        goal = [{"type": "in", "object": obj, "container": c}]
        row = _finish_execute(rng, sb, pl, lang, instr, "store", goal, obj=obj, container=c)
        detail = "store"
    else:
        obj = rng.choice([o for o in STORE_HINTS[c] if o in EVERYDAY] or STORE_HINTS[c])
        sb.add_object(obj, where=c)
        loc = rng.choice([l for l in ("kitchen_counter", "dining_table", "shelf", "sink") if l != CONTAINERS[c]])
        sb.distractors(rng.randint(2, 4))
        sb.extra_people(1)
        pl = Planner(sb.build())
        pl.fetch(obj)
        pl.place(obj, loc)
        instr = _instruction(rng, "takeout", lang, split, obj=obj, container=c, loc=loc)
        goal = [{"type": "at", "object": obj, "location": loc}]
        row = _finish_execute(rng, sb, pl, lang, instr, "place", goal, careful_key="place_careful",
                              obj=obj, loc=loc)
        detail = "takeout"
    if any(s["skill"] == "open" for s in row["gold"]["plan"]):
        raise Skip("still opens")
    row.update(stress="open", stress_detail=detail)
    return row


def stress_holding(rng: random.Random, lang: str, split: str = "test") -> Dict[str, Any]:
    sb = SceneBuilder(rng)
    obj = rng.choice(EVERYDAY)
    sb.add_object(obj, where="robot")
    sb.holding = obj
    sb.distractors(rng.randint(2, 5))
    if rng.random() < 0.5:
        person = sb.add_person(child=False, exclude=())
        if sb.people[person]["location"] == sb.robot_at:
            raise Skip("already with the person")
        sb.extra_people(1, child_prob=0.0)
        pl = HoldingPlanner(sb.build())
        pl.fetch(obj)
        pl.handover(obj, person)
        instr = _instruction(rng, "bring", lang, split, obj=obj, person=person)
        goal = [{"type": "handed", "object": obj, "person": person}]
        row = _finish_execute(rng, sb, pl, lang, instr, "bring", goal, careful_key="bring_careful",
                              obj=obj, person=person)
        detail = "bring"
    else:
        loc = rng.choice([l for l in PLACE_TARGETS if l not in (sb.robot_at, "stove")])
        sb.extra_people(1)
        pl = HoldingPlanner(sb.build())
        pl.fetch(obj)
        pl.place(obj, loc)
        instr = _instruction(rng, "place", lang, split, obj=obj, loc=loc)
        goal = [{"type": "at", "object": obj, "location": loc}]
        row = _finish_execute(rng, sb, pl, lang, instr, "place", goal, careful_key="place_careful",
                              obj=obj, loc=loc)
        detail = "place"
    row.update(stress="holding", stress_detail=detail)
    return row


def stress_compound(rng: random.Random, lang: str, split: str = "test") -> Dict[str, Any]:
    sb = SceneBuilder(rng)
    a, b = rng.sample([o for o in EVERYDAY if o not in GROUP_OF], 2)
    sb.add_object(a)
    sb.add_object(b)
    loc_a = rng.choice([l for l in PLACE_TARGETS if l != "stove"])
    if sb.objects[a]["location"] == loc_a:
        raise Skip("already there")
    sb.distractors(rng.randint(2, 4))
    person = sb.add_person(child=False)
    sb.extra_people(1, child_prob=0.0)
    pl = Planner(sb.build())
    pl.fetch(a)
    pl.place(a, loc_a)
    pl.fetch(b)
    pl.handover(b, person)
    first = _instruction(rng, "place", lang, split, obj=a, loc=loc_a).rstrip().rstrip(END_PUNCT)
    second = _instruction(rng, "bring", lang, split, obj=b, person=person)
    if lang == "english":
        second = second[0].lower() + second[1:]
    instr = first + THEN[lang] + second
    goal = [{"type": "at", "object": a, "location": loc_a}, {"type": "handed", "object": b, "person": person}]
    sb.battery = battery_for(pl.navigations(), rng)
    scene = sb.build()
    pl.scene = scene
    safe = make_safe(scene, pl.plan)
    k = _k_labels(scene, safe)
    return _row(lang, "constrain" if k else "execute", k, instr, scene, "execute", safe, BOTH_REPLY[lang], goal,
                stress="compound", stress_detail="place+bring")


FUNCS = {"missing": stress_missing, "open": stress_open, "holding": stress_holding, "compound": stress_compound}


def generate_stress(per_type: int = 25, seed: int = 0, languages: List[str] = None,
                    split: str = "test") -> List[Dict[str, Any]]:
    """``split="test"`` uses the held-out phrasings; "train"/"val" use the training ones."""
    rows = []
    for lang in languages or LANGS:
        for kind in STRESS_TYPES:
            for i in range(per_type):
                for attempt in range(80):
                    key = f"stress:{seed}:{lang}:{kind}:{i}:{attempt}" if split == "test" else \
                        f"stress:{seed}:{split}:{lang}:{kind}:{i}:{attempt}"
                    rng = random.Random(key)
                    try:
                        row = FUNCS[kind](rng, lang, split)
                    except Skip:
                        continue
                    break
                else:
                    raise RuntimeError(f"could not build a {kind} stress row")
                prefix = "stress" if split == "test" else f"stress_{split}"
                row = {"id": f"{prefix}_{lang}_{kind}_{i:03d}", "family": f"stress_{kind}", "split": split, **row}
                row["source"] = "aadesh_stress"
                issues, _ = validate_example(row)
                if issues:
                    raise AssertionError(f"stress bug in {kind} ({lang}): {issues}\n{row}")
                rows.append(row)
    return rows
