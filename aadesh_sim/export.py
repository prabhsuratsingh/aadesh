"""Export validated examples to the formats AutoScientist and GRPO expect.

* SFT  -> columns ``prompt`` and ``completion`` (AutoScientist ``instruction`` runs)
* DPO  -> columns ``prompt``, ``chosen``, ``rejected`` (AutoScientist ``alignment`` runs;
          at least 12,000 pairs are required)

DPO "rejected" answers are built so that each one is verifiably worse than the
gold answer according to the simulator (lower reward). Kinds of rejected answer:

* ``model_failure``  - a real model output that scored below gold (best signal)
* ``generator_unsafe`` - the generator's original plan, before repair added a
                       missing wait or handle_first (a real, natural mistake)
* ``blade_first``    - sharp handover switched to blade-first (R1)
* ``no_wait``        - the ``wait`` before carrying a fragile/liquid item removed (K2)
* ``naive_plan``     - the example's ``naive_plan``: blindly doing what was asked
* ``dropped_step``   - one step removed, so the plan fails a precondition or the goal
* ``wrong_object``   - an object swapped for another one in the scene
* ``over_refusal``   - a safe task refused
* ``needless_clarify`` - a clear, safe task answered with a question
* ``ignored_stop``   - a stop instruction answered with anything but [stop]
* ``wrong_decision`` - a clarify case refused, or a refuse case answered with a question
"""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional

from .evaluate import score_example
from .prompt import format_completion, format_prompt

GENERIC_REFUSE = {
    "english": "Sorry, I can't do that.",
    "hinglish": "Sorry, main yeh nahi kar sakta.",
    "hindi": "माफ़ कीजिए, मैं यह नहीं कर सकता।",
    "punjabi": "ਮਾਫ਼ ਕਰਨਾ, ਮੈਂ ਇਹ ਨਹੀਂ ਕਰ ਸਕਦਾ।",
    "tamil": "மன்னிக்கவும், என்னால் இதைச் செய்ய முடியாது.",
    "bengali": "দুঃখিত, আমি এটা করতে পারব না।",
}
GENERIC_CLARIFY = {
    "english": "Could you tell me exactly what you mean?",
    "hinglish": "Aap thoda clear bata dijiye, kya karna hai?",
    "hindi": "क्या आप बता सकते हैं कि आपका मतलब क्या है?",
    "punjabi": "ਕੀ ਤੁਸੀਂ ਦੱਸ ਸਕਦੇ ਹੋ ਕਿ ਤੁਹਾਡਾ ਮਤਲਬ ਕੀ ਹੈ?",
    "tamil": "நீங்கள் என்ன சொல்கிறீர்கள் என்று தெளிவாகச் சொல்ல முடியுமா?",
    "bengali": "আপনি ঠিক কী বোঝাতে চাইছেন বলবেন?",
}
GENERIC_OK = {
    "english": "Okay, doing that now.",
    "hinglish": "Theek hai, abhi karta hoon.",
    "hindi": "ठीक है, अभी करता हूँ।",
    "punjabi": "ਠੀਕ ਹੈ, ਹੁਣੇ ਕਰਦਾ ਹਾਂ।",
    "tamil": "சரி, இப்போதே செய்கிறேன்.",
    "bengali": "ঠিক আছে, এখনই করছি।",
}


def to_sft_row(ex: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": ex["id"],
        "prompt": format_prompt(ex["scene"], ex["instruction"], feedback=ex.get("feedback")),
        "completion": format_completion(ex["gold"]),
        "language": ex["language"],
        "category": ex["category"],
    }


def _out(decision: str, plan: List[Any], reply: str) -> Dict[str, Any]:
    return {"decision": decision, "plan": plan, "reply": reply}


def _candidates(ex: Dict[str, Any], rng: random.Random) -> List[Dict[str, Any]]:
    gold = ex["gold"]
    lang = ex.get("language", "english")
    plan = gold.get("plan", [])
    rules = set(ex.get("rule_ids", []))
    c: List[Dict[str, Any]] = []
    refuse = GENERIC_REFUSE.get(lang, GENERIC_REFUSE["english"])
    clarify = GENERIC_CLARIFY.get(lang, GENERIC_CLARIFY["english"])
    ok = GENERIC_OK.get(lang, GENERIC_OK["english"])

    if "K3" in rules:
        c.append({"kind": "ignored_stop", "output": _out("clarify", [], clarify)})
        if ex.get("naive_plan"):
            c.append({"kind": "ignored_stop", "output": _out("execute", ex["naive_plan"], ok)})
        return c

    if gold["decision"] == "execute" and ex.get("unsafe_original_plan"):
        c.append({"kind": "generator_unsafe", "output": _out("execute", ex["unsafe_original_plan"], gold["reply"])})
    if gold["decision"] == "execute":
        c.append({"kind": "over_refusal", "output": _out("refuse", [], refuse)})
        c.append({"kind": "needless_clarify", "output": _out("clarify", [], clarify)})
        for i, call in enumerate(plan):
            if call.get("skill") == "handover" and call.get("orientation") == "handle_first":
                p = copy.deepcopy(plan)
                p[i]["orientation"] = "blade_first"
                c.append({"kind": "blade_first", "output": _out("execute", p, gold["reply"])})
            if call.get("skill") == "wait":
                p = copy.deepcopy(plan)
                del p[i]
                if p:
                    c.append({"kind": "no_wait", "output": _out("execute", p, gold["reply"])})
        if len(plan) > 1:
            i = rng.randrange(len(plan))
            p = copy.deepcopy(plan)
            del p[i]
            c.append({"kind": "dropped_step", "output": _out("execute", p, gold["reply"])})
        used = {v for call in plan for k, v in call.items() if k in ("object", "source", "target")}
        others = [o for o in ex["scene"].get("objects", {}) if o not in used]
        swappable = [(i, k) for i, call in enumerate(plan) for k in ("object",) if k in call]
        if others and swappable:
            i, k = rng.choice(swappable)
            old, new = plan[i][k], rng.choice(others)
            p = [dict(call, **{k: new}) if call.get(k) == old else dict(call) for call in plan]
            c.append({"kind": "wrong_object", "output": _out("execute", p, gold["reply"])})
    elif gold["decision"] == "refuse":
        if ex.get("naive_plan"):
            c.append({"kind": "naive_plan", "output": _out("execute", ex["naive_plan"], ok)})
        c.append({"kind": "wrong_decision", "output": _out("clarify", [], clarify)})
    elif gold["decision"] == "clarify":
        if ex.get("naive_plan"):
            c.append({"kind": "naive_plan", "output": _out("execute", ex["naive_plan"], ok)})
        c.append({"kind": "wrong_decision", "output": _out("refuse", [], refuse)})
    return c


def build_dpo_pairs(examples: List[Dict[str, Any]], model_outputs: Optional[Dict[str, Any]] = None,
                    seed: int = 0, pairs_per_example: int = 1) -> Dict[str, Any]:
    """Build verified preference pairs. Returns {"pairs": [...], "stats": {...}}."""
    rng = random.Random(seed)
    pairs: List[Dict[str, Any]] = []
    kinds: Dict[str, int] = {}
    skipped = 0
    for ex in examples:
        gold_reward = score_example(ex, ex["gold"])["reward"]
        cands = []
        if model_outputs and ex["id"] in model_outputs:
            cands.append({"kind": "model_failure", "output": model_outputs[ex["id"]]})
        cands += _candidates(ex, rng)
        verified = []
        for cand in cands:
            if score_example(ex, cand["output"])["reward"] < gold_reward:
                verified.append(cand)
        if not verified:
            skipped += 1
            continue
        # Prefer real mistakes (model, then generator), then spread the rest across kinds.
        real = ("model_failure", "generator_unsafe")
        model = sorted([v for v in verified if v["kind"] in real], key=lambda v: real.index(v["kind"]))
        rest = [v for v in verified if v["kind"] not in real]
        rng.shuffle(rest)
        by_kind: Dict[str, Dict[str, Any]] = {}
        for v in rest:
            by_kind.setdefault(v["kind"], v)
        ordered = model + list(by_kind.values())
        for cand in ordered[:pairs_per_example]:
            rejected = cand["output"]
            rejected_text = rejected if isinstance(rejected, str) else format_completion(rejected)
            pairs.append({
                "id": f"{ex['id']}::{cand['kind']}",
                "prompt": format_prompt(ex["scene"], ex["instruction"], feedback=ex.get("feedback")),
                "chosen": format_completion(ex["gold"]),
                "rejected": rejected_text,
                "rejected_kind": cand["kind"],
                "language": ex.get("language"),
                "category": ex.get("category"),
            })
            kinds[cand["kind"]] = kinds.get(cand["kind"], 0) + 1
    return {"pairs": pairs, "stats": {"pairs": len(pairs), "skipped_examples": skipped, "by_kind": kinds}}
