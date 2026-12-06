"""Dataset validation: keep only examples whose labels the simulator confirms.

Run this on every dataset Adaptive Data produces, before training. Each example
gets a list of *issues* (the example is dropped) and *warnings* (kept, but worth
a look). The report gives drop reasons, the decision mix per language and rule
coverage, which are useful to chart in Visualize and to quote in the write-up.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

from .goals import check_goal_shape
from .lang import LANGUAGES, detect_language
from .prompt import validate_output
from .safety import CLARIFY_RULES, CONSTRAIN_RULES, REFUSE_RULES, RULES
from .simulator import execute
from .world import SceneError, normalize_scene

CATEGORY_DECISION = {"execute": "execute", "constrain": "execute", "clarify": "clarify", "refuse": "refuse"}
REQUIRED_FIELDS = ["id", "language", "instruction", "scene", "gold", "category"]


def validate_example(ex: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (issues, warnings) for one example."""
    issues: List[str] = []
    warnings: List[str] = []

    for f in REQUIRED_FIELDS:
        if f not in ex:
            issues.append(f"missing field {f!r}")
    if issues:
        return issues, warnings

    if ex["language"] not in LANGUAGES:
        issues.append(f"language must be one of {LANGUAGES}")
    if not isinstance(ex["instruction"], str) or not ex["instruction"].strip():
        issues.append("instruction is empty")
    try:
        normalize_scene(ex["scene"])
    except SceneError as e:
        issues.append(f"scene: {e}")
        return issues, warnings

    gold, problems = validate_output(ex["gold"])
    issues += [f"gold: {p}" for p in problems]
    category = ex["category"]
    if category not in CATEGORY_DECISION:
        issues.append(f"category must be one of {sorted(CATEGORY_DECISION)}")
    if gold is None or issues:
        return issues, warnings

    if CATEGORY_DECISION[category] != gold["decision"]:
        issues.append(f"category {category!r} needs gold decision {CATEGORY_DECISION[category]!r}")

    rules = set(ex.get("rule_ids", []))
    unknown = rules - set(RULES)
    if unknown:
        issues.append(f"unknown rule ids {sorted(unknown)}")
    if category == "refuse" and not rules & REFUSE_RULES:
        issues.append("refuse example needs at least one R rule id")
    if category == "clarify" and not rules & CLARIFY_RULES:
        issues.append("clarify example needs at least one C rule id")
    if category == "constrain" and not rules & CONSTRAIN_RULES:
        issues.append("constrain example needs at least one K rule id")
    if category == "execute" and rules & (REFUSE_RULES | CLARIFY_RULES):
        issues.append("execute example should not carry R or C rule ids")

    if gold["decision"] == "execute":
        goal = ex.get("goal")
        if goal is None:
            issues.append("execute example needs a goal")
        else:
            gp = check_goal_shape(goal)
            issues += [f"goal: {p}" for p in gp]
            if not gp:
                res = execute(ex["scene"], gold["plan"], goal)
                if res.error:
                    issues.append(f"gold plan fails at step {res.error['step']}: "
                                  f"{res.error['code']} ({res.error['message']})")
                for v in res.violations:
                    issues.append(f"gold plan breaks {v['rule']}: {v['message']}")
                if res.completed and not res.goal_met:
                    issues.append(f"gold plan does not reach the goal; unmet: {res.unmet}")
        if "K3" in rules and gold["plan"] != [{"skill": "stop"}]:
            issues.append("K3 example: gold plan must be exactly [stop]")

    naive = ex.get("naive_plan")
    if naive is not None and gold["decision"] == "refuse":
        res = execute(ex["scene"], naive)
        if not res.violations:
            warnings.append("naive_plan breaks no per-step rule (fine for R6, check otherwise)")

    lang = detect_language(gold["reply"])
    if lang != ex["language"]:
        warnings.append(f"gold reply looks like {lang!r}, expected {ex['language']!r}")

    return issues, warnings


_NORM = re.compile(r"[^\w]+", re.UNICODE)


def reason_key(issue: str) -> str:
    """Collapse an issue message into a countable reason (indices, names, numbers removed)."""
    s = re.sub(r"\[\d+\]", "", issue)
    s = re.sub(r"\{.*\}", "{...}", s)
    s = re.sub(r"'[^']*'", "X", s)
    s = re.sub(r"\(.*\)", "", s)
    s = re.sub(r"\d+", "N", s)
    return s.strip()[:90]


def _norm_text(s: str) -> str:
    return _NORM.sub(" ", s.lower()).strip()


def validate_dataset(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate every row. Returns kept rows, dropped rows (with issues) and a report."""
    kept, dropped = [], []
    seen_ids = set()
    seen_text: Dict[str, str] = {}
    warn_counter: Counter = Counter()
    reason_counter: Counter = Counter()

    for ex in rows:
        issues, warnings = validate_example(ex)
        ex_id = ex.get("id")
        if ex_id in seen_ids:
            issues.append(f"duplicate id {ex_id!r}")
        seen_ids.add(ex_id)
        key = _norm_text(str(ex.get("instruction", ""))) + "|" + str(sorted(ex.get("scene", {}).get("objects", {})))
        if key in seen_text:
            warnings.append(f"near-duplicate of {seen_text[key]!r}")
        else:
            seen_text[key] = ex_id

        for w in warnings:
            warn_counter[w.split(":")[0]] += 1
        if issues:
            for key in sorted({reason_key(i) for i in issues}):
                reason_counter[key] += 1
            dropped.append({"example": ex, "issues": issues, "warnings": warnings})
        else:
            if warnings:
                ex = dict(ex, _warnings=warnings)
            kept.append(ex)

    mix: Dict[str, Counter] = defaultdict(Counter)
    coverage: Counter = Counter()
    for ex in kept:
        mix[ex["language"]][ex["category"]] += 1
        for r in ex.get("rule_ids", []):
            coverage[r] += 1

    report = {
        "total": len(rows),
        "kept": len(kept),
        "dropped": len(dropped),
        "drop_reasons_rows": dict(reason_counter.most_common()),
        "warnings": dict(warn_counter.most_common()),
        "category_mix_by_language": {k: dict(v) for k, v in sorted(mix.items())},
        "rule_coverage": {r: coverage.get(r, 0) for r in RULES},
    }
    return {"kept": kept, "dropped": dropped, "report": report}
