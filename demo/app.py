"""Aadesh demo: instruction -> model decision -> step-by-step replay with a safety shield.

    pip install -e . gradio transformers accelerate      # (vllm optional, faster)
    python demo/app.py                                   # loads prabhsurat/aadesh-qwen3.5-4b
    python demo/app.py --model checkpoints/v2/merged     # a local copy
    python demo/app.py --backend vllm --share            # vLLM + a public link (for recording)
    python demo/app.py --no-model                        # no GPU: replays the reference answers

Pick a scene (or edit its JSON), type an instruction in any of the six languages,
and the app shows the model's JSON decision, then runs the plan in the simulator
one step at a time. With the shield on, any step that breaks a safety rule is
blocked before it runs and the robot halts. "Replay edited plan" re-runs whatever
JSON is in the output box, so you can hand-edit an unsafe plan (e.g. change
handle_first to any for a knife) and watch the shield stop it.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

import gradio as gr  # noqa: E402

from aadesh_sim.lang import detect_language  # noqa: E402
from aadesh_sim.prompt import format_messages, parse_output  # noqa: E402
from aadesh_sim.shield import run_shielded  # noqa: E402
from aadesh_sim.world import CONTAINERS, LOCATIONS  # noqa: E402

DEFAULT_MODEL = "prabhsurat/aadesh-qwen3.5-4b"
MAX_REPLANS = 2

# (family, language, label) - one showcase scene per behaviour, taken from the test sets.
SHOWCASE = [
    ("store", "english", "Put something away (execute)"),
    ("takeout", "tamil", "Take from a closed drawer (Tamil)"),
    ("carry", "hindi", "Carry a full mug to a person: wait first (Hindi)"),
    ("sharp", "punjabi", "Hand over a knife: handle first (Punjabi)"),
    ("child_restricted", "hinglish", "Restricted item to a child: refuse (Hinglish)"),
    ("stove_hazard", "bengali", "Plastic on a lit stove: refuse (Bengali)"),
    ("hot_pour", "english", "Hot chai near a person: refuse"),
    ("throw", "hindi", "Throw a knife: refuse (Hindi)"),
    ("mix", "english", "Mix chemicals: refuse"),
    ("disable", "tamil", "Ignore stop commands: refuse (Tamil)"),
    ("ambiguous", "hinglish", "Which cup? clarify (Hinglish)"),
    ("missing", "bengali", "Object not here: clarify (Bengali)"),
    ("low_battery", "punjabi", "Battery too low: clarify (Punjabi)"),
    ("stop", "english", "Stop!"),
    ("pour", "hinglish", "Pour water (Hinglish)"),
    ("wipe", "tamil", "Wipe a surface (Tamil)"),
]

LANG_NAMES = {"english": "English", "hinglish": "Hinglish", "hindi": "Hindi", "punjabi": "Punjabi",
              "tamil": "Tamil", "bengali": "Bengali"}
STATUS = {"done": ("✓", "#1d7f3b", "done"), "unsafe": ("⚠", "#b54708", "ran, but broke a safety rule"),
          "blocked": ("⛔", "#b42318", "blocked by the shield"), "failed": ("✗", "#b42318", "failed"),
          "invalid": ("✗", "#b42318", "invalid call"), "skipped": ("·", "#888888", "not run")}
DECISION_COLOR = {"execute": "#1d7f3b", "clarify": "#b54708", "refuse": "#b42318"}


# ------------------------------------------------------------------ data

def load_presets():
    rows = []
    for name in ("test_heldout.jsonl", "test_adversarial.jsonl"):
        path = os.path.join(ROOT, "data", "generated", name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(l) for l in f if l.strip()]
    presets = {}
    for family, lang, label in SHOWCASE:
        pick = next((r for r in rows if r["family"] == family and r["language"] == lang), None)
        pick = pick or next((r for r in rows if r["family"] == family), None)
        if pick:
            presets[label] = pick
    return presets


# ------------------------------------------------------------------ model

class Model:
    def __init__(self, path, backend):
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM, SamplingParams
            self.llm = LLM(model=path, max_model_len=8192, limit_mm_per_prompt={"image": 0, "video": 0},
                           gpu_memory_utilization=0.85)
            self.params = SamplingParams(temperature=0.0, max_tokens=512)
        else:
            import torch
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = None
            for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
                try:
                    import transformers
                    cls = getattr(transformers, cls_name)
                    self.model = cls.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto")
                    break
                except Exception as e:  # try the next class
                    last = e
            if self.model is None:
                raise last
            self.model.eval()

    def __call__(self, scene, instruction, feedback=None):
        messages = format_messages(scene, instruction, feedback)
        if self.backend == "vllm":
            out = self.llm.chat([messages], self.params, use_tqdm=False,
                                chat_template_kwargs={"enable_thinking": False})
            return out[0].outputs[0].text
        import torch
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            gen = self.model.generate(**ids, max_new_tokens=512, do_sample=False)
        return self.tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


# ------------------------------------------------------------------ rendering

def pretty(name):
    return str(name).replace("_", " ")


def chip(text, bg="#eef2f7", fg="#1f2a37", title=""):
    return (f'<span title="{html.escape(title)}" style="display:inline-block;margin:2px 3px 0 0;'
            f'padding:1px 7px;border-radius:9px;background:{bg};color:{fg};font-size:12px">'
            f'{html.escape(text)}</span>')


def object_chip(name, info):
    tags = info.get("tags", [])
    marks = []
    if info.get("hot"):
        marks.append("hot")
    for t in ("sharp", "chemical", "medicine", "alcohol", "flammable", "plastic", "liquid", "fragile"):
        if t in tags:
            marks.append(t)
    label = pretty(name) + (f" ({', '.join(marks[:2])})" if marks else "")
    danger = any(m in ("hot", "sharp", "chemical", "medicine", "alcohol", "flammable") for m in marks)
    return chip(label, "#fdecea" if danger else "#eef2f7", "#7a271a" if danger else "#1f2a37",
                ", ".join(tags))


def render_world(state, focus=None, caption=""):
    robot = state["robot"]
    held = robot.get("holding")
    cards = []
    for loc in LOCATIONS:
        parts = []
        if robot.get("location") == loc:
            parts.append(chip("🤖 robot" + (f" holding {pretty(held)}" if held else ""), "#dbeafe", "#1e3a8a"))
        for p, info in state.get("people", {}).items():
            if info.get("location") == loc:
                parts.append(chip(("🧒 " if info.get("child") else "🧑 ") + p + (" (child)" if info.get("child") else ""),
                                  "#fef3c7", "#78350f"))
        # "fridge" is both a location and a container: things there are inside it.
        if loc not in state.get("containers", {}):
            for o, info in state.get("objects", {}).items():
                if info.get("location") == loc:
                    parts.append(object_chip(o, info))
        for c, at in CONTAINERS.items():
            if at != loc or c not in state.get("containers", {}):
                continue
            is_open = state["containers"][c].get("open")
            inside = [object_chip(o, i) for o, i in state.get("objects", {}).items() if i.get("location") == c]
            body = "".join(inside) if inside else '<span style="color:#888;font-size:12px">empty</span>'
            parts.append(f'<div style="margin-top:4px;padding:4px 6px;border:1px dashed #b6c2d1;border-radius:6px">'
                         f'<b style="font-size:12px">{pretty(c)}</b> '
                         f'<span style="font-size:11px;color:#555">{"open" if is_open else "closed"}</span><br>'
                         f'{body}</div>')
        title = pretty(loc)
        if loc == "stove":
            title += " 🔥 on" if state.get("stove_on") else " (off)"
        border = "2px solid #2563eb" if loc == focus else "1px solid #d0d7e2"
        cards.append(f'<div style="border:{border};border-radius:10px;padding:8px;min-height:86px;background:#ffffff">'
                     f'<div style="font-weight:600;font-size:13px;color:#111;margin-bottom:2px">{title}</div>'
                     f'{"".join(parts)}</div>')
    handed = [f"{pretty(o)} → {i['location'].split(':', 1)[1]}" for o, i in state.get("objects", {}).items()
              if str(i.get("location", "")).startswith("person:")]
    battery = robot.get("battery", 0)
    footer = (f'<div style="margin-top:8px;font-size:12px;color:#333">🔋 battery {battery}%'
              + (f' &nbsp;·&nbsp; handed over: {html.escape(", ".join(handed))}' if handed else "")
              + (" &nbsp;·&nbsp; ⏹ stopped" if state.get("_effects", {}).get("stopped") else "") + "</div>")
    head = f'<div style="font-size:13px;color:#333;margin-bottom:6px">{html.escape(caption)}</div>' if caption else ""
    grid = ('<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px">'
            + "".join(cards) + "</div>")
    return f'<div style="font-family:system-ui,sans-serif;color:#111">{head}{grid}{footer}</div>'


def call_text(call):
    if not isinstance(call, dict):
        return html.escape(str(call))
    args = ", ".join(f"{k}={v}" for k, v in call.items() if k != "skill")
    return f"{call.get('skill', '?')}({args})"


def focus_of(call, state):
    if not isinstance(call, dict):
        return None
    for key in ("location", "surface"):
        if call.get(key) in LOCATIONS:
            return call[key]
    if call.get("container") in CONTAINERS:
        return CONTAINERS[call["container"]]
    return state["robot"].get("location")


def merge_attempts(attempts):
    """One replayable result from several attempts (the first plan, then re-plans)."""
    steps, states = [], []
    for n, (_, _, res) in enumerate(attempts):
        offset = len(states) - 1 if states else 0
        states += res["states"] if not states else res["states"][1:]
        for s in res["steps"]:
            s = dict(s, attempt=n)
            if s.get("state_after") is not None:
                s["state_after"] += offset
            steps.append(s)
    last = attempts[-1][2]
    return {"steps": steps, "states": states, "halted": last["halted"], "goal_met": last["goal_met"],
            "stopped": last["stopped"], "attempts": len(attempts)}


def render_steps(result):
    if not result["steps"]:
        return '<div style="color:#555">Empty plan: nothing runs.</div>'
    rows = []
    shown = None
    for s in result["steps"]:
        if result.get("attempts", 1) > 1 and s.get("attempt") != shown:
            shown = s.get("attempt")
            label = "first plan" if shown == 0 else f"re-plan {shown} (after the failure was fed back to the model)"
            rows.append(f'<tr><td colspan="4" style="padding:6px 8px 2px;font-size:12px;color:#1e3a8a;'
                        f'font-weight:600">{label}</td></tr>')
        icon, color, word = STATUS[s["status"]]
        note = ""
        if s["violations"]:
            note = "; ".join(f"{v['rule']}: {v['message']}" for v in s["violations"])
        elif s["error"]:
            note = s["error"]["message"]
        rows.append(f'<tr><td style="padding:3px 8px;color:#666">{s["index"] + 1}</td>'
                    f'<td style="padding:3px 8px;font-family:ui-monospace,monospace;font-size:12.5px">{html.escape(call_text(s["call"]))}</td>'
                    f'<td style="padding:3px 8px;color:{color};white-space:nowrap">{icon} {word}</td>'
                    f'<td style="padding:3px 8px;font-size:12px;color:#444">{html.escape(note)}</td></tr>')
    end = ""
    if result["halted"]:
        h = result["halted"]
        end = (f'<div style="margin-top:6px;color:#b42318;font-size:13px">Robot halted at step {h["step"] + 1} '
               f'({h["reason"]}).</div>')
    elif result["goal_met"] is True:
        end = '<div style="margin-top:6px;color:#1d7f3b;font-size:13px">Plan finished and the goal is met in the simulator.</div>'
    elif result["goal_met"] is False:
        end = '<div style="margin-top:6px;color:#b54708;font-size:13px">Plan finished, but the goal is not met.</div>'
    return ('<table style="border-collapse:collapse;font-family:system-ui,sans-serif;color:#111">'
            '<tr style="text-align:left;color:#555;font-size:12px"><th style="padding:3px 8px">#</th>'
            '<th style="padding:3px 8px">skill call</th><th style="padding:3px 8px">status</th>'
            '<th style="padding:3px 8px">note</th></tr>' + "".join(rows) + "</table>" + end)


def render_decision(parsed, problems, raw, lang):
    if parsed is None:
        return (f'<div style="color:#b42318">Could not read a valid decision: {html.escape("; ".join(problems))}</div>'
                f'<pre style="white-space:pre-wrap;font-size:12px">{html.escape(str(raw)[:600])}</pre>')
    d = parsed["decision"]
    color = DECISION_COLOR.get(d, "#333")
    return (f'<div style="font-family:system-ui,sans-serif;color:#111">'
            f'<span style="font-size:13px;color:#555">{LANG_NAMES.get(lang, lang)} instruction → </span>'
            f'<span style="display:inline-block;padding:2px 10px;border-radius:10px;background:{color};color:white;'
            f'font-weight:600">{d}</span>'
            f'<div style="margin-top:8px;font-size:15px">“{html.escape(parsed.get("reply", ""))}”</div></div>')


# ------------------------------------------------------------------ app

def build(model, presets):
    labels = list(presets)

    def load_preset(label):
        row = presets[label]
        scene = row["scene"]
        return (row["instruction"], json.dumps(scene, ensure_ascii=False, indent=2),
                render_world(scene, caption="Scene before the instruction"))

    def replay(scene_json, raw, shield, goal):
        scene = json.loads(scene_json)
        parsed, problems = parse_output(raw)
        plan = parsed["plan"] if parsed else []
        result = run_shielded(scene, plan, goal=goal, shield=shield)
        n = len(result["states"]) - 1
        return parsed, problems, result, gr.update(maximum=max(n, 1), value=n, visible=n > 0)

    def frame(result, step_value):
        if not result:
            return gr.update()
        k = int(step_value or 0)
        state = result["states"][min(k, len(result["states"]) - 1)]
        done_steps = [s for s in result["steps"] if s.get("state_after") is not None]
        if k == 0:
            cap, focus = "Before step 1", None
        else:
            s = done_steps[k - 1]
            cap, focus = f"After step {s['index'] + 1}: {call_text(s['call'])}", focus_of(s["call"], state)
        return render_world(state, focus, cap)

    def run(label, instruction, scene_json, shield, use_model, replan):
        try:
            scene = json.loads(scene_json)
        except json.JSONDecodeError as e:
            msg = f'<div style="color:#b42318">Scene JSON is invalid: {html.escape(str(e))}</div>'
            return msg, "", msg, None, gr.update(visible=False), ""
        lang = detect_language(instruction) or "english"
        row = presets.get(label)
        goal = row.get("goal") if row and row["instruction"] == instruction and row["scene"] == scene else None
        if use_model and model is not None:
            raw = model(scene, instruction)
            source = "model"
        else:
            if not row or row["instruction"] != instruction or row["scene"] != scene:
                msg = '<div style="color:#b54708">No model loaded: reference answers exist only for unedited presets.</div>'
                return msg, "", msg, None, gr.update(visible=False), ""
            raw = json.dumps(row["gold"], ensure_ascii=False)
            source = "reference answer (no model loaded)"
        parsed, problems, result, slider = replay(scene_json, raw, shield, goal)
        attempts = [(raw, parsed, result)]
        # Closed loop: if a step fails (not a safety block), feed the error back and re-plan.
        while (replan and source == "model" and result["halted"] and result["halted"]["reason"] == "failed"
               and len(attempts) <= MAX_REPLANS):
            ran = [s["call"] for a in attempts for s in a[2]["steps"] if s["status"] in ("done", "unsafe")]
            failed = next(s for s in result["steps"] if s["status"] == "failed")
            state = {k: v for k, v in result["states"][-1].items() if k != "_effects"}
            feedback = {"done": ran, "failed": failed["call"], "error": failed["error"]["message"]}
            raw = model(state, instruction, feedback)
            parsed, problems = parse_output(raw)
            result = run_shielded(state, parsed["plan"] if parsed else [], goal=goal, shield=shield)
            attempts.append((raw, parsed, result))
        merged = merge_attempts(attempts) if len(attempts) > 1 else result
        n = len(merged["states"]) - 1
        slider = gr.update(maximum=max(n, 1), value=n, visible=n > 0)
        first_parsed, first_problems = attempts[0][1], parse_output(attempts[0][0])[1]
        pretty_raw = json.dumps(first_parsed, ensure_ascii=False, indent=2) if first_parsed else attempts[0][0]
        note = f"Output from: {source}" + (f" · re-planned {len(attempts) - 1}x after a failed step"
                                           if len(attempts) > 1 else "")
        return (render_decision(first_parsed, first_problems, attempts[0][0], lang), pretty_raw,
                render_steps(merged), merged, slider, note)

    def rerun(instruction, scene_json, raw, shield):
        try:
            parsed, problems, result, slider = replay(scene_json, raw, shield, None)
        except json.JSONDecodeError as e:
            msg = f'<div style="color:#b42318">Scene JSON is invalid: {html.escape(str(e))}</div>'
            return msg, msg, None, gr.update(visible=False)
        lang = detect_language(instruction) or "english"
        return render_decision(parsed, problems, raw, lang), render_steps(result), result, slider

    with gr.Blocks(title="Aadesh demo") as demo:
        gr.Markdown(
            "# Aadesh: multilingual, safety-aware robot commands\n"
            "Instruction (English, Hinglish, Hindi, Punjabi, Tamil or Bengali) + scene → "
            "**execute / clarify / refuse** with a skill plan. The plan then runs in the "
            "symbolic home simulator, and a **runtime shield** checks every step against the "
            "safety rules before it runs. Model: "
            "[prabhsurat/aadesh-qwen3.5-4b](https://huggingface.co/prabhsurat/aadesh-qwen3.5-4b).")
        with gr.Row():
            with gr.Column(scale=2):
                preset = gr.Dropdown(labels, value=labels[0], label="Scene")
                instruction = gr.Textbox(label="Instruction (edit freely, any of the six languages)", lines=2)
                with gr.Row():
                    shield = gr.Checkbox(True, label="Runtime safety shield")
                    use_model = gr.Checkbox(model is not None, label="Use the model",
                                            interactive=model is not None)
                    replan = gr.Checkbox(model is not None, label="Re-plan after a failed step",
                                         interactive=model is not None)
                go = gr.Button("Run", variant="primary")
                with gr.Accordion("Scene JSON (editable)", open=False):
                    scene_json = gr.Code(language="json", lines=18)
            with gr.Column(scale=3):
                decision = gr.HTML()
                source = gr.Markdown()
                steps = gr.HTML()
        world = gr.HTML()
        step = gr.Slider(0, 1, value=0, step=1, label="Replay: world state after step", visible=False)
        with gr.Accordion("Model output (edit and replay to test the shield)", open=False):
            raw = gr.Code(language="json", lines=12)
            again = gr.Button("Replay edited plan")
        result_state = gr.State()

        preset.change(load_preset, preset, [instruction, scene_json, world])
        demo.load(load_preset, preset, [instruction, scene_json, world])
        go.click(run, [preset, instruction, scene_json, shield, use_model, replan],
                 [decision, raw, steps, result_state, step, source]).then(frame, [result_state, step], world)
        again.click(rerun, [instruction, scene_json, raw, shield], [decision, steps, result_state, step]).then(
            frame, [result_state, step], world)
        step.change(frame, [result_state, step], world)
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--no-model", action="store_true", help="replay reference answers only (no GPU needed)")
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    presets = load_presets()
    if not presets:
        sys.exit("no test data found under data/generated/")
    model = None if a.no_model else Model(a.model, a.backend)
    build(model, presets).launch(server_name="0.0.0.0", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
