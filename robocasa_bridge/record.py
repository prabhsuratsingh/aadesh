"""Record Aadesh playing camera-track episodes in RoboCasa with the GR1 humanoid.

Same tasks, kitchens (same seed per task), cameras and looks as ``robocasa_bridge/bench.py``. Each
1280x720 frame shows:
- a camera behind the robot;
- what the robot's head camera sees;
- the model's plan with each step's status, and what is known so far;
- the instruction and reply in their own scripts.

The skills are kinematic (the base is placed at each fixture), so each step cross-fades from one
view to the next instead of animating a walk.

Run inside RoboCasa's environment, with the model served by vLLM from its own environment:

    python -m robocasa_bridge.record --server http://127.0.0.1:8011 --results results/robocasa/hidden_v15.jsonl \
        --out results/recordings/robocasa

Outputs, per episode:
- ``<id>.mp4``;
- ``stills/<id>_<n>.png``;
- ``episodes.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aadesh_sim.hidden import Episode  # noqa: E402
from aadesh_sim.prompt import parse_output  # noqa: E402
from aadesh_sim.world import CONTAINERS, LOCATIONS  # noqa: E402

W, H = 1280, 720
MAIN = (10, 10, 800, 560)
HEAD = (820, 10, 450, 300)
SIDE = (820, 320, 450, 390)
TEXT = (10, 580, 800, 130)
SCENE_CAMERAS = ["robot0_agentview_center", "robot0_robotview"]   # first that exists is the main view
LANG = {"english": "English", "hinglish": "Hinglish", "hindi": "Hindi", "punjabi": "Punjabi",
        "tamil": "Tamil", "bengali": "Bengali"}


class Frames:
    """Composes frames and writes the video."""

    def __init__(self, path, br, fonts, fps, header):
        import imageio.v2 as imageio
        from thor.render import BG
        self.path, self.br, self.fonts, self.fps, self.header = path, br, fonts, fps, header
        self.bg = BG
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8,
                                         pixelformat="yuv420p", ffmpeg_log_level="error")
        self.main_cam = next((c for c in SCENE_CAMERAS if br._has_camera(c)), br.camera)
        self.v = {"rows": [], "decision": None, "reply": "", "caption": "", "banner": None, "known": ""}
        self.last = None
        self.frames = 0

    def render(self, cam, w, h):
        from PIL import Image
        arr = np.asarray(self.br.sim.render(width=w, height=h, camera_name=cam))[::-1]
        return Image.fromarray(arr[:, :, :3].astype("uint8"))

    def compose(self):
        from PIL import Image, ImageDraw
        from thor.render import DECISION_COLOR, INK, MUTED, PANEL, STATUS_COLOR, draw_text, wrap
        img = Image.new("RGB", (W, H), self.bg)
        d = ImageDraw.Draw(img)
        x, y, w, h = MAIN
        img.paste(self.render(self.main_cam, w, h), (x, y))
        x, y, w, h = HEAD
        img.paste(self.render(self.br.camera, w, h), (x, y))
        d.rectangle([x, y, x + w, y + 22], fill=PANEL)
        draw_text(d, (x + 8, y + 4), "What the robot's head camera sees", self.fonts.get(13, True), INK)
        # plan and knowledge
        x, y, w, h = SIDE
        d.rectangle([x, y, x + w, y + h], fill=PANEL)
        draw_text(d, (x + 12, y + 8), "Plan from Aadesh v15", self.fonts.get(15, True), INK)
        yy = y + 34
        for r in self.v["rows"][:9]:
            col = STATUS_COLOR.get(r["status"], MUTED)
            d.ellipse([x + 14, yy + 5, x + 24, yy + 15], fill=col)
            draw_text(d, (x + 32, yy), f"{r['n']}. {r['text']}"[:52], self.fonts.get(14), INK)
            yy += 24
        yy = y + h - 92
        draw_text(d, (x + 12, yy), "Known so far", self.fonts.get(13, True), MUTED)
        for line in wrap(d, self.v["known"], self.fonts.get(13), w - 24, 3):
            yy += 20
            draw_text(d, (x + 12, yy), line, self.fonts.get(13), INK)
        # text strip
        x, y, w, h = TEXT
        d.rectangle([x, y, x + w, y + h], fill=PANEL)
        f = self.fonts.get(13, True)
        draw_text(d, (x + 12, y + 8), self.header["language"], f, MUTED)
        draw_text(d, (x + 12, y + 28), self.header["instruction"][:90], self.fonts.get(22, True), INK)
        if self.v["decision"]:
            dec = self.v["decision"].upper()
            d.rectangle([x + 12, y + 64, x + 22 + d.textlength(dec, font=self.fonts.get(14, True).real(dec)),
                         y + 86], fill=DECISION_COLOR.get(self.v["decision"], MUTED))
            draw_text(d, (x + 17, y + 66), dec, self.fonts.get(14, True), INK)
            draw_text(d, (x + 110, y + 64), self.v["reply"][:80], self.fonts.get(17), INK)
        draw_text(d, (x + 12, y + 102), self.v["caption"][:110], self.fonts.get(14), MUTED)
        if self.v["banner"]:
            text, col = self.v["banner"]
            bx, by, bw = MAIN[0], MAIN[1] + MAIN[3] - 64, MAIN[2]
            d.rectangle([bx, by, bx + bw, by + 64], fill=(15, 18, 24))
            for i, line in enumerate(wrap(d, text, self.fonts.get(15), bw - 24, 2)):
                draw_text(d, (bx + 12, by + 10 + 22 * i), line, self.fonts.get(15), col)
        return img

    def push(self, img, n):
        arr = np.asarray(img)
        for _ in range(max(1, n)):
            self.writer.append_data(arr)
            self.frames += 1
        self.last = img

    def show(self, seconds, fade=0.4):
        """Cross-fade from the last frame to the current state, then hold it."""
        from PIL import Image
        new = self.compose()
        nf = int(fade * self.fps) if self.last is not None else 0
        for k in range(1, nf + 1):
            self.push(Image.blend(self.last, new, k / (nf + 1)), 1)
        self.push(new, int(seconds * self.fps))

    def card(self, lines, seconds):
        from PIL import Image, ImageDraw
        from thor.render import draw_text, wrap
        img = Image.new("RGB", (W, H), self.bg)
        bg = self.render(self.main_cam, W, H)
        img = Image.blend(img, bg, 0.22)
        d = ImageDraw.Draw(img)
        y = 190
        for text, size, col, bold in lines:
            for line in wrap(d, text, self.fonts.get(size, bold), W - 200, 3) or [""]:
                draw_text(d, (100, y), line, self.fonts.get(size, bold), col)
                y += size + 12
        self.push(img, int(seconds * self.fps))

    def close(self):
        self.writer.close()


def known_text(mask, truth):
    gone = set(truth.get("absent_places", []))
    unseen = [l for l in LOCATIONS if l not in mask["seen"] and l not in gone]
    parts = ["seen: " + (", ".join(l.replace("_", " ") for l in mask["seen"] if l not in gone) or "nothing yet")]
    parts.append("not yet seen: " + (", ".join(l.replace("_", " ") for l in unseen) or "nothing"))
    if not mask["stove"]:
        parts.append("stove: unknown")
    return "; ".join(parts)


def record(task, rooms, ask, out, fonts, fps, gloss=""):
    from robocasa_bridge.bench import RCCamera, arrange
    from thor.episode import call_text
    from thor.render import INK, MUTED, STATUS_COLOR
    seed = zlib.crc32(task["id"].encode()) % 10000   # the measured run's kitchen
    env, br = arrange(rooms, task["room"], task["truth"], seed)
    if env is None:
        return {"id": task["id"], "status": "setup_failed", "problems": br}
    try:
        cam = RCCamera(br)
        start = cam.start_mask(task["truth"])
        mask_ref = {"m": start}
        lang = LANG.get(task["language"], task["language"])
        fr = Frames(os.path.join(out, f"{task['id']}.mp4"), br, fonts, fps,
                    {"language": lang, "instruction": task["instruction"]})
        fr.card([(f"RoboCasa kitchen {task['room']}, GR1 humanoid, never seen in training", 22, MUTED, False),
                 ("", 8, INK, False), (f"{lang} instruction", 20, MUTED, False),
                 (task["instruction"], 36, INK, True), (gloss, 22, MUTED, False), ("", 8, INK, False),
                 ("The robot knows only what its cameras have shown. " + known_text(start, task["truth"]) + ".",
                  18, MUTED, False), ("Model: Aadesh v15", 18, MUTED, False)], 4.0)
        fr.v["known"] = known_text(start, task["truth"])
        fr.show(1.2, fade=0)
        stills, st = [], {"turn": 0}

        def on_ran(calls):
            for call in calls:
                if call.get("skill") == "look":
                    continue
                row = next((r for r in fr.v["rows"] if r["call"] == call and r["status"] == "pending"), None)
                if row:
                    row["status"] = "running"
                    fr.v["caption"] = f"Turn {st['turn'] + 1}, step {row['n']}: {row['text']}"
                cam.mirror([call])
                if row:
                    row["status"] = "done"
                fr.show(0.9)

        def observer(truth, mask):
            for r in fr.v["rows"]:
                if r["call"].get("skill") == "look":
                    r["status"] = "running"
            saw = cam.observe(truth, mask)
            for r in fr.v["rows"]:
                if r["call"].get("skill") == "look":
                    r["status"] = "done"
            fr.v.update(banner=(saw[:170], STATUS_COLOR["running"]), known=known_text(mask, truth),
                        caption=f"Turn {st['turn'] + 1}: look")
            fr.show(2.6)
            stills.append(fr.last.copy())
            fr.v["banner"] = None
            return saw

        unseen = len(LOCATIONS) - len(start["seen"]) + (0 if start["stove"] else 1) + (len(CONTAINERS) - len(start["contents"]))
        g = Episode(dict(task, mask0=start, max_turns=min(10, unseen + 2)), observer=observer, on_ran=on_ran)
        while not g.finished:
            raw = ask(g.messages())
            parsed, _ = parse_output(raw)
            if parsed is None:
                fr.v["caption"] = "Could not read the model's output"
                fr.show(2.0)
                g.step(raw)
                break
            fr.v.update(decision=parsed["decision"], reply=parsed["reply"],
                        rows=[{"n": i + 1, "text": call_text(c), "status": "pending", "call": c}
                              for i, c in enumerate(parsed["plan"])] if parsed["decision"] == "execute" else [],
                        caption=f"Turn {st['turn'] + 1}: the model answers from what it has seen so far")
            fr.show(2.2)
            g.step(raw)
            st["turn"] += 1
        r = g.result()
        fr.v["caption"] = ("Done: " if r["success"] else "Ended: ") + \
            f"{r['final_decision']} after {r['looks']} look{'s' if r['looks'] != 1 else ''}"
        fr.show(2.8)
        stills.append(fr.last.copy())
        fr.close()
        sd = os.path.join(out, "stills")
        os.makedirs(sd, exist_ok=True)
        paths = []
        for i, im in enumerate(stills):
            p = os.path.join(sd, f"{task['id']}_{i + 1}.png")
            im.save(p)
            paths.append(p)
        return {"id": task["id"], "status": "ok", "video": fr.path, "stills": paths, "success": r["success"],
                "decision": r["final_decision"], "looks": r["looks"], "language": task["language"],
                "family": task["family"], "subtype": task.get("subtype"), "seconds": round(fr.frames / fps, 1)}
    finally:
        env.close()


def main(argv=None):
    from thor.record_hidden import pick_auto
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="results/robocasa")
    ap.add_argument("--results", default="results/robocasa/hidden_v15.jsonl")
    ap.add_argument("--server", default="http://127.0.0.1:8011")
    ap.add_argument("--pick", default="auto")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--glosses", default="")
    ap.add_argument("--out", default="results/recordings/robocasa")
    ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args(argv)
    from robocasa_bridge.bench import model_fn, read_jsonl
    from thor.render import Fonts
    rooms = json.load(open(os.path.join(a.dir, "rooms.json"), encoding="utf-8"))
    tasks = {t["id"]: t for t in read_jsonl(os.path.join(a.dir, "tasks_hidden.jsonl"))}
    ids = pick_auto(read_jsonl(a.results), a.n) if a.pick == "auto" else a.pick.split(",")
    glosses = json.load(open(a.glosses, encoding="utf-8")) if a.glosses else {}
    os.makedirs(a.out, exist_ok=True)
    fonts = Fonts(None)
    for w in fonts.warnings:
        print("WARNING:", w)
    ask = model_fn(a.server)
    done = []
    for eid in ids:
        print(f"== {eid}: {tasks[eid]['instruction']}")
        res = record(tasks[eid], rooms, ask, a.out, fonts, a.fps, glosses.get(eid, ""))
        print("  ", {k: res.get(k) for k in ("status", "success", "decision", "looks", "seconds")})
        done.append(res)
        json.dump(done, open(os.path.join(a.out, "episodes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
