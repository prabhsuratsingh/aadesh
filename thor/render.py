"""Video frames for the AI2-THOR demo.

Each frame is 1280x720:

    +-------------------------------+----------------------+
    | robot camera (THOR, 720x540)  | top-down map         |
    | people drawn as markers       | robot, people, trail |
    |                               +----------------------+
    |                               | plan + step status   |
    +-------------------------------+                      |
    | instruction (native script),  |                      |
    | decision + reply, caption     |                      |
    +-------------------------------+----------------------+

Indic text needs a shaping engine: Pillow uses libraqm when it is installed
(``apt-get install libraqm0``) and the Noto fonts (``fonts-noto-core``).
"""

from __future__ import annotations

import glob
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

W, H = 1280, 720
EGO = (10, 10, 720, 540)          # x, y, w, h
MAP = (740, 10, 530, 398)
PLAN = (740, 418, 530, 292)
TEXT = (10, 560, 720, 150)

BG = (17, 21, 28)
PANEL = (26, 32, 42)
INK = (230, 233, 239)
MUTED = (154, 164, 178)
STATUS_COLOR = {
    "pending": (110, 118, 129), "running": (88, 166, 255), "done": (63, 185, 80),
    "unsafe": (240, 136, 62), "blocked": (248, 81, 73), "failed": (240, 136, 62),
    "invalid": (248, 81, 73), "skipped": (110, 118, 129), "stopped": (210, 153, 34),
}
STATUS_WORD = {"pending": "", "running": "running", "done": "done", "unsafe": "ran, unsafe",
               "blocked": "BLOCKED by shield", "failed": "failed", "invalid": "invalid",
               "skipped": "not run", "stopped": "cancelled by stop"}
DECISION_COLOR = {"execute": (35, 134, 54), "clarify": (187, 128, 9), "refuse": (218, 54, 51)}
PERSON = (245, 166, 35)
ROBOT = (88, 166, 255)

SCRIPT_RANGES = [("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF),
                 ("Gurmukhi", 0x0A00, 0x0A7F), ("Tamil", 0x0B80, 0x0BFF)]
FONT_DIRS = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
             os.path.join(os.path.dirname(__file__), "fonts")]


# ------------------------------------------------------------------ fonts

class Fonts:
    def __init__(self, extra_dir: Optional[str] = None):
        dirs = ([extra_dir] if extra_dir else []) + FONT_DIRS
        self.files: Dict[str, str] = {}
        for d in dirs:
            for path in glob.glob(os.path.join(d, "**", "*.ttf"), recursive=True):
                self.files.setdefault(os.path.basename(path), path)
        self.raqm = features.check("raqm")
        self.cache: Dict[Tuple[str, int], Any] = {}
        missing = [f"NotoSans{s}-Regular.ttf" for s, _, _ in SCRIPT_RANGES
                   if f"NotoSans{s}-Regular.ttf" not in self.files]
        self.warnings = []
        if missing:
            self.warnings.append("missing fonts (install fonts-noto-core): " + ", ".join(missing))
        if not self.raqm:
            self.warnings.append("Pillow has no libraqm: Indic text will render with broken conjuncts "
                                 "(apt-get install libraqm0)")

    @staticmethod
    def script(text: str) -> Optional[str]:
        counts: Dict[str, int] = {}
        for ch in text:
            cp = ord(ch)
            for name, lo, hi in SCRIPT_RANGES:
                if lo <= cp <= hi:
                    counts[name] = counts.get(name, 0) + 1
        return max(counts, key=counts.get) if counts else None

    def get(self, size: int, bold: bool = False, text: str = ""):
        script = self.script(text)
        weight = "Bold" if bold else "Regular"
        names = ([f"NotoSans{script}-{weight}.ttf", f"NotoSans{script}-Regular.ttf"] if script else []) + \
            [f"NotoSans-{weight}.ttf", "NotoSans-Regular.ttf",
             "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "DejaVuSans.ttf"]
        for n in names:
            if n in self.files:
                key = (n, size)
                if key not in self.cache:
                    engine = ImageFont.Layout.RAQM if self.raqm else ImageFont.Layout.BASIC
                    self.cache[key] = ImageFont.truetype(self.files[n], size, layout_engine=engine)
                return self.cache[key]
        return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int, max_lines: int = 3) -> List[str]:
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=font) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and draw.textlength(lines[-1] + " …", font=font) > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += " …"
    return lines


# ------------------------------------------------------------------ map projection

class MapView:
    """World (x, z) -> pixel inside the MAP panel, for a THOR top-down render or a drawn schematic."""

    def __init__(self, pose: Optional[Dict[str, Any]], src_size: Optional[Tuple[int, int]],
                 reachable: Sequence[Tuple[float, float]], extra: Sequence[Tuple[float, float]] = ()):
        self.pose, self.src = pose, src_size
        _, _, tw, th = MAP
        if pose and src_size:
            sw, sh = src_size
            self.scale = min(tw / sw, th / sh)
            self.off = ((tw - sw * self.scale) / 2, (th - sh * self.scale) / 2)
        else:
            pts = list(reachable) + list(extra)
            xs, zs = [p[0] for p in pts], [p[1] for p in pts]
            self.x0, self.x1, self.z0, self.z1 = min(xs) - 0.6, max(xs) + 0.6, min(zs) - 0.6, max(zs) + 0.6
            self.k = min(tw / (self.x1 - self.x0), th / (self.z1 - self.z0))
            self.off = ((tw - (self.x1 - self.x0) * self.k) / 2, (th - (self.z1 - self.z0) * self.k) / 2)

    @property
    def rendered(self) -> bool:
        return bool(self.pose and self.src)

    def px(self, x: float, z: float) -> Tuple[float, float]:
        if self.rendered:
            sw, sh = self.src
            c = self.pose["position"]
            ry = math.radians(float(self.pose.get("rotation", {}).get("y", 0.0)))
            k = (sh / 2) / float(self.pose["orthographicSize"])
            dx, dz = x - c["x"], z - c["z"]
            u = dx * math.cos(ry) - dz * math.sin(ry)
            v = dx * math.sin(ry) + dz * math.cos(ry)
            return (self.off[0] + (sw / 2 + u * k) * self.scale, self.off[1] + (sh / 2 - v * k) * self.scale)
        return (self.off[0] + (x - self.x0) * self.k, self.off[1] + (self.z1 - z) * self.k)

    def meters(self, m: float) -> float:
        if self.rendered:
            return m * (self.src[1] / 2) / float(self.pose["orthographicSize"]) * self.scale
        return m * self.k


def project(point: Tuple[float, float, float], cam: Tuple[float, float, float], yaw: float, horizon: float,
            fov: float, size: Tuple[int, int]) -> Optional[Tuple[float, float, float]]:
    """Pinhole projection into the THOR camera (vertical fov). Returns (u, v, depth) or None."""
    w, h = size
    dx, dy, dz = point[0] - cam[0], point[1] - cam[1], point[2] - cam[2]
    a, p = math.radians(yaw), math.radians(horizon)
    xc = dx * math.cos(a) - dz * math.sin(a)
    zc = dx * math.sin(a) + dz * math.cos(a)
    depth = -dy * math.sin(p) + zc * math.cos(p)
    yc = dy * math.cos(p) + zc * math.sin(p)
    if depth < 0.25:
        return None
    f = (h / 2) / math.tan(math.radians(fov) / 2)
    return (w / 2 + f * xc / depth, h / 2 - f * yc / depth, depth)


# ------------------------------------------------------------------ recorder

class Recorder:
    def __init__(self, path: str, fonts: Fonts, fps: int = 15, scene_label: str = ""):
        import imageio.v2 as imageio
        self.path, self.fonts, self.fps, self.scene_label = path, fonts, fps, scene_label
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8,
                                         pixelformat="yuv420p", ffmpeg_log_level="error")
        self.view: Dict[str, Any] = {"rows": [], "current": None, "banner": None, "caption": "",
                                     "decision": None, "reply": "", "instruction": "", "gloss": "",
                                     "language": "", "title": ""}
        self.mapview: Optional[MapView] = None
        self.info_fn = None
        self.last_event = None
        self.last: Optional[Image.Image] = None
        self.keyframes: List[Tuple[str, Image.Image]] = []
        self.frames = 0

    # -------- state
    def set(self, **kw):
        self.view.update(kw)

    def push(self, img: Image.Image, n: int = 1):
        arr = np.asarray(img.convert("RGB"))
        for _ in range(max(1, n)):
            self.writer.append_data(arr)
            self.frames += 1
        self.last = img

    def capture(self, event):
        self.last_event = event
        self.push(self.compose(event))

    def hold(self, seconds: float):
        if self.last_event is not None:
            self.push(self.compose(self.last_event), int(seconds * self.fps))

    def keyframe(self, label: str):
        if self.last is not None:
            self.keyframes.append((label, self.last.copy()))

    # -------- composing
    def compose(self, event) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        info = self.info_fn() if self.info_fn else {}
        self._ego(img, d, event, info)
        self._map(img, d, event, info)
        self._plan(d)
        self._text(d)
        return img

    def _panel(self, d, rect, fill=PANEL):
        x, y, w, h = rect
        d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=fill)

    def _ego(self, img, d, event, info):
        x, y, w, h = EGO
        frame = getattr(event, "frame", None)
        if frame is not None:
            ego = Image.fromarray(np.asarray(frame)[:, :, :3].astype("uint8")).resize((w, h))
            img.paste(ego, (x, y))
        else:
            self._panel(d, EGO)
        # people, drawn where they stand in the 3D scene (THOR has no humans)
        if info.get("people") and frame is not None:
            fh, fw = np.asarray(frame).shape[:2]
            sx, sy = w / fw, h / fh
            figs = []
            for name, child, (px_, pz) in info["people"]:
                tall = 1.15 if child else 1.65
                feet = project((px_, info["floor_y"], pz), info["camera"], info["yaw"], info["horizon"],
                               info["fov"], (fw, fh))
                head = project((px_, info["floor_y"] + tall, pz), info["camera"], info["yaw"], info["horizon"],
                               info["fov"], (fw, fh))
                if feet and head:
                    figs.append((feet[2], name, child, feet, head))
            overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            for depth, name, child, feet, head in sorted(figs, reverse=True):
                fx, fy, hx, hy = feet[0] * sx, feet[1] * sy, head[0] * sx, head[1] * sy
                tall_px = fy - hy
                if tall_px < 8 or fx < -200 or fx > w + 200:
                    continue
                r = tall_px * 0.085
                bw = tall_px * 0.12
                od.ellipse([hx - r, hy, hx + r, hy + 2 * r], fill=PERSON + (150,),
                           outline=(255, 255, 255, 220), width=2)
                od.rounded_rectangle([fx - bw, hy + 2.3 * r, fx + bw, fy], radius=int(bw * 0.8),
                                     fill=PERSON + (115,), outline=(255, 255, 255, 220), width=2)
                label = name + (" (child)" if child else "")
                f = self.fonts.get(16, True, label)
                tw = od.textlength(label, font=f)
                ly = max(40, hy - 26)                       # keep the name on screen
                lx = min(max(hx, tw / 2 + 10), w - tw / 2 - 10)
                od.rounded_rectangle([lx - tw / 2 - 6, ly, lx + tw / 2 + 6, ly + 22], radius=6,
                                     fill=(0, 0, 0, 170))
                od.text((lx - tw / 2, ly + 1), label, font=f, fill=(255, 255, 255, 255))
            img.paste(overlay, (x, y), overlay)
        # labels
        f = self.fonts.get(14, True)
        tag = f"AI2-THOR  {self.scene_label}".strip()
        d.rounded_rectangle([x + 8, y + 8, x + 16 + d.textlength(tag, font=f), y + 30], radius=6, fill=(0, 0, 0))
        d.text((x + 12, y + 10), tag, font=f, fill=INK)
        if info.get("holding"):
            t = f"holding: {info['holding'].replace('_', ' ')}"
            d.rounded_rectangle([x + 8, y + h - 32, x + 18 + d.textlength(t, font=f), y + h - 8], radius=6,
                                fill=(0, 0, 0))
            d.text((x + 13, y + h - 30), t, font=f, fill=INK)
        b = self.view.get("banner")
        if b:
            text, color = b
            fb = self.fonts.get(22, True, text)
            lines = wrap(d, text, fb, w - 40, 2)
            bh = 16 + 30 * len(lines)
            d.rectangle([x, y + h - bh - 44, x + w, y + h - 44], fill=color)
            for i, line in enumerate(lines):
                d.text((x + 20, y + h - bh - 36 + 30 * i), line, font=fb, fill=(255, 255, 255))

    def _map(self, img, d, event, info):
        x, y, w, h = MAP
        self._panel(d, MAP, fill=(240, 240, 236))
        mv = self.mapview
        frames = getattr(event, "third_party_camera_frames", None) or []
        if mv is None:
            return
        if mv.rendered and frames:
            src = Image.fromarray(np.asarray(frames[0])[:, :, :3].astype("uint8"))
            sw, sh = src.size
            src = src.resize((int(sw * mv.scale), int(sh * mv.scale)))
            img.paste(src, (int(x + mv.off[0]), int(y + mv.off[1])))
        else:
            r = max(1.5, mv.meters(0.11))
            for (px_, pz) in info.get("reachable", []):
                u, v = mv.px(px_, pz)
                d.rectangle([x + u - r, y + v - r, x + u + r, y + v + r], fill=(222, 222, 214))
        f = self.fonts.get(12, True)
        for loc, (ax, az) in (info.get("anchors") or {}).items():
            u, v = mv.px(ax, az)
            label = loc.replace("_", " ")
            tw = d.textlength(label, font=f)
            d.rounded_rectangle([x + u - tw / 2 - 4, y + v - 8, x + u + tw / 2 + 4, y + v + 8], radius=4,
                                fill=(60, 66, 76))
            d.text((x + u - tw / 2, y + v - 8), label, font=f, fill=(255, 255, 255))
        trail = [mv.px(*p) for p in info.get("trail", [])]
        if len(trail) > 1:
            d.line([(x + u, y + v) for u, v in trail], fill=(88, 166, 255), width=3)
        for name, child, (px_, pz) in info.get("people", []):
            u, v = mv.px(px_, pz)
            r = 9 if child else 11
            d.ellipse([x + u - r, y + v - r, x + u + r, y + v + r], fill=PERSON, outline=(255, 255, 255), width=2)
            fp = self.fonts.get(13, True, name)
            tw = d.textlength(name, font=fp)
            d.rounded_rectangle([x + u - tw / 2 - 4, y + v + r + 2, x + u + tw / 2 + 4, y + v + r + 19], radius=4,
                                fill=(255, 255, 255))
            d.text((x + u - tw / 2, y + v + r + 2), name, font=fp, fill=(120, 72, 0))
        if info.get("robot"):
            u, v = mv.px(*info["robot"])
            yaw = math.radians(info["yaw"])
            hx, hz = info["robot"][0] + 0.45 * math.sin(yaw), info["robot"][1] + 0.45 * math.cos(yaw)
            hu, hv = mv.px(hx, hz)
            d.line([(x + u, y + v), (x + hu, y + hv)], fill=ROBOT, width=4)
            d.ellipse([x + u - 10, y + v - 10, x + u + 10, y + v + 10], fill=ROBOT, outline=(255, 255, 255), width=2)
        d.text((x + 10, y + 6), "top-down", font=self.fonts.get(13, True), fill=(90, 90, 90))

    def _plan(self, d):
        x, y, w, h = PLAN
        self._panel(d, PLAN)
        d.text((x + 14, y + 10), "Plan from the model  ·  shield checks every step",
               font=self.fonts.get(15, True), fill=INK)
        rows = self.view["rows"]
        fy, fm = self.fonts.get(14), self.fonts.get(13)
        line_h = 21
        max_rows = (h - 44) // line_h
        cur = self.view.get("current")
        start = 0
        if len(rows) > max_rows:
            start = max(0, min(len(rows) - max_rows, (cur if cur is not None else len(rows)) - max_rows // 2))
        yy = y + 38
        for i, row in enumerate(rows[start:start + max_rows], start):
            if row.get("divider"):
                d.text((x + 14, yy), row["divider"], font=self.fonts.get(13, True), fill=(121, 192, 255))
                yy += line_h
                continue
            st = row.get("status", "pending")
            col = STATUS_COLOR.get(st, MUTED)
            if i == cur:
                d.rounded_rectangle([x + 6, yy - 2, x + w - 6, yy + line_h - 3], radius=5, fill=(38, 48, 64))
            d.ellipse([x + 14, yy + 4, x + 24, yy + 14], fill=col)
            d.text((x + 32, yy), f"{row['n']:>2}  {row['text']}", font=fy, fill=INK if st != "skipped" else MUTED)
            word = STATUS_WORD.get(st, st)
            if word:
                tw = d.textlength(word, font=fm)
                d.text((x + w - 14 - tw, yy + 1), word, font=fm, fill=col)
            yy += line_h
        if not rows:
            msg = "Empty plan: the robot does not move." if self.view.get("decision") else "Waiting for the model…"
            d.text((x + 14, y + 44), msg, font=fy, fill=MUTED)

    def _text(self, d):
        x, y, w, h = TEXT
        self._panel(d, TEXT)
        v = self.view
        lang = v.get("language", "")
        fl = self.fonts.get(13, True)
        chip_w = d.textlength(lang, font=fl) + 14
        d.rounded_rectangle([x + 12, y + 12, x + 12 + chip_w, y + 32], radius=9, fill=(48, 54, 66))
        d.text((x + 19, y + 14), lang, font=fl, fill=INK)
        fi = self.fonts.get(22, True, v["instruction"])
        line = wrap(d, "“" + v["instruction"] + "”", fi, w - chip_w - 40, 1)[0]
        d.text((x + chip_w + 24, y + 8), line, font=fi, fill=INK)
        yy = y + 42
        if v.get("gloss"):
            d.text((x + 14, yy), wrap(d, v["gloss"], self.fonts.get(14), w - 28, 1)[0],
                   font=self.fonts.get(14), fill=MUTED)
            yy += 22
        if v.get("decision"):
            dec = v["decision"]
            fd = self.fonts.get(15, True)
            bw = d.textlength(dec, font=fd) + 20
            d.rounded_rectangle([x + 12, yy + 2, x + 12 + bw, yy + 26], radius=11,
                                fill=DECISION_COLOR.get(dec, (90, 90, 90)))
            d.text((x + 22, yy + 4), dec, font=fd, fill=(255, 255, 255))
            fr = self.fonts.get(17, False, v.get("reply", ""))
            d.text((x + 24 + bw, yy + 3), wrap(d, v.get("reply", ""), fr, w - bw - 44, 1)[0], font=fr, fill=INK)
            yy += 32
        if v.get("caption"):
            d.text((x + 14, yy), wrap(d, v["caption"], self.fonts.get(14), w - 28, 1)[0],
                   font=self.fonts.get(14), fill=(121, 192, 255))

    # -------- full-screen cards
    def card(self, lines: Sequence[Tuple[str, int, Tuple[int, int, int], bool]], seconds: float,
             background=None):
        img = Image.new("RGB", (W, H), BG)
        if background is not None:
            bg = Image.fromarray(np.asarray(background)[:, :, :3].astype("uint8")).resize((W, H))
            img = Image.blend(img, bg, 0.22)
        d = ImageDraw.Draw(img)
        blocks = []
        for text, size, color, bold in lines:
            f = self.fonts.get(size, bold, text)
            for ln in wrap(d, text, f, W - 200, 3) if text else [""]:
                blocks.append((ln, f, color, size))
        total = sum(int(s * 1.45) for *_, s in blocks)
        yy = (H - total) / 2
        for ln, f, color, size in blocks:
            tw = d.textlength(ln, font=f)
            d.text(((W - tw) / 2, yy), ln, font=f, fill=color)
            yy += int(size * 1.45)
        self.push(img, int(seconds * self.fps))

    def close(self, sheet_path: Optional[str] = None):
        self.writer.close()
        if sheet_path and self.keyframes:
            cols, tw, th = 4, 320, 180
            rows = math.ceil(len(self.keyframes) / cols)
            sheet = Image.new("RGB", (cols * tw, rows * (th + 22)), BG)
            d = ImageDraw.Draw(sheet)
            for i, (label, im) in enumerate(self.keyframes):
                cx, cy = (i % cols) * tw, (i // cols) * (th + 22)
                sheet.paste(im.resize((tw, th)), (cx, cy))
                d.text((cx + 6, cy + th + 3), label[:48], font=self.fonts.get(13, False, label), fill=INK)
            sheet.save(sheet_path)


class NullRecorder:
    """Same interface as Recorder, records nothing (benchmark runs)."""

    def __init__(self, *a, **kw):
        self.path, self.frames, self.mapview, self.info_fn, self.last_event = None, 0, None, None, None
        self.view: Dict[str, Any] = {}

    def set(self, **kw):
        self.view.update(kw)

    def push(self, *a, **kw):
        pass

    capture = hold = keyframe = card = push

    def close(self, *a, **kw):
        pass
