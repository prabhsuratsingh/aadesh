"""Build the highlight reel, web clips and paper stills from the recorded episodes.

    python scripts/make_reel.py --thor results/recordings/thor --robocasa results/recordings/robocasa \
        --out results/recordings

Writes, under ``--out``:
- ``aadesh_reel.mp4``: about 2 minutes. Title card, then up to three episodes from each simulator
  sped up 1.6x, each led by a short caption card, then an end card.
- ``web/``: each episode as a web-friendly MP4 (H.264, faststart) plus a poster PNG.
- ``paper/thor.png`` and ``paper/robocasa.png``: stills for the paper's figure.

Every piece shares one size, frame rate and encoder, so the reel is joined without re-encoding.
"""
import argparse
import json
import os
import shutil
import subprocess

W, H, FPS = 1280, 720, 15
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(args):
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error"] + args, check=True)


def card(path, lines, seconds):
    """A still card, encoded with the reel's settings."""
    import sys
    from PIL import Image, ImageDraw
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from thor.render import BG, Fonts, draw_text, wrap
    fonts = Fonts(None)
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = H // 2 - sum(size + 14 for _, size, _, _ in lines) // 2
    for text, size, col, bold in lines:
        for line in wrap(d, text, fonts.get(size, bold), W - 240, 3) or [""]:
            draw_text(d, (120, y), line, fonts.get(size, bold), col)
            y += size + 14
    png = path[:-4] + ".png"
    img.save(png)
    tmp = path[:-4] + ".part.mp4"
    run(["-framerate", str(FPS), "-i", png, "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}"] + ENC + [tmp])
    os.replace(tmp, path)


def speed(src, dst, factor):
    tmp = dst[:-4] + ".part.mp4"
    run(["-i", src, "-vf", f"setpts=PTS/{factor},scale={W}:{H},fps={FPS}", "-an"] + ENC + [tmp])
    os.replace(tmp, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thor", required=True)
    ap.add_argument("--robocasa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-sim", type=int, default=3)
    ap.add_argument("--speed", type=float, default=1.6)
    ap.add_argument("--thor-ids", default="", help="comma-separated episode ids, in reel order (default: first --per-sim)")
    ap.add_argument("--robocasa-ids", default="")
    ap.add_argument("--still-thor", default="", help="still file name for paper/thor.png (default: first episode's first)")
    ap.add_argument("--still-robocasa", default="")
    ap.add_argument("--skip-web", action="store_true", help="the web clips already exist")
    a = ap.parse_args()
    INK, MUTED = (230, 233, 239), (154, 164, 178)
    parts_dir = os.path.join(a.out, "reel_parts")
    web = os.path.join(a.out, "web")
    paper = os.path.join(a.out, "paper")
    for d in (parts_dir, web, paper):
        os.makedirs(d, exist_ok=True)

    def local(folder, path):   # episodes.json holds the box's absolute paths; the files sit beside it
        return path if os.path.exists(path) else os.path.join(folder, os.path.relpath(path, os.path.dirname(
            os.path.dirname(path))) if "/stills/" in path else os.path.basename(path))

    sims = []
    for name, folder, order in (("AI2-THOR", a.thor, a.thor_ids), ("RoboCasa, GR1 humanoid", a.robocasa, a.robocasa_ids)):
        eps = [e for e in json.load(open(os.path.join(folder, "episodes.json"), encoding="utf-8"))
               if e.get("status") == "ok" and e.get("success")]
        for e in eps:
            e["video"] = local(folder, e["video"])
            e["stills"] = [local(folder, p) for p in e.get("stills", [])]
        if order:
            byid = {e["id"]: e for e in eps}
            reel = [byid[i] for i in order.split(",")]
        else:
            reel = eps[: a.per_sim]
        sims.append((name, folder, eps, reel))

    # web clips and posters, every successful episode
    for name, folder, eps, reel in ([] if a.skip_web else sims):
        for e in eps:
            dst = os.path.join(web, os.path.basename(e["video"]))
            run(["-i", e["video"], "-movflags", "+faststart"] + ENC + [dst])
            if e.get("stills"):
                shutil.copy(e["stills"][0], dst[:-4] + "_poster.png")

    # paper stills: the first look of the first episode of each simulator
    for (name, folder, eps, reel), fname, pick in zip(sims, ("thor.png", "robocasa.png"),
                                                       (a.still_thor, a.still_robocasa)):
        if pick:
            shutil.copy(os.path.join(folder, "stills", pick), os.path.join(paper, fname))
        elif eps and eps[0].get("stills"):
            shutil.copy(eps[0]["stills"][0], os.path.join(paper, fname))

    # reel
    parts = []
    p = os.path.join(parts_dir, "00_title.mp4")
    card(p, [("Aadesh", 76, INK, True), ("Look before you act.", 38, INK, False), ("", 6, INK, False),
             ("A 4B model that turns instructions in English, Hinglish, Hindi, Punjabi, Tamil and Bengali into "
              "safe robot plans, questions or refusals.", 22, MUTED, False),
             ("Here in two 3D simulators it never trained on, knowing only what its camera has seen.",
              22, MUTED, False), ("", 6, INK, False), ("Model: Aadesh v15 (research version)", 18, MUTED, False)], 5.5)
    parts.append(p)
    k = 1
    for name, folder, eps, reel in sims:
        p = os.path.join(parts_dir, f"{k:02d}_sim.mp4")
        card(p, [(name, 44, INK, True), ("Never seen in training. What the robot knows comes from its camera.",
                                          22, MUTED, False)], 2.5)
        parts.append(p)
        k += 1
        for e in reel:
            p = os.path.join(parts_dir, f"{k:02d}_{e['id']}.mp4")
            speed(e["video"], p, a.speed)
            parts.append(p)
            k += 1
    p = os.path.join(parts_dir, f"{k:02d}_end.mp4")
    card(p, [("Aadesh", 44, INK, True), ("github.com/prabhsuratsingh/aadesh", 24, INK, False),
             ("huggingface.co/prabhsurat/aadesh-qwen3.5-4b", 24, INK, False), ("", 8, INK, False),
             ("Skills are scripted in both simulators; people are markers. Videos are sped up 1.6x.",
              18, MUTED, False)], 4.0)
    parts.append(p)
    lst = os.path.join(parts_dir, "list.txt")
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")
    tmp = os.path.join(a.out, "aadesh_reel.part.mp4")
    run(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", tmp])
    os.replace(tmp, os.path.join(a.out, "aadesh_reel.mp4"))
    print("wrote", os.path.join(a.out, "aadesh_reel.mp4"))


if __name__ == "__main__":
    main()
