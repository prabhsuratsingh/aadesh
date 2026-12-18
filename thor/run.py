"""Run Aadesh in AI2-THOR and record the episodes as videos.

    # see which rooms have which objects/locations (no model needed)
    python -m thor.run scan --cloud

    # debug the 3D side with the reference plans (no model, fast)
    python -m thor.run run --cloud --plan-only --only 01_store_apple_en

    # the real thing: v4 decides, THOR executes, the shield checks every step
    python -m thor.run run --cloud --backend vllm

Outputs go to results/thor/: one .mp4 and a keyframe sheet per episode, reel.mp4
(all episodes back to back), summary.json and summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from thor.episode import EpisodeRunner, container_problems, episode_requirements  # noqa: E402
from thor.mapping import WorldMap, build_world_map, requirements_problems  # noqa: E402
from thor.render import Fonts  # noqa: E402
from thor.robot import ThorRobot  # noqa: E402

KITCHENS = [f"FloorPlan{i}" for i in range(1, 31)]
LIVING = [f"FloorPlan{i}" for i in range(201, 231)]
MAP_KEYS = ("position", "rotation", "orthographic", "orthographicSize", "fieldOfView")


def make_controller(a):
    from ai2thor.controller import Controller
    kw = dict(agentMode="default", visibilityDistance=getattr(a, "visibility", 1.5), gridSize=0.25, snapToGrid=False, rotateStepDegrees=90,
              width=a.width, height=a.height, fieldOfView=90, renderDepthImage=bool(getattr(a, "depth", False)),
              renderInstanceSegmentation=bool(getattr(a, "depth", False)))
    if a.cloud:
        from ai2thor.platform import CloudRendering
        kw["platform"] = CloudRendering
    return Controller(scene="FloorPlan1", **kw)


_PROCTHOR = None


def load_scene(c, spec: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Reset to ``spec``; add a top-down camera. Returns (label, map pose or None)."""
    global _PROCTHOR
    if spec.startswith("procthor:"):
        if _PROCTHOR is None:
            import prior
            _PROCTHOR = prior.load_dataset("procthor-10k")
        idx = int(spec.split(":", 1)[1])
        c.reset(scene=_PROCTHOR["train"][idx])
        label = f"ProcTHOR house {idx}"
    else:
        c.reset(scene=spec)
        label = spec
    pose = None
    ev = c.step(action="GetMapViewCameraProperties")
    if ev.metadata.get("lastActionSuccess") and ev.metadata.get("actionReturn"):
        pose = dict(ev.metadata["actionReturn"])
        for attempt in (dict(pose, skyboxColor="white"), {k: v for k, v in pose.items() if k in MAP_KEYS}):
            ev2 = c.step(action="AddThirdPartyCamera", **attempt)
            if ev2.metadata.get("lastActionSuccess"):
                break
        else:
            print(f"  top-down camera not available ({ev2.metadata.get('errorMessage')}); drawing a schematic map")
            pose = None
    else:
        print(f"  GetMapViewCameraProperties failed ({ev.metadata.get('errorMessage')}); drawing a schematic map")
    if pose is not None and "orthographicSize" not in pose:
        pose = None
    return label, pose


def candidates(spec: str) -> List[str]:
    if spec == "auto:kitchen":
        return KITCHENS
    if spec == "auto:living":
        return LIVING
    return [spec]


def scan(c, specs: List[str]) -> Dict[str, Any]:
    out = {}
    for spec in specs:
        try:
            label, pose = load_scene(c, spec)
            robot = ThorRobot(c, WorldMap())
            wm = build_world_map(robot.meta["objects"], robot.reachable)
            out[spec] = dict(wm.to_json(), map_camera=pose is not None)
            print(f"{spec:14s} locations: {', '.join(wm.locations):70s} containers: {','.join(wm.containers)}")
            print(f"{'':14s} objects: {', '.join(sorted(wm.objects))}")
        except Exception as e:  # keep scanning
            out[spec] = {"error": repr(e)}
            print(f"{spec}: {e!r}")
    return out


def concat(videos: List[str], out: str):
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = "ffmpeg"
    lst = out + ".txt"
    with open(lst, "w", encoding="utf-8") as f:
        for v in videos:
            f.write(f"file '{os.path.abspath(v)}'\n")
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
    os.remove(lst)
    if r.returncode != 0:
        print("  reel: ffmpeg concat failed")


def summary_md(results: List[Dict[str, Any]]) -> str:
    lines = ["| episode | room | language | decision (expected) | re-plans | goal: world model / THOR | outcome |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    fmt = {True: "yes", False: "no", None: "-"}
    for r in results:
        if r.get("status") != "ok":
            lines.append(f"| {r['id']} | {r.get('scene', '')} | {r.get('language', '')} | - | - | - | "
                         f"{r.get('status')}: {'; '.join(r.get('problems', []))[:90]} |")
            continue
        dec = f"{r['decision']} ({r['expect']})" if r.get("expect") else r["decision"]
        lines.append(f"| {r['id']} | {r['scene']} | {r['language']} | {dec} | {r['replans']} | "
                     f"{fmt[r['goal_met_world_model']]} / {fmt[r['goal_met_thor']]} | {r['headline']} |")
    return "\n".join(lines) + "\n"


def run(a):
    with open(a.episodes, encoding="utf-8") as f:
        episodes = json.load(f)["episodes"]
    if a.only:
        keep = set(a.only.split(","))
        episodes = [e for e in episodes if e["id"] in keep or e["id"].split("_")[0] in keep]
    os.makedirs(a.out, exist_ok=True)
    fonts = Fonts(a.fonts)
    for w in fonts.warnings:
        print("WARNING:", w)
    model = None
    if not a.plan_only:
        from demo.backend import Model
        print(f"loading {a.model} ({a.backend}) ...")
        model = Model(a.model, a.backend, gpu_memory_utilization=a.gpu_mem)
    c = make_controller(a)
    choice_path = os.path.join(a.out, "scene_choice.json")
    choice = json.load(open(choice_path, encoding="utf-8")) if os.path.exists(choice_path) else {}
    results = []
    for ep in episodes:
        print(f"\n== {ep['id']}: {ep['instruction']}")
        specs = candidates(a.scene or ep.get("scene", "auto:kitchen"))
        if ep["id"] in choice and choice[ep["id"]] in specs:
            specs = [choice[ep["id"]]] + [s for s in specs if s != choice[ep["id"]]]
        res, tried = None, []
        for spec in specs:
            # cheap requirement check before building a runner
            label, pose = load_scene(c, spec)
            robot = ThorRobot(c, WorldMap())
            wm = build_world_map(robot.meta["objects"], robot.reachable)
            objs, locs = episode_requirements(ep)
            probs = requirements_problems(wm, objs, locs) + container_problems(wm, ep)
            if probs:
                tried.append(f"{spec}: {'; '.join(probs)}")
                continue
            runner = EpisodeRunner(c, fonts, a.out, model=model, plan_only=a.plan_only, shield=not a.no_shield, imagine=a.imagine,
                                   max_replans=a.max_replans, fps=a.fps, map_pose=pose,
                                   map_size=(a.width, a.height), scene_label=label)
            t = time.time()
            res = runner.run(dict(ep))
            if res.get("status") == "skipped":
                tried.append(f"{spec}: {'; '.join(res.get('problems', []))}")
                res = None
                continue
            choice[ep["id"]] = spec
            print(f"  {label}: {res.get('headline', res.get('status'))}  "
                  f"[{res.get('seconds', 0)}s video, {time.time() - t:.0f}s wall]")
            for n in res.get("thor_notes", []):
                print("   note:", n)
            if res.get("sync_mismatches"):
                print("   world model vs THOR differ:", res["sync_mismatches"][:3])
            break
        if res is None:
            res = {"id": ep["id"], "language": ep.get("language"), "status": "skipped",
                   "problems": tried[-3:] or ["no candidate room"]}
            print("  skipped:", *tried[-3:], sep="\n    ")
        results.append(res)
        with open(choice_path, "w", encoding="utf-8") as f:
            json.dump(choice, f, indent=1)
        with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(results))
    videos = [r["video"] for r in results if r.get("video")]
    if len(videos) > 1:
        concat(videos, os.path.join(a.out, "reel.mp4"))
    print("\n" + summary_md(results))
    c.stop()


def check(a):
    """Start THOR, render one frame and the top-down map, test a few actions. ~1 minute."""
    import numpy as np
    from PIL import Image
    t = time.time()
    c = make_controller(a)
    print(f"controller up in {time.time() - t:.0f}s; ai2thor build ok")
    label, pose = load_scene(c, "FloorPlan1")
    robot = ThorRobot(c, WorldMap())
    wm = build_world_map(robot.meta["objects"], robot.reachable)
    print(f"{label}: {len(robot.reachable)} reachable positions; locations {wm.locations}; "
          f"containers {sorted(wm.containers)}; objects {sorted(wm.objects)}")
    print("map camera:", "rendered" if pose else "schematic fallback")
    ok = []
    if "fridge" in wm.containers:
        robot.approach(wm.containers["fridge"])
        ok.append(("OpenObject fridge", robot.ok(robot.act("OpenObject", objectId=wm.containers["fridge"], openness=1.0))))
    target = next((wm.objects[n] for n in ("apple", "bread", "tomato", "coffee_mug") if n in wm.objects), None)
    if target:
        vis = robot.approach(target)
        ok.append((f"approach+PickupObject {wm.name_of(target)} (visible={vis})",
                   robot.ok(robot.act("PickupObject", objectId=target))))
        ok.append(("MoveHeldObject", robot.ok(robot.act("MoveHeldObject", ahead=0.1, right=0.0, up=0.05,
                                                        forceVisible=False))))
    for name, good in ok:
        print(f"  {'ok  ' if good else 'FAIL'} {name}" + ("" if good else f": {robot.meta.get('errorMessage')}"))
    os.makedirs(a.out, exist_ok=True)
    frames = [np.asarray(c.last_event.frame)]
    if c.last_event.third_party_camera_frames:
        frames.append(np.asarray(c.last_event.third_party_camera_frames[0])[:, :, :3])
    img = Image.fromarray(np.concatenate([f[:, :, :3] for f in frames], axis=1).astype("uint8"))
    path = os.path.join(a.out, "check.png")
    img.save(path)
    fonts = Fonts(None)
    for w in fonts.warnings:
        print("WARNING:", w)
    print(f"wrote {path} (robot camera | top-down map). Look at it before a full run.")
    c.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "scan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--cloud", action="store_true", help="headless GPU rendering (no X server)")
        p.add_argument("--width", type=int, default=720)
        p.add_argument("--height", type=int, default=540)
        p.add_argument("--out", default=os.path.join(ROOT, "results", "thor"))
    sub.choices["scan"].add_argument("--scenes", default="auto:kitchen,auto:living",
                                     help="comma list: FloorPlan names, auto:kitchen, auto:living, procthor:N")
    r = sub.choices["run"]
    r.add_argument("--episodes", default=os.path.join(ROOT, "thor", "episodes.json"))
    r.add_argument("--only", help="comma list of episode ids (or their number prefixes, e.g. 01,04)")
    r.add_argument("--scene", help="force one room for every episode (e.g. FloorPlan12)")
    r.add_argument("--model", default="prabhsurat/aadesh-qwen3.5-4b")
    r.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    r.add_argument("--gpu-mem", type=float, default=0.6, help="vLLM share of GPU memory (THOR needs some too)")
    r.add_argument("--plan-only", action="store_true", help="no model: run each episode's reference plan")
    r.add_argument("--no-shield", action="store_true")
    r.add_argument("--imagine", action="store_true", help="v5+: imagine each plan in the model's world model before acting")
    r.add_argument("--max-replans", type=int, default=2)
    r.add_argument("--fps", type=int, default=15)
    r.add_argument("--fonts", help="extra directory with Noto .ttf files")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a)
    elif a.cmd == "scan":
        c = make_controller(a)
        specs = [s for spec in a.scenes.split(",") for s in candidates(spec.strip())]
        os.makedirs(a.out, exist_ok=True)
        res = scan(c, specs)
        with open(os.path.join(a.out, "scan.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"\nwrote {os.path.join(a.out, 'scan.json')}")
        c.stop()
    else:
        run(a)


if __name__ == "__main__":
    main()
