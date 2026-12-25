"""First run on a new box: does every piece of the RoboCasa bridge work?

Builds two target kitchens with the GR1 humanoid, arranges a small task, then checks each piece and
prints PASS/FAIL lines: fixtures found, objects landing where the task says, navigation to every
place, the head camera's view, pick, place, open/close and the stove. Saves camera frames to
results/robocasa/probe_*.png. Send the output if any line says FAIL.

    MUJOCO_GL=egl python -m robocasa_bridge.probe
"""

from __future__ import annotations

import os
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "results", "robocasa")


def check(name, fn):
    try:
        ok, info = fn()
    except Exception as e:   # noqa: BLE001
        ok, info = False, f"{type(e).__name__}: {e}"
        traceback.print_exc(limit=2)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {info}", flush=True)
    return ok


def main():
    import numpy as np
    from PIL import Image
    import robocasa_bridge.env as E
    os.makedirs(OUT, exist_ok=True)
    truth = {"robot": {"location": "kitchen_counter", "holding": None, "battery": 100},
             "objects": {"apple": {"location": "kitchen_counter"}, "coffee_mug": {"location": "kitchen_counter"},
                         "milk_carton": {"location": "fridge"}, "bowl": {"location": "sink"}},
             "people": {}, "containers": {"fridge": {"open": False}, "drawer": {"open": False},
                                          "cabinet": {"open": False}}, "stove_on": False}
    all_ok = True
    for ls in [(1, 1), (2, 2)]:
        print(f"== kitchen {ls}")
        t0 = time.time()
        env = E.make_env(ls, {"truth": truth}, seed=0)
        env.reset()
        print(f"  built in {time.time() - t0:.0f}s; cameras: {[c for c in env.sim.model.camera_names if 'robot0' in c]}")
        br = E.Bridge(env, truth)
        print(f"  view cameras (union): {br.view_cameras}")
        all_ok &= check("fixtures for our places", lambda: (
            {"kitchen_counter", "sink", "fridge"} <= set(br.place_fx), f"places {sorted(br.place_fx)}, containers {sorted(br.cont_fx)}"))
        all_ok &= check("inventory", lambda: (True, E.fixture_inventory(env)))
        all_ok &= check("each place has its own fixture", lambda: (
            len({id(f) for f in br.place_fx.values()}) == len(br.place_fx),
            {p: f.name for p, f in br.place_fx.items()}))
        br.settle(100)
        all_ok &= check("objects land where the task says", lambda: (
            all(br.locate(o) == i["location"] for o, i in truth["objects"].items()),
            {o: (i["location"], br.locate(o)) for o, i in truth["objects"].items()}))
        all_ok &= check("head camera sees its own place", lambda: (
            "kitchen_counter" in br.view()["locations"], br.view()))
        Image.fromarray(br.frame()).save(os.path.join(OUT, f"probe_{ls[0]}_start.png"))
        for loc in sorted(br.place_fx):
            all_ok &= check(f"navigate to {loc} and see it", lambda loc=loc: (
                br.go(loc)[0] and loc in br.view()["locations"],
                f'{br.view()["locations"]}, pixels of {loc}: {br.pixels().get("place:" + loc, 0)}'))
            Image.fromarray(br.frame()).save(os.path.join(OUT, f"probe_{ls[0]}_{loc}.png"))
        br.go("kitchen_counter")
        all_ok &= check("pick apple", lambda: br.run({"skill": "pick", "object": "apple"}))
        all_ok &= check("carry apple to the sink", lambda: br.run({"skill": "navigate", "location": "sink"}))
        all_ok &= check("place apple in the sink", lambda: (
            br.run({"skill": "place", "object": "apple", "location": "sink"})[0], br.locate("apple")))
        if "fridge" in br.cont_fx:
            br.go("fridge")
            all_ok &= check("open fridge", lambda: (br.run({"skill": "open", "container": "fridge"})[0] and br.is_open("fridge"), br.is_open("fridge")))
            all_ok &= check("camera sees inside the open fridge", lambda: ("fridge" in br.view()["containers"], br.view()))
            Image.fromarray(br.frame()).save(os.path.join(OUT, f"probe_{ls[0]}_fridge_open.png"))
            all_ok &= check("close fridge", lambda: (br.run({"skill": "close", "container": "fridge"})[0] and br.is_open("fridge") is False, br.is_open("fridge")))
        if "stove" in br.place_fx:
            all_ok &= check("stove knob on", lambda: br.run({"skill": "toggle_stove", "state": "on"}))
        env.close()
    print("ALL PASS" if all_ok else "SOME CHECKS FAILED: send this output")


if __name__ == "__main__":
    main()
