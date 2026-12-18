"""Back-projection and surface assignment, with synthetic cameras."""

import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from thor.geometry import assign_place, backproject, depth_at, mask_point, nearest_place, project  # noqa: E402


def test_round_trip_any_pose():
    rng = random.Random(0)
    for _ in range(200):
        cam = {"pos": [rng.uniform(-3, 3), 1.5, rng.uniform(-3, 3)], "yaw": rng.uniform(0, 360),
               "horizon": rng.uniform(-30, 60), "fov": 90.0, "width": 640, "height": 360}
        u, v, d = rng.uniform(0, 640), rng.uniform(0, 360), rng.uniform(0.3, 4)
        pt = backproject(u, v, d, cam)
        u2, v2, d2 = project(pt, cam)
        assert abs(u - u2) < 1e-6 and abs(v - v2) < 1e-6 and abs(d - d2) < 1e-9


def test_conventions():
    cam = {"pos": [0, 1.5, 0], "yaw": 0, "horizon": 0, "fov": 90.0, "width": 640, "height": 360}
    x, y, z = backproject(320, 180, 2.0, cam)          # image centre, yaw 0: straight ahead (+z)
    assert abs(x) < 1e-9 and abs(y - 1.5) < 1e-9 and abs(z - 2) < 1e-9
    assert backproject(640, 180, 2.0, cam)[0] > 0      # right of the image is +x
    cam90 = dict(cam, yaw=90)
    assert abs(backproject(320, 180, 2.0, cam90)[0] - 2) < 1e-9   # yaw 90 looks along +x
    down = dict(cam, horizon=30)
    assert backproject(320, 180, 2.0, down)[1] < 1.5   # positive horizon looks down


def test_assignment_prefers_inside_then_most_specific_surface():
    counter = {"place": "kitchen_counter", "inside": False, "center": [0, 0.45, 0], "size": [2.0, 0.9, 0.6]}
    sink = {"place": "sink", "inside": False, "center": [0.3, 0.85, 0], "size": [0.5, 0.15, 0.4]}
    fridge = {"place": "fridge", "inside": True, "center": [2, 0.9, 0], "size": [0.8, 1.8, 0.7]}
    table = {"place": "dining_table", "inside": False, "center": [0, 0.38, 2], "size": [1.2, 0.76, 0.8]}
    recs = [counter, sink, fridge, table]
    assert assign_place((-0.6, 0.95, 0.1), recs) == "kitchen_counter"
    assert assign_place((0.3, 0.88, 0.05), recs) == "sink"
    assert assign_place((2.1, 1.0, 0.1), recs) == "fridge"
    assert assign_place((0.2, 0.82, 2.1), recs) == "dining_table"
    assert assign_place((5, 1, 5), recs) is None
    # the two v1 mistakes from the iTHOR camera track
    shelf_under = {"place": "shelf", "inside": False, "center": [0, 0.35, 2], "size": [1.0, 0.04, 0.6]}
    assert assign_place((0.2, 0.82, 2.1), recs + [shelf_under]) == "dining_table"
    sink_cab = {"place": "cabinet", "inside": True, "center": [0.3, 0.45, 0], "size": [0.6, 0.9, 0.5]}
    assert assign_place((0.3, 0.84, 0.05), [counter, sink, sink_cab]) == "sink"
    assert assign_place((0.3, 0.3, 0.05), [counter, sink, dict(sink_cab)]) == "cabinet"
    assert nearest_place((0.0, 0.8, 2.5), recs) == "dining_table"


def test_end_to_end_with_a_rendered_depth_image():
    """Render a flat table top as a depth image, pick a pixel, recover the table."""
    cam = {"pos": [0, 1.5, 0], "yaw": 0, "horizon": 35, "fov": 90.0, "width": 64, "height": 36}
    table = {"place": "dining_table", "inside": False, "center": [0, 0.38, 1.5], "size": [1.2, 0.76, 0.8]}
    depth = np.zeros((36, 64), dtype=np.float32)
    top = 0.76 + 0.03  # an object sitting on the table
    for v in range(36):
        for u in range(64):
            ray = backproject(u, v, 1.0, cam)
            dy = ray[1] - 1.5
            if dy < 0:
                t = (top - 1.5) / dy
                depth[v, u] = t  # depth along forward axis scales with t for unit-depth rays
    u, v, _ = project((0.1, top, 1.5), cam)
    from thor.geometry import place_of_pixel
    assert place_of_pixel(u, v, depth, cam, [table]) == "dining_table"
    assert depth_at(np.zeros((4, 4)), 1, 1) is None


def test_mask_point_lies_on_the_mask():
    m = np.zeros((20, 20), dtype=bool)
    m[2:18, 2:5] = True
    m[2:5, 2:18] = True  # an L shape: its centroid is off the mask
    u, v, n = mask_point(m)
    assert m[int(v), int(u)] and n == m.sum()


def test_geometry_overrides_the_models_place_in_the_merge():
    from thor.geometry import project
    from thor.perception_data import geo_places, merge_views
    cam = {"pos": [0, 1.5, 0], "yaw": 0, "horizon": 35, "fov": 90.0, "width": 64, "height": 36}
    table = {"place": "dining_table", "inside": False, "center": [0, 0.38, 1.5], "size": [1.2, 0.76, 0.8]}
    depth = np.zeros((36, 64), dtype=np.float32)
    top = 0.79
    for v in range(36):
        for u in range(64):
            dy = backproject(u, v, 1.0, cam)[1] - 1.5
            if dy < 0:
                depth[v, u] = (top - 1.5) / dy
    u, v, _ = project((0.1, top, 1.5), cam)
    view = {"objects": {"apple": "kitchen_counter"}, "points": {"apple": [u / 64 * 1000, v / 36 * 1000]},
            "stove_on": None, "open": {}}
    geo = [geo_places(view, depth, cam, [table])]
    assert geo == [{"apple": "dining_table"}]
    assert merge_views([view], geo)["objects"]["apple"]["location"] == "dining_table"
    assert merge_views([view])["objects"]["apple"]["location"] == "kitchen_counter"


def test_near_tie_goes_to_the_smaller_surface():
    # sink basin / stove top a few cm below the counter top around it: object resting in it
    counter = {"place": "kitchen_counter", "inside": False, "center": [0, 0.45, 0], "size": [2.0, 0.92, 0.6]}
    basin = {"place": "sink", "inside": False, "center": [0.3, 0.80, 0], "size": [0.5, 0.06, 0.4]}
    stove = {"place": "stove", "inside": False, "center": [-0.6, 0.86, 0], "size": [0.6, 0.04, 0.5]}
    recs = [counter, basin, stove]
    pt_sink, pt_stove = (0.3, 0.95, 0.05), (-0.6, 0.97, 0.0)
    assert assign_place(pt_sink, recs, rule="highest") == "kitchen_counter"   # the bug seen on the dataset
    assert assign_place(pt_sink, recs, rule="tie10") == "sink"
    assert assign_place(pt_stove, recs, rule="tie10") == "stove"
    # a shelf well below a table still loses under the tie rule
    table = {"place": "dining_table", "inside": False, "center": [0, 0.75, 2], "size": [1.2, 0.05, 0.8]}
    shelf = {"place": "shelf", "inside": False, "center": [0, 0.45, 2], "size": [1.0, 0.04, 0.6]}
    assert assign_place((0.2, 0.82, 2.1), [table, shelf], rule="tie10") == "dining_table"
    assert assign_place((0.2, 0.82, 2.1), [table, shelf], rule="v1") == "shelf"
