"""A RoboCasa kitchen arranged to match one of our tasks, and a GR1 humanoid that runs our skills.

The skills are scripted and kinematic, as in the AI2-THOR bridge: navigation sets the humanoid's
floating base in front of a fixture, a held object rides at the right hand, and placing samples a
free spot in the target fixture's region and lets physics settle it. This tests the planner in a new
house, body and object set, not grasping.

Needs robosuite (master) + robocasa + kitchen assets; run scripts/setup_robocasa.sh on the box.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models.fixtures import FixtureType
from robocasa.models.fixtures.fixture_utils import fixture_is_type
import robocasa.utils.env_utils as EnvUtils
import robocasa.utils.object_utils as OU

from aadesh_sim.world import CONTAINERS
from robocasa_bridge.mapping import CONTAINER_FIXTURES, OBJECT_CATS, PLACE_FIXTURES

ROBOT = "GR1FloatingBody"
# placement area per fixture of ours (m): small for a sink or drawer, roomy on a counter
PLACE_SIZE = {"kitchen_counter": (0.60, 0.40), "dining_table": (0.50, 0.40), "sink": (0.25, 0.25),
              "stove": (0.30, 0.30), "shelf": (0.40, 0.20), "fridge": (0.30, 0.20), "drawer": (0.25, 0.20),
              "cabinet": (0.30, 0.20)}
PARK = np.array([0.0, 0.0, -5.0])     # handed-over objects leave the kitchen


def _ftype(name: str) -> FixtureType:
    return getattr(FixtureType, name)


class AadeshKitchen(Kitchen):
    """``aadesh_task`` = {"truth": our scene} or None (an empty kitchen, for the inventory)."""

    def __init__(self, aadesh_task: Optional[Dict[str, Any]] = None, *args, **kwargs):
        self.aadesh_task = aadesh_task or {}
        super().__init__(*args, **kwargs)

    # ---- which fixture is which of our places
    def _pick(self, names, ref=None, used=()):
        """A fixture of the first type in ``names`` that no other place of ours already uses; the
        one closest to ``ref`` when given (a drawer by the counter, a cabinet by the shelf)."""
        used_ids = {id(u) for u in used}
        for n in names:
            try:
                cands = self.get_fixture(_ftype(n), return_all=True) or []
            except Exception:   # noqa: BLE001
                cands = []
            cands = [f for f in cands if id(f) not in used_ids]
            if not cands:
                continue
            if ref is not None:
                cands.sort(key=lambda f: OU.fixture_pairwise_dist(ref, f))
                return cands[0]
            return cands[int(self.rng.integers(len(cands)))]
        return None

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.place_fx: Dict[str, Any] = {}
        self.cont_fx: Dict[str, Any] = {}
        for place, names in PLACE_FIXTURES.items():
            f = self._pick(names, used=list(self.place_fx.values()))
            if f is not None:
                self.place_fx[place] = self.register_fixture_ref(f"aadesh_{place}", dict(id=f))
        for cont, names in CONTAINER_FIXTURES.items():
            if cont == "fridge":
                f = self.place_fx.get("fridge")
            else:   # a drawer by the counter, a cabinet by the shelf
                ref = self.place_fx.get(CONTAINERS[cont])
                f = self._pick(names, ref=ref, used=list(self.cont_fx.values()))
            if f is not None:
                self.cont_fx[cont] = self.register_fixture_ref(f"aadesh_c_{cont}", dict(id=f))
        truth = self.aadesh_task.get("truth")
        start = truth["robot"]["location"] if truth else None
        self.init_robot_base_ref = self.place_fx.get(start) or self.place_fx.get("kitchen_counter") \
            or next(iter(self.place_fx.values()), None)

    # ---- objects: one RoboCasa instance per object of ours, named after it
    def _get_obj_cfgs(self):
        truth = self.aadesh_task.get("truth")
        if not truth:
            return []
        held = truth["robot"].get("holding")
        cfgs = []
        for name, info in truth["objects"].items():
            cat = OBJECT_CATS.get(name)
            if not cat:
                continue
            loc = info.get("location")
            if name == held or loc == "robot":
                where = truth["robot"]["location"] if truth["robot"]["location"] in self.place_fx else "kitchen_counter"
                fx = self.place_fx.get(where)
            elif loc in self.cont_fx:
                where, fx = loc, self.cont_fx[loc]
            else:
                where, fx = loc, self.place_fx.get(loc)
            if fx is None:
                continue
            cfgs.append(dict(name=name, obj_groups=cat, graspable=None,   # kinematic holds: no grasp filter
                             placement=dict(fixture=fx, size=PLACE_SIZE.get(where, (0.30, 0.30)), pos=(None, None))))
        return cfgs

    def _setup_scene(self):
        super()._setup_scene()
        truth = self.aadesh_task.get("truth")
        if not truth:
            return
        for c, f in self.cont_fx.items():
            if truth.get("containers", {}).get(c, {}).get("open"):
                f.open_door(env=self)
            else:
                try:
                    f.close_door(env=self)
                except Exception:   # noqa: BLE001
                    pass
        stove = self.place_fx.get("stove")
        if stove is not None and truth.get("stove_on"):
            for knob in [k for k, j in stove.knob_joints.items() if j is not None][:1]:
                stove.set_knob_state(env=self, rng=self.rng, knob=knob, mode="on")

    def _check_success(self):
        return False


def all_registries() -> tuple:
    """Every object library RoboCasa knows (the default uses two; some of our categories need another)."""
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
    regs = set()
    for v in OBJ_CATEGORIES.values():
        if isinstance(v, dict):
            regs |= set(v)
    return tuple(sorted(regs)) or ("objaverse", "lightwheel")


def make_env(layout_style: Tuple[int, int], task: Optional[Dict[str, Any]], seed: int = 0,
             camera: str = "robot0_robotview", size: int = 256):
    import robosuite
    from robosuite.controllers import load_composite_controller_config
    return robosuite.make(
        env_name="AadeshKitchen", robots=ROBOT, aadesh_task=task,
        controller_configs=load_composite_controller_config(controller=None, robot=ROBOT),
        layout_and_style_ids=[tuple(layout_style)], obj_instance_split=None, seed=seed,   # all instances
        obj_registries=all_registries(),   # some of our categories exist in one library only
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, ignore_done=True,
        camera_names=[camera], camera_heights=size, camera_widths=size, translucent_robot=False,
        robot_spawn_deviation_pos_x=0.0, robot_spawn_deviation_pos_y=0.0, robot_spawn_deviation_rot=0.0)


def fixture_inventory(env) -> Dict[str, int]:
    """How many fixtures of each type the kitchen has."""
    counts = collections.Counter()
    for f in env.fixtures.values():
        for t in FixtureType:
            try:
                if fixture_is_type(f, t):
                    counts[t.name] += 1
            except Exception:   # noqa: BLE001
                pass
    return dict(counts)


#: v15: the robot's own cameras whose union decides what is seen (head first). Cameras the robot
#: model lacks are skipped. The first RoboCasa run used the head camera alone and missed a quarter
#: of its looks; the base-mounted agent views and the hand cameras see what the head turns past.
VIEW_CAMERAS = ["robot0_robotview", "robot0_agentview_center", "robot0_agentview_left",
                "robot0_agentview_right", "robot0_eye_in_hand_left", "robot0_eye_in_hand_right"]


class Bridge:
    """Our skills on the humanoid, kinematically. ``run(call) -> (ok, error)``."""

    def __init__(self, env, truth: Dict[str, Any], camera: str = "robot0_robotview", size: int = 256,
                 multi_camera: bool = True):
        self.env, self.sim = env, env.sim
        self.robot = env.robots[0]
        self.place_fx, self.cont_fx = env.place_fx, env.cont_fx
        self.here = truth["robot"]["location"]
        self.held: Optional[str] = None
        self.handed: Dict[str, str] = {}
        self.camera, self.size = camera, size
        self.view_cameras = [c for c in ([camera] + [v for v in VIEW_CAMERAS if v != camera])
                             if self._has_camera(c)] if multi_camera else [camera]
        self._obj_qpos = self._object_qpos_indices()
        self._owner = None
        if self.here in self.place_fx:   # start where the task says, facing it (RoboCasa's spawn may not)
            self.go(self.here)
        held = truth["robot"].get("holding")
        if held and held in env.objects:
            self.held = held
            self._carry()

    # ---- low level
    def _object_qpos_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """qpos and qvel indices of the objects' free joints (7 and 6 entries each)."""
        qp, qv = [], []
        m = self.sim.model
        for obj in self.env.objects.values():
            a = m.get_joint_qpos_addr(obj.joints[0])
            qp += list(range(a[0], a[1]))
            d = int(m.jnt_dofadr[m.joint_name2id(obj.joints[0])])
            qv += list(range(d, d + 6))
        return np.array(sorted(qp), dtype=int), np.array(sorted(qv), dtype=int)

    def _set_obj(self, name: str, pos, quat=None) -> None:
        j = self.env.objects[name].joints[0]
        q = quat if quat is not None else self.sim.data.get_joint_qpos(j)[3:7]
        self.sim.data.set_joint_qpos(j, np.concatenate([np.asarray(pos, float), np.asarray(q, float)]))
        self.sim.data.set_joint_qvel(j, np.zeros(6))

    def obj_pos(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.env.obj_body_id[self.env.objects[name].name]])

    def hand_pos(self) -> np.ndarray:
        sid = self.robot.eef_site_id["right"] if isinstance(self.robot.eef_site_id, dict) else self.robot.eef_site_id
        return np.array(self.sim.data.site_xpos[sid])

    def _carry(self) -> None:
        if self.held:
            self._set_obj(self.held, self.hand_pos() + np.array([0, 0, -0.05]))
        self.sim.forward()

    def settle(self, steps: int = 150) -> None:
        """Let objects fall into place; the robot and a held object stay put."""
        qp_idx, qv_idx = self._obj_qpos
        keep = self.sim.data.qpos.copy()
        pin = np.ones(len(keep), bool)
        pin[qp_idx] = False
        vpin = np.ones(len(self.sim.data.qvel), bool)
        vpin[qv_idx] = False
        for _ in range(steps):
            self.sim.step()
            self.sim.data.qpos[pin] = keep[pin]
            self.sim.data.qvel[vpin] = 0.0
            if self.held:
                self._carry()
        self.sim.forward()

    # ---- where things are
    def locate(self, name: str) -> Optional[str]:
        if name in self.handed:
            return f"person:{self.handed[name]}"
        if name == self.held:
            return "robot"
        for c, f in self.cont_fx.items():
            try:
                if OU.obj_inside_of(self.env, name, f, partial_check=True):
                    return c
            except Exception:   # noqa: BLE001
                pass
        p = self.obj_pos(name)
        best, bd = None, 1e9
        for place, f in self.place_fx.items():
            try:
                if OU.obj_inside_of(self.env, name, f, partial_check=True):
                    return place
            except Exception:   # noqa: BLE001
                pass
            d = float(np.linalg.norm(p[:2] - np.asarray(f.pos)[:2]) - max(f.width, f.depth) / 2)
            if d < bd:
                best, bd = place, d
        return best if bd < 0.35 else None

    def is_open(self, cont: str) -> Optional[bool]:
        f = self.cont_fx.get(cont)
        if f is None:
            return None
        try:
            return bool(f.is_open(env=self.env))
        except Exception:   # noqa: BLE001
            return None

    # ---- moving the body
    def location_pose(self, loc: str):
        f = self.place_fx.get(loc)
        if f is None:
            return None
        return EnvUtils.compute_robot_base_placement_pose(self.env, ref_fixture=f)

    def _center(self) -> np.ndarray:
        return np.array(self.sim.data.site_xpos[self.sim.model.site_name2id("mobilebase0_center")])

    def _set_base(self, pos, yaw_world: float) -> None:
        """Base at ``pos`` facing ``yaw_world``. The yaw hinge pivots 21 cm off the base centre, so
        the translation is corrected against the base's own centre site afterwards."""
        anchor = np.asarray(self.env.init_robot_base_ori_anchor)
        yaw_addr = self.sim.model.get_joint_qpos_addr("mobilebase0_joint_mobile_yaw")
        self.sim.data.qpos[yaw_addr] = float(yaw_world - anchor[2])
        target = np.asarray(pos, float)
        cmd = target.copy()
        for _ in range(3):
            EnvUtils.set_robot_to_position(self.env, cmd)
            self.sim.forward()
            err = target[:2] - self._center()[:2]
            if np.linalg.norm(err) < 0.01:
                break
            cmd[:2] += err

    def go(self, loc: str) -> Tuple[bool, Optional[str]]:
        pose = self.location_pose(loc)
        if pose is None:
            return False, f"no fixture for {loc}"
        pos, ori = pose
        base_yaw = float(np.asarray(ori)[2])
        best, best_px = base_yaw, -1
        for dyaw in (0.0, np.pi / 2, -np.pi / 2, np.pi, np.pi / 4, -np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4):
            self._set_base(pos, base_yaw + dyaw)
            px = self.pixels().get(f"place:{loc}", 0)
            if px > best_px:
                best, best_px = base_yaw + dyaw, px
            if px >= 400:   # clearly facing it: stop looking around
                break
        self._set_base(pos, best)
        self.here = loc
        self._carry()
        return True, None

    # ---- skills
    def run(self, call: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        s = call.get("skill")
        try:
            if s == "navigate":
                return self.go(call["location"])
            if s == "pick":
                o = call["object"]
                if o not in self.env.objects:
                    return False, f"{o} not in the kitchen"
                if np.linalg.norm(self.obj_pos(o)[:2] - self.hand_pos()[:2]) > 1.6:
                    return False, f"{o} out of reach"
                self.held = o
                self._carry()
                return True, None
            if s == "place":
                o, loc = call["object"], call["location"]
                if o != self.held:
                    return False, f"not holding {o}"
                f = self.cont_fx.get(loc) if loc in self.cont_fx else self.place_fx.get(loc)
                if f is None:
                    return False, f"no fixture for {loc}"
                self.held = None
                self._set_obj(o, self._free_spot(f))
                self.settle()
                return (self.locate(o) == loc), (None if self.locate(o) == loc else f"{o} ended at {self.locate(o)}")
            if s in ("open", "close"):
                f = self.cont_fx.get(call["container"])
                if f is None:
                    return False, f"no fixture for {call['container']}"
                (f.open_door if s == "open" else f.close_door)(env=self.env)
                self.sim.forward()
                return True, None
            if s == "handover":
                o = call["object"]
                if o != self.held:
                    return False, f"not holding {o}"
                self.held = None
                self.handed[o] = call["person"]
                self._set_obj(o, PARK)
                self.sim.forward()
                return True, None
            if s == "toggle_stove":
                stove = self.place_fx.get("stove")
                for knob in [k for k, j in stove.knob_joints.items() if j is not None][:1]:
                    stove.set_knob_state(env=self.env, rng=self.env.rng, knob=knob, mode=call.get("state", "on"))
                return True, None
            return True, None   # pour, wipe, wait, stop, look: no physical change modelled
        except Exception as e:   # noqa: BLE001
            return False, f"{type(e).__name__}: {e}"

    def _free_spot(self, f) -> np.ndarray:
        """A point in one of the fixture's reset regions, in world coordinates, a little above it."""
        try:
            regions = f.get_reset_regions(env=self.env)
        except TypeError:
            regions = f.get_reset_regions()
        if not regions:
            raise RuntimeError(f"{f.name} has no free region")
        reg = list(regions.values())[int(self.env.rng.integers(len(regions)))]
        off = np.asarray(reg["offset"], float)
        sx, sy = reg["size"]
        off[0] += float(self.env.rng.uniform(-0.3, 0.3)) * sx
        off[1] += float(self.env.rng.uniform(-0.3, 0.3)) * sy
        c, s_ = np.cos(f.rot), np.sin(f.rot)
        world = np.asarray(f.pos, float) + np.array([c * off[0] - s_ * off[1], s_ * off[0] + c * off[1], off[2]])
        return world + np.array([0, 0, 0.08])

    # ---- the camera
    def _body_owner(self) -> Dict[int, Set[str]]:
        """MuJoCo body id -> the places, containers and objects of ours it belongs to."""
        if getattr(self, "_owner", None) is not None:
            return self._owner
        owner: Dict[int, Set[str]] = collections.defaultdict(set)
        m = self.sim.model
        prefixes = [(f.naming_prefix, f"place:{p}") for p, f in self.place_fx.items()]
        prefixes += [(f.naming_prefix, f"cont:{c}") for c, f in self.cont_fx.items()]
        prefixes += [(o.naming_prefix, f"obj:{n}") for n, o in self.env.objects.items()]
        for b in range(m.nbody):
            name = m.body_id2name(b) or ""
            for pre, tag in prefixes:
                if pre and name.startswith(pre):
                    owner[b].add(tag)
        self._owner = dict(owner)
        return self._owner

    def _has_camera(self, name: str) -> bool:
        try:
            self.sim.model.camera_name2id(name)
            return True
        except Exception:   # noqa: BLE001  (robosuite raises ValueError; older builds KeyError)
            return False

    def pixels(self, camera: Optional[str] = None) -> Dict[str, int]:
        """Pixels of each place, container and object in one camera's view (default: the head)."""
        seg = np.asarray(self.sim.render(width=self.size, height=self.size, camera_name=camera or self.camera,
                                         segmentation=True))
        geom_ids = seg[..., 1][seg[..., 0] == 5]   # mjOBJ_GEOM
        owner = self._body_owner()
        hits = collections.Counter()
        for g, n in collections.Counter(geom_ids.tolist()).items():
            if g < 0:
                continue
            for tag in owner.get(int(self.sim.model.geom_bodyid[g]), ()):
                hits[tag] += n
        return dict(hits)

    def view(self, min_pixels: int = 40) -> Dict[str, Any]:
        """What the robot's cameras show (union; a tag needs ``min_pixels`` in one camera), in the
        format thor/hidden3d.apply_view expects."""
        seen = set()
        for cam in self.view_cameras:
            seen |= {t for t, n in self.pixels(cam).items() if n >= min_pixels}
        locs = [t.split(":", 1)[1] for t in seen if t.startswith("place:")]
        conts = [t.split(":", 1)[1] for t in seen if t.startswith("cont:")]
        objs = {t.split(":", 1)[1] for t in seen if t.startswith("obj:")}
        for c in conts:   # a container fixture in view shows its place too
            if CONTAINERS[c] in self.place_fx and CONTAINERS[c] not in locs:
                locs.append(CONTAINERS[c])
        return {"locations": sorted(locs), "stove": "stove" in locs, "containers": sorted(conts),
                "visible": objs}

    def frame(self) -> np.ndarray:
        return np.asarray(self.sim.render(width=self.size, height=self.size, camera_name=self.camera))[::-1]
