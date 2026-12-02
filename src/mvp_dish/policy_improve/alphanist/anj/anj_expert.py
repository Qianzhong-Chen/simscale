"""AlphaNIST-J collection expert for the recorder: `--policy py:<this file>:AnJExpert --expert-args '<json>'`.

Runs the trained actor (deterministic: the Gaussian mean) inside record_runner. Everything comes from the checkpoint's
own config (`config.env`):
  * arm: `bin_side` (anj_v1: the bin side's arm, centre bin -> right arm) or `nearest` (anj_v2, the 013704 setting:
    the arm whose base is nearest the object in xy, chosen per object as the training env chose it per episode);
  * observation rebuilt from `priv` exactly as the training env builds it (anj/obs.py): object/bin poses + the
    training env's cached surface points, robot link poses from joint_pos via whole-arm FK (anj/fk.py, PhysX
    quaternion sign), link_6 twist from joint_vel, the active arm's 8 joints, the previous tanh'd action and the
    progress features;
  * control rate: the recorder ticks at 30 Hz, the policy was trained at 1 / (physics_dt * decimation) (anj_v1 30 Hz,
    anj_v2 25 Hz). Per tick the target is measured joint + tanh(action) * joint_delta * s and finger + tanh(action) *
    gripper_delta * s with s = (1/30) / train_dt (v2: 25/30, so 0.05 rad and 6.7 mm per 30 Hz tick = the trained
    1.5 rad/s and 0.2 m/s; v1: s = 1). The runner's apply() clamp (+-0.08 rad, +-5 mm per tick) leaves the joints
    unchanged; for v2 it caps the finger at 5 mm/tick (0.15 m/s, 75 % of the trained gripper speed). Time-dependent
    observation terms use training ticks: t_train = 30 Hz ticks * s (progress 1 - t/T and the dwell fill min(t, W)/W
    with T, W in training ticks; t_train is capped at T, the training horizon); the twist is a velocity (rate-free);
  * the idle arm holds its tick-0 pose and gripper.
Output: absolute (n, 14) targets, gripper normalised (1 = open). Objects in the demo order plates -> bowls -> cups.
An object is done when the runner's verdict passes it plus the checkpoint's outcome switches (anj_v1: gripper >= 0.9
open if require_open, arm back within return_tolerance of its start if require_return; anj_v2: verdict only), or after
`object_seconds`.

expert-args (JSON): checkpoint (required), geometry_cache, fk_json, catalog (default an_j_v1 files), device ("cpu"),
object_seconds (30), skip_unreachable (true).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy", HERE.parents[1] / "common" / "recorder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from expert_api import Expert  # noqa: E402
from anj import roots  # noqa: E402
from anj.catalog import CATALOG_NAME  # noqa: E402
from anj.fk import RobotFK  # noqa: E402
from anj.start_pool import FK_NAME  # noqa: E402

OPEN = -0.0475
TYPE_ORDER = {"plate": 0, "bowl": 1, "cup": 2}
JOINTS = [f"joint{i}" for i in range(1, 7)]


def placing_arm(bin_xy, layout: dict) -> int:
    """Bin side -> placing arm: the nearest configured bin mode's arm (centre and right -> right arm = 1)."""
    best, arm = None, 1
    for mode in layout["bin_modes"].values():
        cx, cy = np.mean(mode["x"]), np.mean(mode["y"])
        d = (bin_xy[0] - cx) ** 2 + (bin_xy[1] - cy) ** 2
        if best is None or d < best:
            best, arm = d, mode["arm"]
    return int(arm)


def order_objects(objects: list, types: dict) -> list:
    """Indices of a scene's objects, plates first, then bowls, then cups (stable within a type)."""
    return sorted(range(len(objects)), key=lambda j: (TYPE_ORDER.get(types.get(objects[j]["asset_id"], "cup"), 3), j))


def reachable(xy, radius, arm: int, arm_base, layout: dict) -> bool:
    """The training layout's pick region for this arm (layout.py), with 5 cm slack."""
    side = (1.0 if arm == 0 else -1.0) * xy[1]  # distance onto the placing arm's half
    reach = float(np.hypot(xy[0] - arm_base[0], xy[1] - arm_base[1]))
    return (side >= layout["object_side_y"][0] - 0.05 and layout["object_reach"][0] - 0.05 <= reach <=
            layout["object_reach"][1] + 0.05 and xy[0] - radius >= layout["pad_x_min"] - 0.05)


def nearest_arm(xy, bases) -> int:
    """alphanist/layout.nearest_arm: the arm whose base is nearest the object in xy (0 = left, 1 = right)."""
    d = [(xy[0] - b[0]) ** 2 + (xy[1] - b[1]) ** 2 for b in bases]
    return int(np.argmin(d))


def reachable_nearest(xy, arm_base, randomization: dict, slack: float = 0.05) -> bool:
    """The anj_v2 layout's reach rule (anj/layout.sample_layouts_nearest), with 5 cm slack."""
    return float(np.hypot(xy[0] - arm_base[0], xy[1] - arm_base[1])) <= randomization["max_arm_reach_xy"] + slack


def train_ticks(ticks, rate: float, max_len: int) -> np.ndarray:
    """30 Hz recorder ticks -> training ticks (rate = (1/30) / train_dt), capped at the training horizon."""
    return np.minimum(np.asarray(ticks, np.float64) * rate, max_len)


class AnJExpert(Expert):
    def __init__(self, checkpoint: str, geometry_cache: str | None = None, fk_json: str | None = None,
                 catalog: str | None = None, device: str = "cpu", object_seconds: float = 30.0,
                 skip_unreachable: bool = True, **kwargs):
        super().__init__(checkpoint=checkpoint, geometry_cache=geometry_cache, fk_json=fk_json, catalog=catalog,
                         device=device, object_seconds=object_seconds, skip_unreachable=skip_unreachable, **kwargs)
        import torch
        self.torch = torch
        self.device = device
        data = torch.load(roots.asset_path(checkpoint) if not str(checkpoint).startswith("/") else checkpoint,
                          map_location="cpu", weights_only=False)
        self.config = data["config"]
        env = self.config["env"]
        self.arm_mode = env.get("arm", "bin_side")
        if self.arm_mode not in ("bin_side", "nearest"):
            raise ValueError(f"unsupported training arm rule {self.arm_mode}")
        self.layout = env.get("layout")              # bin_side (anj_v1)
        self.randomization = env.get("randomization")  # nearest (anj_v2)
        train_dt = env["physics_dt"] * env["decimation"]
        self.rate = (1 / 30) / train_dt  # 30 Hz recorder tick in training ticks (v2: 25/30)
        self.joint_delta = env["joint_delta"] * self.rate
        self.gripper_delta = env["gripper_delta"] * self.rate
        self.max_len = round(env["episode_seconds"] / train_dt)
        self.window = round(env["outcome"]["dwell_seconds"] / train_dt) + 1
        outcome = env["outcome"]
        self.return_tolerance = outcome.get("return_tolerance", 0.15)  # AnJOutcome defaults
        self.release_min = outcome.get("release_gripper_min", 0.9)
        self.require_open = outcome.get("require_open", True)
        self.require_return = outcome.get("require_return", True)
        self.points_cfg = env["points"]
        cache = Path(geometry_cache or env["geometry_cache"])
        self.cache = cache
        self.fk = RobotFK.from_json(fk_json or roots.an_j_dir() / FK_NAME)
        rows = json.loads(Path(catalog or roots.an_j_dir() / CATALOG_NAME).read_text())["assets"]
        self.catalog = {r["id"]: r for r in rows}
        self.by_usd = {Path(r["usd"]).name: r for r in rows}
        self.types = {r["id"]: r.get("type") for r in rows if r["kind"] == "object"}
        robot = sorted(cache.glob(f"robot_cloud_*_{self.points_cfg['robot_per_link']}.pt"))
        usd = roots.asset_path(roots.relative_to_assets(env["robot_usd"]))  # the training robot, on this host
        if usd.is_file():
            import hashlib
            digest = hashlib.sha256(usd.read_bytes()).hexdigest()
            robot = [p for p in robot if p.name.startswith(f"robot_cloud_{digest[:16]}_")]
        if len(robot) != 1:
            raise FileNotFoundError(f"need exactly one robot cloud for {usd.name} in {cache} (written by the training "
                                    f"env, env.py _save_robot_cloud); found {[p.name for p in robot]}")
        cloud = torch.load(robot[0], map_location="cpu", weights_only=True)
        self.robot_points = cloud["robot_points"].float().to(device)
        self.body_names = [cloud["body_names"][i] for i in cloud["robot_body_ids"].tolist()]
        self.com_b = cloud["link6_com_b"].double().numpy()
        from alphanist.model import make_actor
        num_points = self.points_cfg["dish"] + self.points_cfg["bin"] + len(self.body_names) * self.points_cfg["robot_per_link"]
        dummy = {"point_cloud": torch.zeros(1, num_points, 3), "proprio": torch.zeros(1, 30)}
        self.actor = make_actor(dummy, self.config["model"]).to(device).eval()
        self.actor.load_state_dict(data["actor_state_dict"])
        self._points = {}

    # ------------------------------------------------------------------ geometry
    def surface_points(self, row: dict, count: int):
        """The training env's cached surface points (usd_geometry key); computed uncached only if missing."""
        key = (row["id"], count)
        if key not in self._points:
            from alphanist.geometry import usd_geometry
            asset = dict(row, usd=str(roots.asset_path(row["usd"])))
            import hashlib
            digest = hashlib.sha256(Path(asset["usd"]).read_bytes()).hexdigest()
            name = hashlib.sha256(f"surface_fps_v1:{asset['id']}:{digest}:{count}".encode()).hexdigest()
            cached = (self.cache / f"{name}.pt").exists()
            _, points = usd_geometry(asset, count, "cpu", self.cache if cached else None)
            self._points[key] = (points.float().to(self.device), cached)
        return self._points[key][0]

    def row_for(self, entry: dict) -> dict:
        row = self.catalog.get(entry.get("asset_id"))
        if row is None or Path(row["usd"]).name != Path(entry["usd"]).name:
            name = Path(entry["usd"]).name
            # v1 SAM 3D bins share the v2 geometry (v2 only fixes the colour fallback; common/bin_v2_scenes.py)
            row = self.by_usd.get(name) or self.by_usd.get(name.replace("_sam3d.usd", "_sam3d_v2.usd"))
        if row is None:
            raise KeyError(f"asset {entry.get('asset_id')} ({entry['usd']}) is not in the AlphaNIST-J catalog")
        return row

    # ------------------------------------------------------------------ episode
    def reset(self, scenes, info):
        super().reset(scenes, info)
        n = info["num_envs"]
        self.joint_names = list(info["joint_names"])
        self.jidx = [self.joint_names.index(j) for j in JOINTS]
        self.fidx = [self.joint_names.index(f) for f in ("left_finger", "right_finger")]
        self.bases = np.asarray(info["arm_base_pos"], np.float64)  # (n, 2, 3) env frame
        self.limits = np.asarray(info["joint_limits"], np.float64)  # (n, 2, J, 2)
        self.queue, self.skipped, self.object_arm = [], [], []
        for i, s in enumerate(scenes):
            order = order_objects(s["objects"], self.types)
            keep, arms = [], {}
            for j in order:
                row = self.row_for(s["objects"][j])
                lo, hi = row["bounds_m"]
                radius = max(hi[0] - lo[0], hi[1] - lo[1]) / 2
                xy = s["objects"][j]["position_m"]
                if self.arm_mode == "nearest":  # alphanist/layout.nearest_arm on the pickup position
                    arm = nearest_arm(xy, self.bases[i])
                    ok = reachable_nearest(xy, self.bases[i, arm], self.randomization)
                else:
                    arm = placing_arm(s["bin"]["position_m"], self.layout)
                    ok = reachable(xy, radius, arm, self.bases[i, arm], self.layout)
                if self.kwargs["skip_unreachable"] and not ok:
                    self.skipped.append((i, s["objects"][j]["instance_id"]))
                    continue
                keep.append(j)
                arms[j] = arm
            self.queue.append(keep)
            self.object_arm.append(arms)
        self.arm = np.array([arms[q[0]] if q else (placing_arm(s["bin"]["position_m"], self.layout)
                                                    if self.arm_mode == "bin_side" else 1)
                             for arms, q, s in zip(self.object_arm, self.queue, scenes)])
        self.current = [0] * n
        self.ticks = np.zeros(n, dtype=np.int64)
        self.last_action = np.zeros((n, 7), np.float32)
        self.start_q = None
        self.bin_rows = [self.row_for(s["bin"]) for s in scenes]
        self.object_seconds = float(self.kwargs["object_seconds"])
        self.log = []

    def describe(self) -> dict:
        out = super().describe()
        out.update(skipped_unreachable=[list(x) for x in getattr(self, "skipped", [])],
                   uncached_surface_points=sorted(k[0] for k, v in getattr(self, "_points", {}).items() if not v[1]))
        return out

    def _object_done(self, i, j, priv, q_arm) -> bool:
        verdict = priv["verdict"][i] if priv.get("verdict") else None
        status = None
        if verdict:
            ident = self.scenes[i]["objects"][j]["instance_id"]
            status = next((o.get("status") for o in verdict.get("objects", []) if o.get("instance_id") == ident), None)
        gripper = float(np.clip(q_arm[self.fidx[0]] / OPEN, 0, 1))
        back = float(np.abs(q_arm[self.jidx] - self.start_q[i, self.arm[i]][self.jidx]).max()) <= self.return_tolerance
        return (status == "pass" and (gripper >= self.release_min or not self.require_open)
                and (back or not self.require_return))

    def act(self, tick, state, priv):
        torch = self.torch
        q = np.asarray(priv["joint_pos"], np.float64)   # (n, 2, J)
        qd = np.asarray(priv["joint_vel"], np.float64)
        if self.start_q is None:
            self.start_q = q.copy()
        n = len(q)
        out = np.zeros((n, 14), np.float32)
        for i in range(n):  # default: both arms hold their start, grippers as at the start
            for side in range(2):
                out[i, side * 7:side * 7 + 6] = self.start_q[i, side, self.jidx]
                out[i, side * 7 + 6] = float(np.clip(self.start_q[i, side, self.fidx[0]] / OPEN, 0, 1))
        active = []
        for i in range(n):
            if not priv["running"][i]:
                continue
            while self.current[i] < len(self.queue[i]):
                j = self.queue[i][self.current[i]]
                timed_out = self.ticks[i] >= round(self.object_seconds * 30)
                if self.ticks[i] > 0 and (timed_out or self._object_done(i, j, priv, q[i, self.arm[i]])):
                    self.log.append({"env": i, "object": self.scenes[i]["objects"][j]["instance_id"], "tick": tick,
                                     "result": "timeout" if timed_out else "done"})
                    self.current[i] += 1
                    self.ticks[i] = 0
                    self.last_action[i] = 0
                    if self.current[i] < len(self.queue[i]):  # nearest rule: the next object's arm
                        self.arm[i] = self.object_arm[i][self.queue[i][self.current[i]]]
                    continue
                active.append((i, j))
                break
        if not active:
            return out
        obs = self.observe(active, priv, q, qd)
        with torch.no_grad():
            action = torch.tanh(self.actor(obs)).cpu().numpy()  # deterministic mean, then the env's tanh
        for (i, j), a in zip(active, action):
            arm = self.arm[i]
            joints = q[i, arm, self.jidx] + a[:6] * self.joint_delta
            lim = self.limits[i, arm][self.jidx]
            joints = np.clip(joints, lim[:, 0], lim[:, 1])
            finger = float(np.clip(q[i, arm, self.fidx].mean() + a[6] * self.gripper_delta, OPEN, 0.0))
            out[i, arm * 7:arm * 7 + 6] = joints
            out[i, arm * 7 + 6] = finger / OPEN
            self.last_action[i] = a
            self.ticks[i] += 1
        return out

    def observe(self, active, priv, q, qd):
        torch = self.torch
        from anj.obs import build_observation, link6_twist, progress_features
        rows, obj_pose, bin_pose, body, eef, twist, joints, ticks, bins = [], [], [], [], [], [], [], [], []
        for i, j in active:
            arm = self.arm[i]
            o = priv["objects"][i]
            obj_pose.append(np.concatenate([o["pos"][j], o["quat"][j]]))
            b = priv["bins"][i]
            bin_pose.append(np.concatenate([b["pos"], b["quat"]]))
            rows.append(self.row_for(self.scenes[i]["objects"][j]))
            bins.append(self.bin_rows[i])
            poses = self.fk.body_poses(q[i, arm], self.joint_names, self.body_names, base_pos=self.bases[i, arm])
            body.append(poses)
            eef.append(self.fk.body_poses(q[i, arm], self.joint_names, ["link_6"], base_pos=self.bases[i, arm])[0])
            twist.append(link6_twist(self.fk, q[i, arm], qd[i, arm], self.joint_names, self.com_b))
            joints.append(q[i, arm])
            ticks.append(self.ticks[i])
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        obs = build_observation(
            object_pose=f(obj_pose), object_points=torch.stack([self.surface_points(r, self.points_cfg["dish"]) for r in rows]),
            bin_pose=f(bin_pose), bin_points=torch.stack([self.surface_points(r, self.points_cfg["bin"]) for r in bins]),
            body_poses=f(body), robot_points=self.robot_points, eef_pose=f(eef), eef_twist=f(twist), joint_pos=f(joints),
            last_action=f([self.last_action[i] for i, _ in active]),
            progress=progress_features(train_ticks(ticks, self.rate, self.max_len), self.max_len,
                                       self.window).to(self.device))
        from tensordict import TensorDict
        return TensorDict(obs, batch_size=[len(active)])
