"""Reset-bank inspection (GPU, diagnostic only): montages per object type, per-entry state checks, free-drop rate.

    gpu_gate.sh 14 pim-alphanist-bankviz -- timeout 30m python viz_bank.py --config config/anj_v2.yaml \
        --out <yamlab_output>/mvp_dish/policy_improve/alphanist/an_j_train_v2/bank_viz

Writes to --out (must not exist):
  montage_<type>.png  rows = cached families, cols = entries of the chosen objects (gray bin + left arm, crate +
                      right arm where possible); each cell: [top crop | front crop ; active wrist | labels] after one
                      25 Hz settle tick with the arm targets held.
  montage_suspects.png  plate transport_vertical entries without finger contact (and the same grasp lifted), plate
                      near_grasp entries with the largest finger force, steepest plate placements, cup placements
                      that fail the free drop (before / after the drop); suspects.json lists the entries.
  entries.json        every cached entry after restore: tilt, object bottom above the table, grip force, drift and
                      speed after 10 held ticks (arm and gripper targets kept), placement footprint over the opening.
  free_drop.json      every placement entry restored, then the trivial policy: arm action 0 (target = measured
                      joints) and gripper fully opening at the instrument rate, 4 s; success by the env outcome
                      (inside, released, supported, 2 s stable, oriented) and "landed" (the same without released).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parents[2] / "policy", HERE.parents[3]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CHOSEN = {"plate": ["jade_plate", "navy_plate", "white_ring_plate"],
          "bowl": ["green_bowl", "red_bowl", "gold_glaze_bowl"],
          "cup": ["orange_cup", "green_cup", "dark_tumbler"]}
CACHED = ["placement", "transport_horizontal", "transport_vertical", "near_grasp", "reach"]
HELD = {"placement", "transport_horizontal", "transport_vertical"}


def project(sensor, slot, point_w):
    """Pixel (u, v) of a world point in a TiledCamera (ROS convention: x right, y down, z forward)."""
    from anj.fk import quat_to_mat
    rot = quat_to_mat(sensor.data.quat_w_ros[slot].cpu().numpy())
    p = rot.T @ (np.asarray(point_w) - sensor.data.pos_w[slot].cpu().numpy())
    k = sensor.data.intrinsic_matrices[slot].cpu().numpy()
    if p[2] <= 1e-6:
        return None
    return k[0, 0] * p[0] / p[2] + k[0, 2], k[1, 1] * p[1] / p[2] + k[1, 2]


def crop(image, centre, size=(320, 240)):
    h, w = image.shape[:2]
    cw, ch = size
    u, v = (w / 2, h / 2) if centre is None else centre
    x0 = int(np.clip(u - cw / 2, 0, w - cw))
    y0 = int(np.clip(v - ch / 2, 0, h - ch))
    return image[y0:y0 + ch, x0:x0 + cw]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config/anj_v2.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drop-seconds", type=float, default=4.0)
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists; pick a new folder")
    from anj.assignment import load_config
    config = load_config(args.config)
    env_cfg, cur = config["env"], config["curriculum"]
    assets = env_cfg["_assets"]
    pairs = len(assets["pairs"])
    num_envs = 2 * pairs
    env_cfg.update(num_envs=num_envs, slot_pair_indices=[(i // 2) % pairs for i in range(num_envs)],
                   render_cameras=["top_camera", "front_camera", "left_wrist_camera", "right_wrist_camera"],
                   front_camera_pos=[0.95, 0.0, 1.30], front_camera_target=[0.55, 0.0, 0.76])
    import cv2
    import torch
    from anj.env import AnJDishEnv, OPEN
    from anj.layout import yaw_from_quat
    from anj.prepare import footprint_in_opening, pad_point, tilt_deg
    env = AnJDishEnv(env_cfg, cur, render=True, load_bank=True, allow_unprepared=False, sample_observations=False)
    env.auto_reset = env.update_sampler = False
    args.out.mkdir(parents=True)
    bank = env.bank.tensors
    fam = bank["family"].long()
    pair_of = bank["pair_index"].long()
    ids = {a["id"]: i for i, a in enumerate(env.assets)}
    table = env.origins[:, 2] + env_cfg["table_z"]
    dec = env_cfg["decimation"]

    def entries_for(family, pair):
        return ((fam == env.families.index(family)) & (pair_of == pair)).nonzero().flatten().tolist()

    def restore(entry_by_slot):
        slots = torch.tensor(sorted(entry_by_slot), device=env.device, dtype=torch.long)
        entries = torch.tensor([entry_by_slot[s] for s in sorted(entry_by_slot)], device=env.device)
        env.restore({k: v[entries] for k, v in bank.items()}, slots)
        return slots

    def hold_tick():
        env.arm.set_joint_position_target(env.joint_target)
        for _ in range(dec):
            env.physics_step()
        return env.check_outcome()

    def measure():
        state = env.object_state()
        low, high = env.footprints.world_bounds(state, env.asset_index)
        grip = torch.linalg.vector_norm(env.grip_sensor.data.force_matrix_w, dim=-1).sum((1, 2))
        opening = {k: v[env.bin_index] for k, v in env.openings.items()}
        over, _ = footprint_in_opening(low, high, env.bin.data.root_pos_w, yaw_from_quat(env.bin.data.root_quat_w), opening)
        pad, _ = pad_point(env)
        return dict(pos=state[:, :3].clone(), tilt=tilt_deg(state[:, 3:7]), bottom=low[:, 2] - table, grip=grip,
                    over_opening=over, bin_top=env.bin.data.root_pos_w[:, 2] + env.bin_bounds[:, 1, 2] - table,
                    pad_to_object=torch.linalg.vector_norm(pad - state[:, :3], dim=-1),
                    gripper=env.gripper_state())

    # ---------------------------------------------------------------- per-entry checks (every cached entry)
    rows = []
    for family in CACHED:
        groups = [entries_for(family, p) for p in range(pairs)]
        for wave in range((max(len(g) for g in groups) + 1) // 2):
            chosen = {}
            for slot in range(num_envs):
                g = groups[slot // 2]
                k = 2 * wave + slot % 2
                if k < len(g):
                    chosen[slot] = g[k]
            if not chosen:
                continue
            slots = restore(chosen)
            hold_tick()
            first = measure()
            for _ in range(9):
                hold_tick()
            later = measure()
            speed = torch.linalg.vector_norm(env.object_state()[:, 7:10], dim=-1)
            for slot in slots.tolist():
                a = env.assets[int(env.asset_index[slot])]
                rows.append(dict(entry=chosen[slot], family=family, asset=a["id"], type=a["type"],
                                 bin=env.bin_assets[int(env.bin_index[slot])]["id"], arm=int(env.arm_index[slot]),
                                 tilt_deg=float(first["tilt"][slot]), bottom_above_table=float(first["bottom"][slot]),
                                 bin_top_above_table=float(first["bin_top"][slot]), grip_force=float(first["grip"][slot]),
                                 gripper_state=float(first["gripper"][slot]),
                                 pad_to_object=float(first["pad_to_object"][slot]),
                                 over_opening=bool(first["over_opening"][slot]),
                                 drift_10_ticks=float(torch.linalg.vector_norm(later["pos"][slot] - first["pos"][slot])),
                                 drop_10_ticks=float(first["pos"][slot, 2] - later["pos"][slot, 2]),
                                 speed_10_ticks=float(speed[slot]), tilt_10_ticks=float(later["tilt"][slot])))
    (args.out / "entries.json").write_text(json.dumps(rows, indent=1) + "\n")

    # ---------------------------------------------------------------- free drop of every placement entry
    ticks = round(args.drop_seconds / env.dt)

    def free_drop(steps):
        """The trivial policy for `steps` ticks: arm action 0 (target = measured joints), gripper opening at the
        instrument rate; returns latched success and landed (inside & supported & stable & oriented) and the checks."""
        success = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        landed = torch.zeros_like(success)
        final = None
        for _ in range(steps):
            q = env.arm.data.joint_pos.clone()
            finger = (q[:, env.finger_ids].mean(-1) - env_cfg["gripper_delta"]).clamp(OPEN, 0)
            q[:, env.finger_ids] = finger[:, None]
            env.joint_target = q
            env.arm.set_joint_position_target(q)
            for _ in range(dec):
                env.physics_step()
            ok, checks = env.check_outcome()
            success |= ok
            landed |= checks["inside"] & checks["supported"] & checks["stable"] & checks["orientation"]
            final = checks
        return success, landed, final

    drops = []
    groups = [entries_for("placement", p) for p in range(pairs)]
    for wave in range((max(len(g) for g in groups) + 1) // 2):
        chosen = {}
        for slot in range(num_envs):
            g = groups[slot // 2]
            k = 2 * wave + slot % 2
            if k < len(g):
                chosen[slot] = g[k]
        restore(chosen)
        success, landed, final = free_drop(ticks)
        for slot, entry in chosen.items():
            a = env.assets[int(env.asset_index[slot])]
            drops.append(dict(entry=entry, asset=a["id"], type=a["type"], bin=env.bin_assets[int(env.bin_index[slot])]["id"],
                              arm=int(env.arm_index[slot]), success=bool(success[slot]), landed=bool(landed[slot]),
                              final_checks={k: bool(v[slot]) for k, v in final.items()}))
    by_object = {}
    for d in drops:
        s = by_object.setdefault(d["asset"], dict(type=d["type"], entries=0, success=0, landed=0))
        s["entries"] += 1
        s["success"] += d["success"]
        s["landed"] += d["landed"]
    summary = dict(entries=len(drops), success=sum(d["success"] for d in drops), landed=sum(d["landed"] for d in drops),
                   by_object=by_object)
    (args.out / "free_drop.json").write_text(json.dumps(dict(summary=summary, rows=drops), indent=1) + "\n")
    print("ANJ_FREE_DROP " + json.dumps(summary), flush=True)

    # ---------------------------------------------------------------- montages
    def render_cells(entries, *, drop_ticks=0, note=""):
        """One labelled cell per bank entry: restored (at most two per pair and wave), one held settle tick (or the
        free drop for drop_ticks), then [top crop | front crop ; active wrist | labels]."""
        cells = {}
        pending = list(dict.fromkeys(entries))
        while pending:
            chosen, used, rest = {}, {}, []
            for e in pending:
                p = int(pair_of[e])
                if used.get(p, 0) < 2:
                    chosen[2 * p + used.get(p, 0)] = e
                    used[p] = used.get(p, 0) + 1
                else:
                    rest.append(e)
            pending = rest
            restore(chosen)
            if drop_ticks:
                free_drop(drop_ticks)
            else:
                hold_tick()
            for _ in range(3):
                env.sim.render()
            images = {}
            for camera in ("top_camera", "front_camera", "left_wrist_camera", "right_wrist_camera"):
                sensor = env.scene[camera]
                sensor.update(0.)
                images[camera] = sensor.data.output["rgb"][..., :3].cpu().numpy()
            now = measure()
            for slot, entry in chosen.items():
                cell = np.full((480, 640, 3), 255, np.uint8)
                centre = env.object_state()[slot, :3].cpu().numpy()
                top = crop(images["top_camera"][slot], project(env.scene["top_camera"], slot, centre))
                front = crop(images["front_camera"][slot], project(env.scene["front_camera"], slot, centre))
                wrist = images["left_wrist_camera" if int(env.arm_index[slot]) == 0 else "right_wrist_camera"][slot]
                cell[:240, :320], cell[:240, 320:], cell[240:, :320] = top, front, cv2.resize(wrist, (320, 240))
                a = env.assets[int(env.asset_index[slot])]
                text = [f"{a['id']}", f"{env.families[int(fam[entry])]} {note}",
                        f"bin {env.bin_assets[int(env.bin_index[slot])]['id'][:10]} arm {'LR'[int(env.arm_index[slot])]}",
                        f"entry {entry}", f"tilt {float(now['tilt'][slot]):.0f} deg",
                        f"bottom {100 * float(now['bottom'][slot]):.1f} cm",
                        f"grip {float(now['grip'][slot]):.1f} N  g {float(now['gripper'][slot]):.2f}",
                        f"over opening {bool(now['over_opening'][slot])}"]
                for i, line in enumerate(text):
                    cv2.putText(cell, line, (330, 265 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.rectangle(cell, (0, 0), (639, 479), (0, 0, 0), 2)
                cells[entry] = cell
        return [cells[e] for e in entries]

    def write_montage(name, title, rows):
        """rows: [(label, [cells])]; blank cells pad short rows."""
        width = max(len(c) for _, c in rows)
        grid = []
        for label, cells in rows:
            cells = cells + [np.full((480, 640, 3), 255, np.uint8)] * (width - len(cells))
            tag = np.full((60, 480, 3), 255, np.uint8)
            cv2.putText(tag, label[:30], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
            grid.append(np.concatenate([np.rot90(tag).copy()] + cells, 1))
        header = np.full((50, grid[0].shape[1], 3), 255, np.uint8)
        cv2.putText(header, title, (70, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        montage = np.concatenate([header] + grid, 0)
        cv2.imwrite(str(args.out / name), cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))

    pair_index = {(o, b): i for i, (o, b) in enumerate(assets["pairs"])}
    for kind, names in CHOSEN.items():
        rows_ = []
        for family in CACHED:
            picked = []
            for name in names:
                o = ids[name]
                for b, arm in ((0, 0), (1, 1)):  # gray bin with the left arm, crate with the right arm, else any
                    p = pair_index.get((o, b))
                    options = [] if p is None else entries_for(family, p)
                    match = [e for e in options if int(bank["arm_index"][e]) == arm]
                    pick = (match or options or [None])[0]
                    if pick is None:
                        other = pair_index.get((o, 1 - b))
                        pool = [e for e in ([] if other is None else entries_for(family, other)) if e not in picked]
                        pick = pool[0] if pool else None
                    if pick is not None:
                        picked.append(pick)
            rows_.append((family, render_cells(picked)))
        write_montage(f"montage_{kind}.png", f"{kind}: cells = [top | front ; active wrist | labels] after 1 held "
                      "settle tick (25 Hz)", rows_)

    # suspects: plate transport_vertical without finger contact (+ the same grasp after lift), plate near_grasp
    # with the largest contact force, steepest plate placements, cup placements that fail the free drop (before /
    # after the drop)
    by_entry = {r["entry"]: r for r in rows}
    tv_free = [r["entry"] for r in rows if r["type"] == "plate" and r["family"] == "transport_vertical"
               and r["grip_force"] < 0.5][:6]
    near_force = [r["entry"] for r in sorted((r for r in rows if r["type"] == "plate" and r["family"] == "near_grasp"),
                                             key=lambda r: -r["grip_force"])][:6]
    steep = [r["entry"] for r in sorted((r for r in rows if r["type"] == "plate" and r["family"] == "placement"),
                                        key=lambda r: -r["tilt_deg"])][:6]
    cup_fail = [d["entry"] for d in drops if d["type"] == "cup" and not d["success"]][:6]
    suspects = [("plate tv no contact", render_cells(tv_free)),
                ("same grasp, lifted (th)", render_cells([e - 1 for e in tv_free])),
                ("plate near_grasp max force", render_cells(near_force)),
                ("plate placement steepest", render_cells(steep)),
                ("cup free-drop fail: before", render_cells(cup_fail)),
                ("cup free-drop fail: after", render_cells(cup_fail, drop_ticks=ticks, note="after drop"))]
    write_montage("montage_suspects.png", "suspects (see viz_bank.py): cells = [top | front ; active wrist | labels]",
                  suspects)
    (args.out / "suspects.json").write_text(json.dumps(dict(
        plate_transport_vertical_no_contact=tv_free, plate_near_grasp_max_force=near_force,
        plate_placement_steepest=steep, cup_free_drop_failures=cup_fail,
        rows={e: by_entry.get(e) for e in tv_free + near_force + steep + cup_fail}), indent=1) + "\n")


if __name__ == "__main__":
    import os
    import traceback
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
