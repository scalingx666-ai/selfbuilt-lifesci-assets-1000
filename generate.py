#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3 episode generation.

Pipeline per episode:
  1. solve a collision-free bench layout (scene.make_scene);
  2. plan an IK reference that never passes through an instrument (sim.build_reference);
  3. roll out real physics and record action / state / tube pose;
  4. reject the episode if it violates a hard quality gate (penetration, no motion,
     non-finite state, tracking failure) and try again with a new seed.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
import scene, sim, planner
from assetlib import LIB

os.environ.setdefault("MUJOCO_GL", "cgl")
FPS = 20
W = H = scene.W
ACT_DIM = 9
ROBOT_KINDS = ["arm_6dof", "arm_5dof", "arm_7dof", "arm_scara", "gantry_xy"]


def _aabb(model, data, gid):
    t = int(model.geom_type[gid])
    sz = np.asarray(model.geom_size[gid], float)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        ext = sz
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        ext = np.array([sz[0], sz[0], sz[1]])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        ext = np.array([sz[0]] * 3)
    else:
        ext = sz
    R = np.asarray(data.geom_xmat[gid], float).reshape(3, 3)
    half = np.abs(R) @ ext
    p = np.asarray(data.geom_xpos[gid], float)
    return p - half, p + half


def max_overlap(model, data, ids_a, ids_b):
    """Largest AABB overlap between two sets of geoms (0 = no intersection)."""
    worst = 0.0
    for g1 in ids_a:
        lo1, hi1 = _aabb(model, data, g1)
        for g2 in ids_b:
            lo2, hi2 = _aabb(model, data, g2)
            ov = np.minimum(hi1, hi2) - np.maximum(lo1, lo2)
            m = float(min(ov))
            if m > worst:
                worst = m
    return worst


def render(model, states, objqs, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    r = mujoco.Renderer(model, H, W)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    rd = mujoco.MjData(model)
    oq = sim.obj_qadr(model)
    w0 = imageio.get_writer(str(outdir / "world.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    w1 = imageio.get_writer(str(outdir / "wrist.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    try:
        for i in range(len(states)):
            rd.qpos[:] = 0
            rd.qpos[oq:oq + 7] = objqs[i]
            arm_idx = 0
            for jid in range(model.njnt):
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                if jname in ("fl", "fr") or jname.startswith("j"):
                    a = int(model.jnt_qposadr[jid])
                    rd.qpos[a] = float(states[i, arm_idx])
                    arm_idx += 1
            mujoco.mj_forward(model, rd)
            r.update_scene(rd, camera="world_cam"); w0.append_data(r.render())
            r.update_scene(rd, camera="wrist_cam"); w1.append_data(r.render())
    finally:
        w0.close(); w1.close(); r.close()
    return len(states)


def solid_overlap(model, states, objqs):
    """Max solid-solid overlap of robot links with instruments/bench over the rollout."""
    robot = []
    instr = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith(("grip_", "l1_", "l2_", "l3_", "l4_", "l5_", "l6_", "l7_",
                          "s1_", "s2_", "s3_", "s4_", "g1_", "g2_", "g3_", "g4_")):
            robot.append(i)
        if nm.startswith(("main_", "bg0_", "bg1_")):
            instr.append(i)
    rd = mujoco.MjData(model)
    oq = sim.obj_qadr(model)
    worst = 0.0
    for i in range(len(states)):
        rd.qpos[:] = 0
        rd.qpos[oq:oq + 7] = objqs[i]
        arm_idx = 0
        for jid in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if jname in ("fl", "fr") or jname.startswith("j"):
                rd.qpos[int(model.jnt_qposadr[jid])] = float(states[i, arm_idx])
                arm_idx += 1
        mujoco.mj_forward(model, rd)
        worst = max(worst, max_overlap(model, rd, robot, instr))
    return worst


def generate_one(asset_id, robot_kind, seed, outdir):
    mjcf, info = scene.make_scene(asset_id, robot_kind, seed)
    if mjcf is None:
        return None, None
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)

    built = sim.build_reference(model, data, info, seed)
    if built is None:
        return None, None
    ref_q, ref_g, clearance = built

    res = sim.rollout(model, data, info, ref_q, ref_g, seed)
    if res is None:
        return None, None
    acts, states, objs, objqs, diag = res
    if not diag["finite"]:
        return None, None

    diag["min_clearance"] = float(clearance)
    diag["max_penetration"] = float(diag.get("max_link_penetration", 0.0))

    # hard gates
    if diag.get("max_link_penetration", 0) > 0.004:
        return None, None                 # link buried in the bench/instrument
    if diag.get("bench_contact_frames", 0) > 3:
        return None, None                 # arm scraping along the bench
    if diag["max_track"] > 0.35:           # servo could not follow the plan
        return None, None
    if diag["eef_max_step"] > 0.05:        # teleporting end effector
        return None, None
    if diag["max_obj_step"] > 0.10:        # tube exploding / tunnelling
        return None, None
    if float(np.abs(np.diff(states, axis=0)).sum()) < 0.5:
        return None, None
    if not diag.get("grasp_success", False):
        return None, None         # dataset contains only successful grasps
    if diag.get("max_tube_penetration", 0) > 0.001:
        return None, None         # a link swept through the tube
    if diag.get("dst_error", 9.9) > 0.045:
        return None, None         # the tube did not land where it was planned
    if abs(float(objs[-1][0])) > 0.40 or abs(float(objs[-1][1])) > 0.28:
        return None, None         # the tube slid off the bench

    overlap = solid_overlap(model, states, objqs)
    diag["max_solid_overlap"] = float(overlap)
    if overlap > 0.0:
        return None, None          # a link is inside an instrument

    outdir.mkdir(parents=True, exist_ok=True)
    # pad to a fixed 9-DoF layout (7 arm joints + 2 jaws, zero padded) so that
    # every episode has the same tensor shape
    def _pad9(a):
        if a.shape[1] >= 9:
            return a[:, :9]
        out = np.zeros((a.shape[0], 9), a.dtype)
        out[:, :a.shape[1]] = a
        return out
    acts = _pad9(acts)
    states = _pad9(states)
    np.save(outdir / "action.npy", acts)
    np.save(outdir / "state.npy", states)
    np.save(outdir / "obj_qpos.npy", objqs)
    n = render(model, states, objqs, outdir)
    digest = hashlib.sha256(states.tobytes()).hexdigest()
    row = dict(seed=seed, asset_id=asset_id, name_en=info["name_en"],
               name_zh=info["name_zh"], archetype=info["archetype"],
               robot_kind=robot_kind, path=outdir.name, fps=FPS,
               resolution=[W, H], video_frames=int(n), physics_frames=int(n),
               state_sha256=digest, action_dim=ACT_DIM, state_dim=ACT_DIM,
               true_dim=len(info["arm_joints"]) + 2,
               n_arm=len(info["arm_joints"]), arm_joints=info["arm_joints"],
               grip_joints=info["grip_joints"],
               scene=info["main_pos"] and dict(main_pos=info["main_pos"],
                                               main_yaw=info["main_yaw"],
                                               main_scale=info["main_scale"],
                                               bg=info["bg"]),
               camera=info["camera"], obj_src=info["obj_src"], obj_dst=info["obj_dst"],
               **{k: (round(v, 5) if isinstance(v, float) else v)
                  for k, v in diag.items()})
    (outdir / "meta.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
    return row, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=1000)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--seed-step", type=int, default=1)
    ap.add_argument("--output", default="/Users/max/codebase/rsi/_selfbuilt_v2/data_v3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--assets", default="")
    ap.add_argument("--robots", default="")
    args = ap.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    mf = out_root / "episodes.jsonl"
    rows = {}
    if mf.exists():
        for line in mf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["seed"]] = r

    assets = [a.strip() for a in args.assets.split(",") if a.strip()] or LIB.ids()
    robots = [r.strip() for r in args.robots.split(",") if r.strip()] or ROBOT_KINDS
    known = set(rows)
    hashes = {r["state_sha256"] for r in rows.values()}

    t0 = time.monotonic()
    count = len(rows)
    target = args.limit or args.num
    seed = args.seed_start
    tries = 0
    while count < target and tries < target * 60:
        tries += 1
        aid = assets[(seed * 137) % len(assets)]
        rk = robots[(seed * 13 + 5) % len(robots)]
        ep_dir = out_root / ("v3_%06d" % seed)
        row, diag = generate_one(aid, rk, seed, ep_dir)
        if row is None:
            seed += args.seed_step
            continue
        if row["state_sha256"] in hashes:
            seed += args.seed_step
            continue
        hashes.add(row["state_sha256"])
        rows[seed] = row
        known.add(seed)
        count += 1
        with mf.open("w") as f:
            for rr in rows.values():
                f.write(json.dumps(rr, ensure_ascii=False) + chr(10))
        print(json.dumps({"ok": True, "seed": seed, "asset": aid, "robot": rk,
                          "grasp": row["grasp_success"],
                          "pen": round(row["max_penetration"], 4),
                          "clr": round(row["min_clearance"], 4),
                          "total": count,
                          "elapsed": round(time.monotonic() - t0, 1)}), flush=True)
        seed += args.seed_step
    print(json.dumps({"done": True, "total": count, "elapsed": round(time.monotonic() - t0, 1)}))


if __name__ == "__main__":
    main()
