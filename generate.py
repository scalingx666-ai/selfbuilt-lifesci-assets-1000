#!/usr/bin/env python3
"""Generate 1000 diverse episodes: unique asset x robot x scene x camera combinations."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
import scene, planner
from assetlib import LIB

os.environ.setdefault("MUJOCO_GL", "cgl")
FPS = 20
W = H = scene.W
ACT_DIM = 9  # max 7 arm DOF + 2 gripper, padded

# Keyframe waypoints: (label, target_source, grip_open, lift_offset, hold_steps)
def build_plan(info):
    op = np.asarray(info["op"], float)
    op2 = np.asarray(info["op2"], float)
    lift = 0.05
    return [
        ("pre_src", op + [0, 0, lift], 1.0, 6),
        ("at_src",  op,                 0.0, 10),
        ("lift",    op + [0, 0, lift], 0.0, 6),
        ("pre_dst", op2 + [0, 0, lift], 0.0, 6),
        ("at_dst",  op2,                1.0, 10),
        ("retreat", op2 + [0, 0, lift], 1.0, 6),
    ]

def plan_episode(model, data, info, seed):
    rng = np.random.default_rng(seed)
    wps = build_plan(info)
    arm = info["arm_joints"]
    q_cur = None
    qs, grips, labels = [], [], []
    for label, tgt, grip, hold in wps:
        best_q, best_e, ok = None, 1e9, False
        for k in range(3):
            q, e, flag = planner.ik(model, data, arm, tgt, q_init=q_cur,
                                    seed=int(rng.integers(1 << 30)), restarts=6)
            if e < best_e:
                best_e, best_q = e, q
            if flag:
                ok, best_q, best_e = True, q, e
                break
        if not ok and best_e > 0.02:
            return None
        q_cur = best_q
        qs.append(best_q); grips.append(float(grip)); labels.append(label)
    return dict(qs=qs, grips=grips, labels=labels, max_err=round(best_e, 5))

def rollout(model, info, plan):
    arm = info["arm_joints"]
    grip = info["grip_joints"]
    qadr = [planner.qadr_of(model, j) for j in planner.joint_ids(model, arm)]
    gadr = [planner.qadr_of(model, j) for j in planner.joint_ids(model, grip)]
    qs = [np.asarray(q, float) for q in plan["qs"]]
    acts = []
    for i in range(len(qs) - 1):
        seg = planner.joint_trajectory(qs[i], qs[i + 1], 22)
        for tq in seg:
            acts.append((tq.copy(), plan["grips"][i]))
    last = (qs[-1].copy(), plan["grips"][-1])
    for _ in range(6):
        acts.append((last[0].copy(), last[1]))
    traj = np.zeros((len(acts), model.nq), float)
    acts_out = np.zeros((len(acts), ACT_DIM), float)
    for t, (q, gopen) in enumerate(acts):
        for a, v in zip(qadr, q):
            traj[t, a] = v
        gv = planner.gripper_value(gopen)
        for a in gadr:
            traj[t, a] = gv
        full = list(q) + [gv, gv]
        acts_out[t, :len(full)] = full
    return traj, acts_out.astype(np.float32)

def render(model, traj, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    r = mujoco.Renderer(model, H, W)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    data = mujoco.MjData(model)
    data.qpos[:] = traj[0]
    mujoco.mj_forward(model, data)
    r.update_scene(data, camera="world_cam"); r.render()
    r.update_scene(data, camera="wrist_cam"); r.render()
    w0 = imageio.get_writer(str(outdir / "world.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    w1 = imageio.get_writer(str(outdir / "wrist.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    try:
        for q in traj:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            r.update_scene(data, camera="world_cam"); w0.append_data(r.render())
            r.update_scene(data, camera="wrist_cam"); w1.append_data(r.render())
    finally:
        w0.close(); w1.close(); r.close()
    return len(traj)

def generate_one(asset_id, robot_kind, seed, outdir):
    mjcf, info = scene.make_scene(asset_id, robot_kind, seed, n_bg=2)
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    plan = plan_episode(model, data, info, seed)
    if plan is None:
        return {"rejected": True, "reason": "ik"}
    traj, acts = rollout(model, info, plan)
    ep = outdir / ("ep_%06d" % seed)
    nframes = render(model, traj, ep)
    digest = hashlib.sha256(acts.tobytes()).hexdigest()
    row = dict(
        seed=seed, asset_id=asset_id, name_en=info["name_en"], name_zh=info["name_zh"],
        archetype=info["archetype"], robot_kind=robot_kind,
        scene=dict(scale=info["scale"], main_pos=info["main_pos"], yaw=info["yaw"],
                   base=info["base"], bg_ids=info["bg_ids"], op=info["op"], op2=info["op2"]),
        camera=info["camera"], path=ep.name, fps=FPS, resolution=[H, W],
        video_frames=nframes, physics_frames=int(len(traj)),
        state_sha256=digest, action_dim=ACT_DIM, n_arm=len(info["arm_joints"]),
        arm_joints=info["arm_joints"], grip_joints=info["grip_joints"],
        max_ik_err=plan["max_err"], success=True,
    )
    (ep / "meta.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
    np.save(ep / "traj.npy", acts)
    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=1000)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--output", default="/Users/max/codebase/rsi/_selfbuilt_v2/data")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    mf = out / "episodes.jsonl"
    rows = {}
    if mf.exists():
        for line in mf.read_text().splitlines():
            if line.strip():
                r = json.loads(line); rows[r["seed"]] = r
    known = {r["state_sha256"] for r in rows.values()}
    ids = list(LIB.ids())
    np.random.default_rng(20260101).shuffle(ids)
    robots = scene.robotlib.ROBOTS
    t0 = time.monotonic()
    count = 0
    for i in range(a.num):
        if a.limit and count >= a.limit:
            break
        seed = a.seed_start + i
        if seed in rows:
            continue
        asset_id = ids[i % len(ids)]
        robot_kind = robots[(i // len(ids) * 7 + i * 3) % len(robots)]
        try:
            r = generate_one(asset_id, robot_kind, seed, out)
            # on IK failure, retry through other robot morphologies to keep asset coverage
            if r is None or r.get("rejected"):
                for alt in robots:
                    if alt == robot_kind:
                        continue
                    r = generate_one(asset_id, alt, seed, out)
                    if r is not None and not r.get("rejected"):
                        robot_kind = alt
                        break
            if r is None or r.get("rejected"):
                print(json.dumps({"ok": False, "seed": seed, "reason": "ik"}), flush=True)
                continue
            if r["state_sha256"] in known:
                print(json.dumps({"ok": False, "seed": seed, "reason": "dup"}), flush=True)
                continue
            rows[seed] = r; known.add(r["state_sha256"]); count += 1
            with mf.open("w") as f:
                for rr in rows.values():
                    f.write(json.dumps(rr, ensure_ascii=False) + chr(10))
            print(json.dumps({"ok": True, "seed": seed, "asset": asset_id,
                              "robot": robot_kind, "total": count,
                              "elapsed": round(time.monotonic() - t0, 1)}), flush=True)
        except Exception as ex:
            print(json.dumps({"ok": False, "seed": seed,
                              "err": type(ex).__name__ + ": " + str(ex)[:200]}), flush=True)
    print(json.dumps({"done": True, "total": count,
                      "elapsed": round(time.monotonic() - t0, 1)}), flush=True)

if __name__ == "__main__":
    main()
