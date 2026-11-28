#!/usr/bin/env python3
"""Hybrid dataset generation: IK reference + PD servo + mj_step physics.

action = servo command sent to the controller (policy output).
state  = joint configuration after physics integration (gravity/contact/friction).
The tube is a free rigid body; its trajectory comes only from mj_step, never mocap.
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
ACT_DIM = 9  # 7 arm joints + 2 jaws; shorter robots zero-padded


def render(model, states, objqs, outdir):
    """Render recorded physics states. Object pose is qpos from mj_step."""
    outdir.mkdir(parents=True, exist_ok=True)
    arm_names = None  # state layout: [arm joints..., fl, fr]
    r = mujoco.Renderer(model, H, W)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    rd = mujoco.MjData(model)
    oq = sim.obj_qadr(model)
    nq = model.nq
    w0 = imageio.get_writer(str(outdir / "world.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    w1 = imageio.get_writer(str(outdir / "wrist.mp4"), format="mp4", mode="I",
                            fps=FPS, codec="libx264", ffmpeg_params=["-crf", "23"])
    try:
        for i in range(len(states)):
            # arm qpos indices are the trailing DOFs before the free object.
            # state is [arm..., fl, fr]; place them at their joint qpos addresses.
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


def generate_one(asset_id, robot_kind, seed, outdir):
    mjcf, info = scene.make_scene(asset_id, robot_kind, seed, n_bg=2)
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    ref = sim.build_reference(model, data, info, seed)
    if ref is None:
        return {"rejected": True, "reason": "ik"}
    out = sim.rollout(model, data, info, ref[0], ref[1], seed)
    if out is None:
        return {"rejected": True, "reason": "physics"}
    acts, states, objs, objqs, diag = out
    if not diag["finite"] or diag["max_obj_step"] > 0.25:
        return {"rejected": True, "reason": "unstable"}
    true_dim = int(acts.shape[1])
    def pad9(x):
        p = np.zeros((len(x), ACT_DIM), np.float32); p[:, :x.shape[1]] = x; return p
    acts9, states9 = pad9(acts), pad9(states)
    ep = outdir / ("hy_%06d" % seed)
    nframes = render(model, states, objqs, ep)
    digest = hashlib.sha256(states.tobytes()).hexdigest()
    row = dict(
        seed=seed, asset_id=asset_id, name_en=info["name_en"], name_zh=info["name_zh"],
        archetype=info["archetype"], robot_kind=robot_kind,
        scene=dict(scale=info["scale"], main_pos=info["main_pos"], yaw=info["yaw"],
                   base=info["base"], bg_ids=info["bg_ids"], op=info["op"], op2=info["op2"],
                   obj_src=info["obj_src"], obj_dst=info["obj_dst"]),
        camera=info["camera"], path=ep.name, fps=FPS, resolution=[H, W],
        video_frames=nframes, physics_frames=int(len(states)),
        state_sha256=digest, action_dim=ACT_DIM, state_dim=ACT_DIM, true_dim=true_dim,
        n_arm=len(info["arm_joints"]), arm_joints=info["arm_joints"], grip_joints=info["grip_joints"],
        obj_travel=round(diag["obj_travel"], 4), obj_lift=round(diag["obj_lift"], 4),
        max_obj_step=round(diag["max_obj_step"], 4), max_track=round(diag["max_track"], 4),
        eef_max_step=round(diag["eef_max_step"], 4),
        grasp_success=bool(diag["obj_lift"] > 0.006 and diag["obj_travel"] > 0.04),
        finite=diag["finite"],
    )
    (ep / "meta.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
    np.save(ep / "action.npy", acts9)
    np.save(ep / "state.npy", states9)
    np.save(ep / "obj_qpos.npy", objqs)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=1000)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--output", default="/Users/max/codebase/rsi/_selfbuilt_v2/data_hybrid")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    mf = out / "episodes.jsonl"
    rows = {}
    if mf.exists():
        for line in mf.read_text().splitlines():
            if line.strip():
                rr = json.loads(line); rows[rr["seed"]] = rr
    known = {rr["state_sha256"] for rr in rows.values()}
    ids = list(LIB.ids())
    np.random.default_rng(20260101).shuffle(ids)
    robots = scene.robotlib.ROBOTS
    t0 = time.monotonic(); count = 0
    for i in range(a.num):
        if a.limit and count >= a.limit: break
        seed = a.seed_start + i
        if seed in rows: continue
        asset_id = ids[i % len(ids)]
        robot_kind = robots[(i // len(ids) * 7 + i * 3) % len(robots)]
        try:
            row = generate_one(asset_id, robot_kind, seed, out)
            if row is None or row.get("rejected"):
                for alt in robots:
                    if alt == robot_kind: continue
                    row = generate_one(asset_id, alt, seed, out)
                    if row is not None and not row.get("rejected"):
                        robot_kind = alt; break
            if row is None or row.get("rejected"):
                print(json.dumps({"ok": False, "seed": seed, "reason": "rejected"}), flush=True)
                continue
            if row["state_sha256"] in known:
                print(json.dumps({"ok": False, "seed": seed, "reason": "dup"}), flush=True)
                continue
            rows[seed] = row; known.add(row["state_sha256"]); count += 1
            with mf.open("w") as f:
                for rr in rows.values():
                    f.write(json.dumps(rr, ensure_ascii=False) + chr(10))
            print(json.dumps({"ok": True, "seed": seed, "asset": asset_id, "robot": robot_kind,
                              "grasp": row["grasp_success"], "lift": row["obj_lift"],
                              "travel": row["obj_travel"], "total": count,
                              "elapsed": round(time.monotonic() - t0, 1)}), flush=True)
        except Exception as ex:
            print(json.dumps({"ok": False, "seed": seed,
                              "err": type(ex).__name__ + ": " + str(ex)[:200]}), flush=True)
    print(json.dumps({"done": True, "total": count,
                      "elapsed": round(time.monotonic() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()