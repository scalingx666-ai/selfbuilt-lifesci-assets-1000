#!/usr/bin/env python3
"""Hybrid rollout: IK plans a reference, a PD servo tracks it, mj_step integrates physics.

Action = position-servo command issued to the controller (what a robot policy emits).
State  = joint configuration AFTER physics integration (gravity/contact/friction).
The tube is a free rigid body: it is never teleported; it moves only when the jaws
physically pinch it. Slips and failed grasps are therefore possible and visible.
"""
from __future__ import annotations
import numpy as np
import mujoco
import planner

# Identity orientation: gripper local +z = world up, jaws straddle +/-y.
GRIP_Q = np.array([1.0, 0.0, 0.0, 0.0])

DT = 0.002
CTRL_DECIM = 10          # 200 Hz servo update
FRAME_DECIM = 25         # 20 Hz recorded frames
WARMUP = 200


def qadr(model, names):
    return [planner.qadr_of(model, j) for j in planner.joint_ids(model, names)]


def obj_qadr(model):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'obj_free')
    return int(model.jnt_qposadr[jid])


def obj_pos(model, data):
    oq = obj_qadr(model)
    return np.array(data.qpos[oq:oq + 3], float)


def obj_qpos(model, data):
    oq = obj_qadr(model)
    return np.array(data.qpos[oq:oq + 7], float)


def _smooth(q, passes=3):
    q = np.asarray(q, float)
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    for _ in range(passes):
        ext = np.vstack([q[:1], q, q[-1:]])
        q = np.array([ext[i:i + 3].T @ k for i in range(len(q))])
    return q


def _ease(a, b, n):
    t = np.linspace(0.0, 1.0, n)
    s = t * t * (3.0 - 2.0 * t)
    return a + (b - a) * s[:, None]


def _build_reference_once(model, data, info, seed):
    """8 pick-and-place waypoints -> smooth per-control-step joint reference."""
    arm = info['arm_joints']
    ids = planner.joint_ids(model, arm)
    lo = np.array([model.jnt_range[j, 0] for j in ids], float)
    hi = np.array([model.jnt_range[j, 1] for j in ids], float)
    src = np.asarray(info['op'], float)       # settled grasp point (rest centre)
    dst = np.asarray(info['op2'], float)      # settled destination centre
    lift = 0.10
    def wp(p, lift_z=0.0):
        return np.asarray(p, float) + np.array([0, 0, lift_z])

    wps = [
        (wp(src, lift), 1.0),   # approach above source
        (wp(src, 0.0), 1.0),    # descend, jaws open
        (wp(src, 0.0), 0.0),    # close on the tube
        (wp(src, lift), 0.0),   # lift
        (wp(dst, lift), 0.0),   # transport
        (wp(dst, 0.0), 0.0),    # descend to destination
        (wp(dst, 0.0), 1.0),    # release
        (wp(dst, lift), 1.0),   # retreat
    ]
    q = lo + (hi - lo) * 0.5
    keys = []
    for wi, (pos, gopen) in enumerate(wps):
        q, e, ok = planner.pose_ik(model, data, arm, pos, GRIP_Q, q_init=q,
                                   seed=seed + wi * 13, restarts=16)
        if e > 0.12:
            return None
        keys.append((q.copy(), gopen))

    seg_steps = [22, 14, 12, 22, 30, 14, 12]
    dwell_after = {0: 6, 1: 12, 3: 4, 5: 10, 6: 8}
    ref_q, ref_g = [], []
    for i in range(len(keys) - 1):
        q0, g0 = keys[i]
        q1, g1 = keys[i + 1]
        n = seg_steps[i]
        for qq in _ease(q0, q1, n):
            ref_q.append(qq)
        for t in np.linspace(0.0, 1.0, n):
            ref_g.append(g0 + (g1 - g0) * t)
        for _ in range(dwell_after.get(i + 1, 0)):
            ref_q.append(q1.copy()); ref_g.append(g1)
    q_last, g_last = keys[-1]
    ref_q.append(q_last); ref_g.append(g_last)
    ref_q = _smooth(np.array(ref_q), passes=3)
    ref_g = np.clip(np.array(ref_g), 0.0, 1.0)
    return ref_q, ref_g


def _set_pose(model, data, aq, gq, q, gval):
    for a, v in zip(aq, q):
        data.qpos[a] = float(v)
    for a in gq:
        data.qpos[a] = gval
    mujoco.mj_forward(model, data)


def _apply_gravity_comp(model, data, dofs):
    # Cancel gravity/Coriolis on the arm DOFs only. Real robot controllers do
    # this so a modest position gain can track the IK reference without sag.
    # The object freejoint is deliberately excluded: it must obey gravity.
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[dofs] = data.qfrc_bias[dofs]


def rollout(model, data, info, ref_q, ref_g, seed):
    arm = info['arm_joints']; grip = info['grip_joints']
    aq = qadr(model, arm)
    gq = qadr(model, grip)
    arm_dofs = [int(model.jnt_dofadr[j]) for j in planner.joint_ids(model, arm)]
    n_ref = len(ref_q)

    # Reset the free object to its authored pose and zero velocity. build_reference
    # runs IK on `data`, so we must restore the physical state before integrating.
    oq = obj_qadr(model)
    ojd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'obj_free')
    odof = int(model.jnt_dofadr[ojd])
    src = np.asarray(info['obj_src'], float)  # physical spawn pose
    data.qpos[oq:oq + 3] = src
    data.qpos[oq + 3:oq + 7] = np.array([1, 0, 0, 0])
    data.qvel[odof:odof + 6] = 0.0

    g0 = planner.gripper_value(ref_g[0])
    data.ctrl[:] = list(ref_q[0]) + [g0, g0]
    _set_pose(model, data, aq, gq, ref_q[0], g0)
    for _ in range(WARMUP):
        _apply_gravity_comp(model, data, arm_dofs)
        mujoco.mj_step(model, data)
    if not np.isfinite(data.qpos).all():
        return None

    act_list, state_list, obj_list, objq_list, eef_list = [], [], [], [], []
    sid = planner.eef_id(model)
    max_track = 0.0
    for step in range(n_ref * CTRL_DECIM):
        k = min(step // CTRL_DECIM, n_ref - 1)
        gv = planner.gripper_value(ref_g[k])
        ctrl = np.array(list(ref_q[k]) + [gv, gv], float)
        data.ctrl[:] = ctrl
        _apply_gravity_comp(model, data, arm_dofs)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            return None
        if step % FRAME_DECIM == 0:
            act_list.append(ctrl.astype(np.float32))
            state = np.zeros(len(aq) + len(gq), float)
            state[:len(aq)] = data.qpos[aq]
            state[len(aq):] = data.qpos[gq]
            state_list.append(state.copy())
            obj_list.append(obj_pos(model, data))
            objq_list.append(obj_qpos(model, data))
            eef_list.append(np.array(data.site_xpos[sid], float))
            if k < n_ref - 1:
                max_track = max(max_track,
                                float(np.max(np.abs(data.qpos[aq] - ref_q[k]))))

    acts = np.array(act_list, np.float32)
    states = np.array(state_list, np.float32)
    objs = np.array(obj_list, np.float32)
    objqs = np.array(objq_list, np.float32)
    eefs = np.array(eef_list, np.float32)
    rest = float(info.get('obj_rest_z', src[2]))
    diag = dict(
        obj_travel=float(np.linalg.norm(objs[-1] - objs[0])),
        obj_final=objs[-1].copy(),
        obj_start=objs[0].copy(),
        obj_lift=float(objs[:, 2].max() - rest),
        max_obj_step=float(np.linalg.norm(np.diff(objs, axis=0), axis=1).max()),
        max_track=float(max_track),
        finite=bool(np.isfinite(states).all()),
        state_min=float(states.min()), state_max=float(states.max()),
        eef_max_step=float(np.linalg.norm(np.diff(eefs, axis=0), axis=1).max()),
    )
    return acts, states, objs, objqs, diag

def build_reference(model, data, info, seed, attempts=6):
    """Robust reference builder: retry with fresh IK seeds if a solve fails."""
    for a in range(attempts):
        ref = _build_reference_once(model, data, info, seed + a * 101)
        if ref is not None:
            return ref
    return None
