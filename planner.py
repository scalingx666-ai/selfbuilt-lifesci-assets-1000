#!/usr/bin/env python3
"""Generalized damped-LS inverse kinematics: variable DOF, hinge + slide, multi-restart."""
from __future__ import annotations
import numpy as np
import mujoco

def joint_ids(model, names):
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]

def qadr_of(model, jid):
    return int(model.jnt_qposadr[jid])

def eef_id(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "eef")

def eef_pos(model, data):
    return np.array(data.site_xpos[eef_id(model)], float)

def _ik_once(model, data, qadr, lo, hi, target, sid, q, n_iter, lam, tol):
    best_q, best_e = q.copy(), 1e9
    for it in range(n_iter):
        for a, v in zip(qadr, q):
            data.qpos[a] = float(v)
        mujoco.mj_forward(model, data)
        err = target - eef_pos(model, data)
        ne = float(np.linalg.norm(err))
        if ne < best_e:
            best_e, best_q = ne, q.copy()
        if ne < tol:
            return q, ne, True
        jac = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jac, None, sid)
        J = jac[:, qadr]
        A = J @ J.T + (lam ** 2) * np.eye(3)
        try:
            dq = J.T @ np.linalg.solve(A, err)
        except np.linalg.LinAlgError:
            return best_q, best_e, best_e < tol
        dq = np.clip(dq, -0.25, 0.25)
        q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
    return best_q, best_e, best_e < tol

def ik(model, data, arm_joints, target, q_init=None, n_iter=180, lam=0.04,
       tol=6e-3, seed=0, restarts=8):
    """Damped-LS IK with random restarts to escape local minima."""
    ids = joint_ids(model, arm_joints)
    qadr = [qadr_of(model, j) for j in ids]
    lo = np.array([model.jnt_range[j, 0] for j in ids], float)
    hi = np.array([model.jnt_range[j, 1] for j in ids], float)
    target = np.asarray(target, float)
    sid = eef_id(model)
    rng = np.random.default_rng(seed)
    n = len(ids)

    best_q, best_e, ok = None, 1e9, False
    for k in range(restarts):
        if k == 0 and q_init is not None:
            q = np.array(q_init, float).copy()
        else:
            q = lo + (hi - lo) * rng.uniform(0.15, 0.85, n)
        q, e, flag = _ik_once(model, data, qadr, lo, hi, target, sid, q,
                              n_iter, lam, tol)
        if e < best_e:
            best_e, best_q = e, q.copy()
        if flag:
            return q, e, True
    return best_q, best_e, False

def ease(t):
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)

def joint_trajectory(q0, q1, steps):
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    return np.array([q0 + (q1 - q0) * ease(i / max(steps - 1, 1)) for i in range(steps)])

def gripper_value(open_amount):
    # 0 = gentle pinch (-1 mm cmd, ~0.5 mm jaw penetration), 1 = fully open (35 mm)
    return -0.001 + 0.036 * float(np.clip(open_amount, 0, 1))


def ik_continuous(model, data, arm_joints, target, q_prev, tol=8e-3, seed=0, n_restarts=7):
    """IK that picks the solution CLOSEST to q_prev, keeping joint motion continuous.

    Plain IK has infinitely many solutions for the same end-effector pose; returning an
    arbitrary one makes the robot teleport between keyframes. Here every candidate
    solution is scored by distance to the previous configuration and the nearest one wins.
    """
    ids = joint_ids(model, arm_joints)
    qadr = [qadr_of(model, j) for j in ids]
    lo = np.array([model.jnt_range[j, 0] for j in ids], float)
    hi = np.array([model.jnt_range[j, 1] for j in ids], float)
    target = np.asarray(target, float)
    sid = eef_id(model)
    q_prev = np.asarray(q_prev, float)
    rng = np.random.default_rng(seed)
    n = len(ids)

    trials = [q_prev.copy()]
    trials += [lo + (hi - lo) * rng.uniform(0.2, 0.8, n) for _ in range(n_restarts)]
    best_q, best_score, best_q_err = None, 1e18, 1e18
    best_err = 1e18
    for q0 in trials:
        q, e, flag = _ik_once(model, data, qadr, lo, hi, target, sid,
                              q0.copy(), 250, 0.04, tol)
        if e < best_err:
            best_err, best_fallback = e, q.copy()
        if flag:
            score = float(np.linalg.norm(q - q_prev))
            if score < best_score:
                best_score, best_q, best_q_err = score, q.copy(), e
    if best_q is not None:
        return best_q, best_q_err, True
    return best_fallback, best_err, False

# ---------------------------------------------------------------------------
# 6-DOF pose IK: position + orientation, so the parallel jaws stay vertical.
# ---------------------------------------------------------------------------
def site_pose(model, data):
    """Return (position, rotation matrix) of the eef site."""
    p = np.array(data.site_xpos[eef_id(model)], float)
    R = np.array(data.site_xmat[eef_id(model)], float).reshape(3, 3)
    return p, R


def _quat_err(q_a, q_b):
    """Rotation difference q_a^-1 * q_b as a rotation vector (3,)."""
    dq = np.empty(4)
    mujoco.mju_negQuat(dq, q_a)
    qd = np.empty(4)
    mujoco.mju_mulQuat(qd, dq, q_b)
    if qd[0] < 0:
        qd *= -1
    axis = np.array(qd[1:], float)
    s = np.linalg.norm(axis)
    if s < 1e-8:
        return 2.0 * axis
    angle = 2.0 * np.arctan2(s, qd[0])
    return axis / s * angle


def _skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def _pose_ik_once(model, data, qadr, lo, hi, target_p, target_q, q,
                  n_iter, lam, pos_tol, rot_tol, extra=None, up_axis=False):
    """Iterate the damped-LS solve. `extra` is not used inside the loop.

    With `up_axis=True` only the TOOL AXIS orientation is constrained (the tool
    must point up); the yaw around it stays free. SCARA and gantry robots
    cannot realise an arbitrary quaternion, but they can always keep the tool
    vertical, which is all the grasp needs.
    """
    best_q, best_score, best_geom = q.copy(), 1e9, 1e9
    sid = eef_id(model)
    for it in range(n_iter):
        for a, v in zip(qadr, q):
            data.qpos[a] = float(v)
        mujoco.mj_forward(model, data)
        p, R = site_pose(model, data)
        qcur = np.empty(4)
        mujoco.mju_mat2Quat(qcur, R.ravel())
        perr = target_p - p
        rerr = _quat_err(qcur, target_q)
        if up_axis:
            axis = R[:, 2]
            aerr = axis - np.array([0.0, 0.0, 1.0])
            geom = float(np.linalg.norm(perr) + 0.05 * np.linalg.norm(aerr))
        else:
            geom = float(np.linalg.norm(perr) + 0.05 * np.linalg.norm(rerr))
        if geom < best_geom:
            best_score, best_q, best_geom = geom, q.copy(), geom
        if up_axis:
            ok_pose = (np.linalg.norm(perr) < pos_tol and
                       np.linalg.norm(axis - np.array([0.0, 0.0, 1.0])) < rot_tol)
        else:
            ok_pose = np.linalg.norm(perr) < pos_tol and np.linalg.norm(rerr) < rot_tol
        if ok_pose:
            return q, geom, True, geom
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        if up_axis:
            axis = R[:, 2]
            J = np.vstack([jacp[:, qadr], -_skew(axis) @ jacr[:, qadr]])  # 6 x nq
            err = np.concatenate([perr, np.array([0.0, 0.0, 1.0]) - axis])
        else:
            J = np.vstack([jacp[:, qadr], jacr[:, qadr]])  # 6 x nq
            err = np.concatenate([perr, rerr])
        A = J @ J.T + (lam ** 2) * np.eye(6)
        try:
            dq = J.T @ np.linalg.solve(A, err)
        except np.linalg.LinAlgError:
            return best_q, best_geom, False, best_geom
        dq = np.clip(dq, -0.20, 0.20)
        q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
    return best_q, best_geom, best_geom < pos_tol, best_geom


def pose_ik(model, data, arm_joints, target_p, target_q, q_init=None,
            n_iter=60, lam=0.05, pos_tol=6e-3, rot_tol=0.12,
            seed=0, restarts=8, extra=None, up_axis=True):
    """Damped-LS IK on 3D position + quaternion orientation of the eef site.

    All restarts are evaluated and the solution with the LOWEST total score
    (geometric error + optional `extra(q)` penalty) wins, so posture preferences
    such as "keep the forearm above the object" are actually honoured.
    """
    ids = joint_ids(model, arm_joints)
    qadr = [qadr_of(model, j) for j in ids]
    lo = np.array([model.jnt_range[j, 0] for j in ids], float)
    hi = np.array([model.jnt_range[j, 1] for j in ids], float)
    rng = np.random.default_rng(seed)
    n = len(ids)
    best_q, best_total, best_geom, any_ok = None, 1e18, 1e18, False
    for k in range(restarts):
        q = (np.array(q_init, float).copy() if k == 0 and q_init is not None
             else lo + (hi - lo) * rng.uniform(0.2, 0.8, n))
        qk, geom, flag, total = _pose_ik_once(model, data, qadr, lo, hi,
                                               target_p, target_q, q,
                                               n_iter, lam, pos_tol, rot_tol, extra,
                                               up_axis=up_axis)
        if flag:
            any_ok = True
            # the posture penalty is evaluated once per converged candidate
            total = geom + (float(extra(qk)) if extra is not None else 0.0)
            if total < best_total:
                best_total, best_q, best_geom = total, qk.copy(), geom
        elif geom < best_geom:
            best_geom = geom
            best_q = qk.copy()
    if best_q is None:
        return None, best_geom, False
    return best_q, best_geom, any_ok
