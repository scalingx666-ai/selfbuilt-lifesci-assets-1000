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
    return float(np.clip(open_amount, 0, 1)) * 0.055
