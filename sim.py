#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3 rollout: IK plans a reference, a PD servo tracks it, mj_step integrates physics.

action = position-servo command sent to the controller (what a robot policy emits).
state  = joint configuration AFTER physics integration (gravity/contact/friction).
The tube is a free rigid body: it is never teleported, it moves only when the
jaws physically pinch it. Slips and failed grasps are real and visible.

v3 adds
  * clearance checking of the planned reference against the instruments
    (mj_geomDistance), so the arm never plans a path through an instrument;
  * contact tracking between the finger pads and the tube, so "grasped" means
    "the fingers are actually touching the tube", not "the tube is near the gripper";
  * penetration diagnostics (max penetration depth against instruments/bench).
"""
from __future__ import annotations
import numpy as np
import mujoco
import planner

GRIP_Q = np.array([1.0, 0.0, 0.0, 0.0])   # gripper +z up, jaws straddle +/-y

DT = 0.002
CTRL_DECIM = 10          # 200 Hz servo update
FRAME_DECIM = 25         # 20 Hz recorded frames
WARMUP = 200

TUBE_R = 0.018
JAW_HALF_Y = 0.005
JAW_Y0 = 0.026           # finger body offset from the gripper axis
JAW_CLOSED = (TUBE_R - JAW_Y0 + JAW_HALF_Y) - 0.0005    # just touching the tube
JAW_OPEN = 0.028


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


def _ease(a, b, n):
    t = np.linspace(0.0, 1.0, n)
    s = t * t * (3.0 - 2.0 * t)
    return a + (b - a) * s[:, None]


def gripper_value(open_amount):
    """open_amount 0 = closed on the tube, 1 = fully open."""
    return JAW_CLOSED + (JAW_OPEN - JAW_CLOSED) * float(np.clip(open_amount, 0, 1))


def _wrist_penalty(model, data, arm_joints, tube_xy, tube_top, q_prev=None):
    """Penalise IK solutions where a forearm link would sweep through the tube.

    The whole ancestor chain of the gripper is checked: a link is "in the way"
    when it is horizontally close to the tube axis and vertically near the tube.
    """
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grip_palm")
    if gid < 0:
        return None
    chain = []
    b = int(model.body_parentid[gid])
    while b > 0:
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm in ("robot_base", "grip_fl", "grip_fr"):
            break
        chain.append(b)
        b = int(model.body_parentid[b])
    aq = qadr(model, arm_joints)
    txy = np.asarray(tube_xy, float)

    def penalty(q):
        for a, v in zip(aq, q):
            data.qpos[a] = float(v)
        mujoco.mj_kinematics(model, data)
        pen = 0.0
        for b in chain:
            p = data.xpos[b]
            d = float(np.hypot(p[0] - txy[0], p[1] - txy[1]))
            if d < 0.055 and p[2] < tube_top + 0.035:
                pen += (0.055 - d) * 6.0 + max(0.0, tube_top + 0.035 - p[2]) * 3.0
        if q_prev is not None:
            # stay close to the previous posture: the arm must move smoothly,
            # not jump between IK branches
            pen += 0.55 * float(np.linalg.norm(q - q_prev))
        return pen

    return penalty


def _build_reference_once(model, data, info, seed, lift=0.10):
    arm = info['arm_joints']
    ids = planner.joint_ids(model, arm)
    lo = np.array([model.jnt_range[j, 0] for j in ids], float)
    hi = np.array([model.jnt_range[j, 1] for j in ids], float)
    src = np.asarray(info['op'], float)
    dst = np.asarray(info['op2'], float)

    def wp(p, dz=0.0):
        return np.asarray(p, float) + np.array([0, 0, dz])

    wps = [
        (wp(src, lift), 1.0),   # approach above the tube
        (wp(src, 0.0), 1.0),    # descend, jaws open
        (wp(src, 0.0), 0.0),    # close on the tube
        (wp(src, lift), 0.0),   # lift
        (wp(dst, lift), 0.0),   # transport
        (wp(dst, 0.0), 0.0),    # descend to the destination
        (wp(dst, 0.0), 1.0),    # release
        (wp(dst, lift), 1.0),   # retreat
    ]
    q = lo + (hi - lo) * 0.5
    keys = []
    # keep the wrist above the tube so the forearm never sweeps through it
    tube_top = float(src[2]) + 0.030
    penalty = _wrist_penalty(model, data, arm, src[:2], tube_top, q_prev=None)
    for wi, (pos, gopen) in enumerate(wps):
        penalty = _wrist_penalty(model, data, arm, src[:2], tube_top, q_prev=q)
        q, e, ok = planner.pose_ik(model, data, arm, pos, GRIP_Q, q_init=q,
                                   seed=seed + wi * 13, restarts=10, extra=penalty)
        if e > 0.10:
            return None
        keys.append((q.copy(), gopen))

    # slower, denser trajectory: ~104 recorded frames (5 s at 20 fps) so the
    # motion reads as a real robot instead of a fast jump-cut animation
    seg_steps = [34, 22, 19, 34, 48, 22, 19]
    dwell_after = {0: 10, 1: 22, 3: 10, 5: 19, 6: 13}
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
    return np.array(ref_q), np.clip(np.array(ref_g), 0.0, 1.0)


# ---------------------------------------------------------------------------
# collision awareness
# ---------------------------------------------------------------------------
def _geom_ids(model, prefix):
    ids = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith(prefix + "_"):
            ids.append(i)
    return ids


def _robot_geom_ids(model):
    out = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith(("grip_", "l1_", "l2_", "l3_", "l4_", "l5_", "l6_", "l7_",
                          "s1_", "s2_", "s3_", "s4_", "g1_", "g2_", "g3_", "g4_",
                          "base_ped", "gantry_col")):
            out.append(i)
    return out


def _tube_geom_ids(model):
    out = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith("gripped_"):
            out.append(i)
    return out


def _instrument_geom_ids(model):
    out = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith(("main_", "bg0_", "bg1_")):
            out.append(i)
    return out


def _geom_min_z(model, data, gid):
    """Lowest world z of a geom, using the exact AABB of the geom primitive."""
    t = int(model.geom_type[gid])
    sz = np.asarray(model.geom_size[gid], float)
    R = np.asarray(data.geom_xmat[gid], float).reshape(3, 3)
    p0 = np.asarray(data.geom_xpos[gid], float)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        ext = sz
        pts = np.array([[sx * ext[0], sy * ext[1], sz * ext[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ R.T + p0
        return float(pts[:, 2].min())
    if t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        radius = float(sz[0])
        half_len = float(sz[1]) if t == mujoco.mjtGeom.mjGEOM_CAPSULE else float(sz[1])
        axis = R[:, 2]                      # local z of the geom in world
        dz = float(axis[2])
        vertical = radius * np.sqrt(max(0.0, 1.0 - dz * dz)) + abs(dz) * half_len
        return float(p0[2] - vertical)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(p0[2] - sz[0])
    ext = sz
    pts = np.array([[sx * ext[0], sy * ext[1], sz * ext[2]]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ R.T + p0
    return float(pts[:, 2].min())


def _geom_bound_radius(model, gid):
    """Radius of a bounding sphere around a geom (conservative)."""
    t = int(model.geom_type[gid])
    sz = np.asarray(model.geom_size[gid], float)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return float(np.linalg.norm(sz))
    if t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        return float(np.sqrt(sz[0] ** 2 + sz[1] ** 2))
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(sz[0])
    return float(np.linalg.norm(sz))


def reference_clearance(model, data, info, ref_q, gq_list, bench_top=0.80):
    """Clearance of the planned path.

    Three independent checks:
      * bench clearance: analytic lowest point of every robot geom vs the bench top
        (catches a finger dipping below the table, which mj_geomDistance hides);
      * instrument clearance: true 3D distance to the instrument geoms;
      * tube clearance: no link except the finger pads may come near the tube.
    A cheap bounding-sphere pre-filter keeps this affordable.
    """
    robot = _robot_geom_ids(model)
    instr = _instrument_geom_ids(model)
    tube = _tube_geom_ids(model)
    finger = set()
    for i in robot:
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm in ("grip_fl_g", "grip_fr_g"):
            finger.add(i)
    aq = qadr(model, info['arm_joints'])
    gq = qadr(model, info['grip_joints'])
    oq = obj_qadr(model)
    src = np.asarray(info['obj_src'], float)
    r_robot = {g: _geom_bound_radius(model, g) for g in robot}
    r_instr = {g: _geom_bound_radius(model, g) for g in instr}
    r_tube = {g: _geom_bound_radius(model, g) for g in tube}

    worst_bench = 9.9
    worst_instr = 9.9
    worst_pair = ("", "")
    step = max(1, len(ref_q) // 30)
    for k in range(0, len(ref_q), step):
        for a, v in zip(aq, ref_q[k]):
            data.qpos[a] = float(v)
        gval = gq_list[k]
        if np.isscalar(gval):
            gval = (gval, gval)
        for a, v in zip(gq, gval):
            data.qpos[a] = float(v)
        data.qpos[oq:oq + 3] = src
        data.qpos[oq + 3:oq + 7] = np.array([1, 0, 0, 0])
        mujoco.mj_forward(model, data)

        for g1 in robot:
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
            if nm in ("base_ped", "gantry_col"):
                continue            # the pedestal is supposed to rest on the bench
            dz = _geom_min_z(model, data, g1) - bench_top
            if dz < worst_bench:
                worst_bench = dz

        p1 = {g: np.asarray(data.geom_xpos[g], float) for g in robot}
        p2 = {g: np.asarray(data.geom_xpos[g], float) for g in instr}
        p3 = {g: np.asarray(data.geom_xpos[g], float) for g in tube}

        # tube clearance: only the finger pads may approach it (exact distance
        # for the pairs that the bounding spheres flag as close)
        # the jaws may only touch the tube while they are closing/closed;
        # while open they have to keep clear of it, otherwise the descent
        # sweeps the fingers through the tube and knocks it away
        open_jaws = float(gval[0]) > 0.020   # jaws still fully open
        for g1 in robot:
            exempt = g1 in finger and not open_jaws
            for g2 in tube:
                if exempt:
                    continue
                d = float(np.linalg.norm(p1[g1] - p3[g2]))
                if d > r_robot[g1] + r_tube[g2] + 0.02:
                    continue
                ft = np.zeros(6)
                mujoco.mj_geomDistance(model, data, g1, g2, 2.0, ft)
                if not np.any(ft):
                    continue
                dist = float(np.linalg.norm(ft[3:] - ft[:3]))
                if g1 in finger and open_jaws:
                    dist -= 0.012      # keep the open fingers 12 mm away
                if dist < worst_instr:
                    worst_instr = dist
                    worst_pair = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1),
                                  mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2))

        # instrument clearance (exact distance, only for close pairs)
        for g1 in robot:
            for g2 in instr:
                d = float(np.linalg.norm(p1[g1] - p2[g2]))
                if d > r_robot[g1] + r_instr[g2] + 0.05:
                    continue
                ft = np.zeros(6)
                mujoco.mj_geomDistance(model, data, g1, g2, 2.0, ft)
                if not np.any(ft):
                    continue
                dist = float(np.linalg.norm(ft[3:] - ft[:3]))
                if dist < worst_instr:
                    worst_instr = dist
                    worst_pair = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1),
                                  mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2))
    return min(worst_bench, worst_instr), worst_pair, worst_bench, worst_instr


def build_reference(model, data, info, seed, attempts=8):
    """Build a reference and reject it if it would push through an instrument."""
    best = None
    for a in range(attempts):
        lift = 0.10 + 0.02 * (a % 3)
        ref = _build_reference_once(model, data, info, seed + a * 101, lift=lift)
        if ref is None:
            continue
        ref_q, ref_g = ref
        gv = [gripper_value(g) for g in ref_g]
        clr, pair, bench, instr = reference_clearance(model, data, info, ref_q, gv)
        if clr < 0.002:
            continue                      # path touches or penetrates bench/instrument
        if best is None or clr > best[2]:
            best = (ref_q, ref_g, clr)
        if clr > 0.02:
            break
    if best is None:
        return None
    return best[0], best[1], best[2]


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------
def _set_pose(model, data, aq, gq, q, gval):
    for a, v in zip(aq, q):
        data.qpos[a] = float(v)
    for a in gq:
        data.qpos[a] = gval
    mujoco.mj_forward(model, data)


def _apply_gravity_comp(model, data, dofs):
    data.qfrc_applied[:] = 0.0
    data.qfrc_applied[dofs] = data.qfrc_bias[dofs]


def _tube_collision(model, data):
    """Penetration between the tube and any robot part that is not a finger pad.

    A finger pad is *supposed* to touch the tube; any other link touching it means
    the arm swept through the object and knocked it away.
    """
    ids = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm in ("grip_fl_g", "grip_fr_g"):
            continue
        if nm.startswith(("grip_", "l1_", "l2_", "l3_", "l4_", "l5_", "l6_", "l7_",
                          "s1_", "s2_", "s3_", "s4_", "g1_", "g2_", "g3_", "g4_",
                          "base_ped", "gantry_col")):
            ids.append(i)
    tube = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith("gripped_"):
            tube.append(i)
    worst = 0.0
    for c in data.contact[:data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in ids and g2 in tube) or (g2 in ids and g1 in tube):
            pen = -float(c.dist)
            if pen > worst:
                worst = pen
    return worst


def _world_contact_penetration(model, data):
    """Deepest penetration between a robot link and the bench/instruments."""
    robot = set(_robot_geom_ids(model))
    world = set()
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith(("main_", "bg0_", "bg1_")) or nm in ("table", "floor", "backwall"):
            world.add(i)
    worst = 0.0
    n_frames = 0
    for c in data.contact[:data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in robot and g2 in world) or (g2 in robot and g1 in world):
            pen = -float(c.dist)
            if pen > worst:
                worst = pen
            n_frames += 1
    return worst, n_frames


def _finger_tube_contact(model, data):
    """True when a finger pad is actually touching the tube."""
    ids = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm in ("grip_fl_g", "grip_fr_g"):
            ids.append(i)
    tube = []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if nm.startswith("gripped_"):
            tube.append(i)
    for c in data.contact[:data.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in ids and g2 in tube) or (g2 in ids and g1 in tube):
            return True
    return False


def rollout(model, data, info, ref_q, ref_g, seed):
    arm = info['arm_joints']; grip = info['grip_joints']
    aq = qadr(model, arm)
    gq = qadr(model, grip)
    arm_dofs = [int(model.jnt_dofadr[j]) for j in planner.joint_ids(model, arm)]
    n_ref = len(ref_q)

    oq = obj_qadr(model)
    ojd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'obj_free')
    odof = int(model.jnt_dofadr[ojd])
    src = np.asarray(info['obj_src'], float)
    data.qpos[oq:oq + 3] = src
    data.qpos[oq + 3:oq + 7] = np.array([1, 0, 0, 0])
    data.qvel[odof:odof + 6] = 0.0

    g0 = gripper_value(ref_g[0])
    data.ctrl[:] = list(ref_q[0]) + [g0, g0]
    _set_pose(model, data, aq, gq, ref_q[0], g0)
    for _ in range(WARMUP):
        _apply_gravity_comp(model, data, arm_dofs)
        mujoco.mj_step(model, data)
    if not np.isfinite(data.qpos).all():
        return None

    act_list, state_list, obj_list, objq_list, eef_list = [], [], [], [], []
    contact_list = []
    max_pen = 0.0
    max_tube_pen = 0.0
    bench_contact_frames = 0
    sid = planner.eef_id(model)
    max_track = 0.0
    for step in range(n_ref * CTRL_DECIM):
        k = min(step // CTRL_DECIM, n_ref - 1)
        gv = gripper_value(ref_g[k])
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
            contact_list.append(bool(_finger_tube_contact(model, data)))
            tpen = _tube_collision(model, data)
            if tpen > max_tube_pen:
                max_tube_pen = tpen
            pen, ncon = _world_contact_penetration(model, data)
            if pen > max_pen:
                max_pen = pen
            bench_contact_frames += int(ncon > 0)
            if k < n_ref - 1:
                max_track = max(max_track,
                                float(np.max(np.abs(data.qpos[aq] - ref_q[k]))))

    acts = np.array(act_list, np.float32)
    states = np.array(state_list, np.float32)
    objs = np.array(obj_list, np.float32)
    objqs = np.array(objq_list, np.float32)
    eefs = np.array(eef_list, np.float32)
    contacts = np.array(contact_list, bool)
    rest = float(info.get('obj_rest_z', src[2]))
    diag = dict(
        obj_travel=float(np.linalg.norm(objs[-1] - objs[0])),
        obj_final=[round(float(v), 5) for v in objs[-1]],
        obj_start=[round(float(v), 5) for v in objs[0]],
        obj_lift=float(objs[:, 2].max() - rest),
        max_obj_step=float(np.linalg.norm(np.diff(objs, axis=0), axis=1).max()),
        max_track=float(max_track),
        finite=bool(np.isfinite(states).all()),
        state_min=float(states.min()), state_max=float(states.max()),
        eef_max_step=float(np.linalg.norm(np.diff(eefs, axis=0), axis=1).max()),
        contact_frames=int(contacts.sum()),
        max_link_penetration=float(max_pen),
        max_tube_penetration=float(max_tube_pen),
        dst_error=float(np.linalg.norm(objs[-1][:2] - np.asarray(info["obj_dst"], float)[:2])),
        bench_contact_frames=int(bench_contact_frames),
        contact_ratio=float(contacts.mean()),
        # a grasp is only "held" if the fingers kept touching the tube
        grasp_success=bool(contacts.mean() > 0.45 and
                           (objs[:, 2].max() - rest) > 0.006 and
                           float(np.linalg.norm(objs[-1] - objs[0])) > 0.04),
    )
    return acts, states, objs, objqs, diag
