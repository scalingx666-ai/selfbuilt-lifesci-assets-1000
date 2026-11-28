#!/usr/bin/env python3
"""Assemble a composite MuJoCo scene: one main instrument + backgrounds + a robot."""
from __future__ import annotations
import numpy as np
import mujoco
import robotlib
from assetlib import LIB

TABLE_Z = 0.80
W = 224
H = 224
NL = chr(10)

def quat_lookat(eye, target):
    eye = np.asarray(eye, float); target = np.asarray(target, float)
    z = eye - target; z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]); x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z]).ravel()
    q = np.empty(4); mujoco.mju_mat2Quat(q, R)
    return q / np.linalg.norm(q)

def _pick_bg(rng, main_id, n):
    pool = [i for i in LIB.ids() if i != main_id]
    return list(rng.choice(pool, size=n, replace=False))

def make_scene(asset_id, robot_kind, seed, palette=None, n_bg=2):
    rng = np.random.default_rng(seed)
    if palette is None:
        palette = int(seed) % len(robotlib.PALETTES)
    bx, by, bz = LIB.dims(asset_id)
    scale = float(rng.uniform(0.18, 0.26)) / max(bx, by, 1e-6)
    scale = min(scale, 0.24 / max(bz, 1e-6))
    scale = max(scale, 0.05)

    mx = float(rng.uniform(-0.24, -0.12)); my = float(rng.uniform(-0.06, 0.06))
    main_pos = (mx, my, TABLE_Z)
    yaw = float(rng.uniform(-np.pi, np.pi))
    main_xml = LIB.body_xml(asset_id, "main", main_pos, yaw, scale)
    # A real graspable object (sample tube) sits on the bench beside the instrument.
    # It is a mocap body so it can genuinely follow the gripper during pick-and-place.
    # Operation zone is the clear right half of the bench; no instrument sits here.
    obj_src = (round(float(rng.uniform(0.06, 0.13)), 4),
               round(float(rng.uniform(-0.10, 0.10)), 4),
               round(TABLE_Z + 0.026, 4))
    obj_dst = (round(float(obj_src[0] - rng.uniform(0.12, 0.18)), 4),
               round(float(np.clip(obj_src[1] + rng.uniform(-0.08, 0.08), -0.12, 0.12)), 4),
               round(TABLE_Z + 0.030, 4))
    # grasp point = tube centre, where the parallel jaws actually pinch
    op = (obj_src[0], obj_src[1], round(TABLE_Z + 0.018, 4))
    op2 = (obj_dst[0], obj_dst[1], round(TABLE_Z + 0.018, 4))
    obj_color = "0.85 0.30 0.25 1"
    # DYNAMIC rigid body: has mass, collides, can be pinched by friction.
    obj_xml = ('<body name="gripped_object" pos="' +
               " ".join(str(v) for v in obj_src) + '">' +
               '<freejoint name="obj_free"/>' +
               '<geom name="gripped_obj_g" type="cylinder" size="0.011 0.018"' +
               ' rgba="' + obj_color + '" mass="0.02" friction="1.6 0.05 0.005" condim="3"/>' +
               '<geom name="gripped_cap_g" type="cylinder" size="0.009 0.003"' +
               ' pos="0 0 0.018" rgba="0.92 0.92 0.90 1" mass="0.002"/>' +
               '</body>')

    if robot_kind == "gantry_xy":
        base = (0.30, 0.0, TABLE_Z + 0.10)
    elif robot_kind == "arm_scara":
        # SCARA eef sits ~5 mm above its base at j3=0 and only travels downward;
        # mount it on a riser so the whole work zone (0.83..0.93 m) is reachable.
        base = (0.10, 0.0, TABLE_Z + 0.125)
    else:
        base = (0.30, float(rng.uniform(-0.04, 0.04)), TABLE_Z)
    robot_xml, arm_joints, grip_joints = robotlib.robot_mjcf(robot_kind, base, palette)
    act = robotlib.robot_actuators(robot_kind)

    bg_ids = _pick_bg(rng, asset_id, n_bg)
    bg_xml_parts = []
    for k, bid in enumerate(bg_ids):
        bbx, bby, bbz = LIB.dims(bid)
        s2 = min(0.14 / max(bbx, bby, 1e-6), 0.16 / max(bbz, 1e-6))
        s2 = max(s2, 0.035)
        px = float(-0.29 - 0.10 * (k % 2) + rng.uniform(-0.02, 0.02))
        py = float(-0.16 + 0.16 * (k % 3) + rng.uniform(-0.02, 0.02))
        bg_xml_parts.append(LIB.body_xml(bid, "bg" + str(k), (px, py, TABLE_Z),
                                         float(rng.uniform(-np.pi, np.pi)), s2))

    center = np.array([mx, my, TABLE_Z + 0.16])
    az = float(rng.uniform(-np.pi, np.pi))
    el = float(rng.uniform(0.30, 0.95))
    dist = float(rng.uniform(0.95, 1.60))
    eye = center + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    camq = quat_lookat(eye, center)
    fovy = float(rng.uniform(42.0, 62.0))
    cam_pos = " ".join(str(round(float(v), 4)) for v in eye)
    cam_quat = " ".join(str(round(float(v), 5)) for v in camq)
    # fixed close-up camera above the operation point (stable, always sees the work area)
    ce = np.array(op, float) + np.array([0.06, -0.10, 0.34])
    cq = quat_lookat(ce, np.array(op, float))
    cpos = " ".join(str(round(float(v), 4)) for v in ce)
    cquat = " ".join(str(round(float(v), 5)) for v in cq)

    lines = [
        '<mujoco model="v2scene">',
        '  <compiler angle="radian" autolimits="true"/>',
        '  <option timestep="0.002" integrator="implicitfast" impratio="3" iterations="20"/>',
        '  <visual><global azimuth="0" elevation="-25" offwidth="' + str(W) + '" offheight="' + str(H) + '"/>',
        '    <headlight ambient="0.55 0.55 0.55" diffuse="0.45 0.45 0.45" specular="0.10 0.10 0.10"/>',
        '  </visual>',
        '  <asset/>',
        '  <worldbody>',
        '    <light name="top" pos="0 0 2.6" dir="0 0 -1" diffuse="0.9 0.9 0.9" specular="0.2 0.2 0.2"/>',
        '    <light name="side" pos="-1.2 0.8 1.8" dir="0.6 -0.4 -0.8" diffuse="0.6 0.6 0.65"/>',
        '    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 0" rgba="0.30 0.32 0.35 1"/>',
        '    <geom name="table" type="box" size="0.42 0.30 0.012" pos="0 0 0.788" rgba="0.72 0.74 0.76 1" friction="1.5 0.1 0.01" solimp="0.99 0.999 0.0005" solref="0.004 1"/>',
        robot_xml,
        main_xml,
        obj_xml,
        NL.join(bg_xml_parts),
        '    <camera name="world_cam" pos="' + cam_pos + '" quat="' + cam_quat + '" fovy="' + str(round(fovy, 2)) + '"/>',
        '    <camera name="wrist_cam" pos="' + cpos + '" quat="' + cquat + '" fovy="55"/>',
        '  </worldbody>',
        '  <actuator>',
        '  ' + act,
        '  </actuator>',
        '</mujoco>',
    ]
    mjcf = NL.join(lines)

    info = dict(asset_id=asset_id, robot_kind=robot_kind, palette=palette,
                archetype=LIB.archetype(asset_id), name_en=LIB.name_en(asset_id),
                name_zh=LIB.name_zh(asset_id), scale=round(scale, 5),
                main_pos=[round(v, 4) for v in main_pos], yaw=round(yaw, 4),
                op=list(op), op2=list(op2), obj_src=list(obj_src), obj_dst=list(obj_dst),
                obj_rest_z=round(TABLE_Z + 0.018, 5),
                base=[round(v, 4) for v in base],
                arm_joints=arm_joints, grip_joints=grip_joints,
                bg_ids=bg_ids,
                camera=dict(pos=[round(float(v), 5) for v in eye],
                            quat=[round(float(v), 5) for v in camq],
                            fovy=round(fovy, 3), azimuth=round(az, 4),
                            elevation=round(el, 4), distance=round(dist, 4)))
    return mjcf, info
