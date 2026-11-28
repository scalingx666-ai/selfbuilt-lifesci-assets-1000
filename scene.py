#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3 scene assembly: a bench, a grounded main instrument, grounded background
instruments that cannot interpenetrate, a robot, and one graspable tube.

Layout is solved, not sampled blindly:
  * every instrument is placed on a circle-packing test so no two instruments
    overlap and none of them intrudes into the manipulator workspace;
  * every instrument is grounded on the bench surface (no sinking, no floating);
  * the camera is validated by projecting the scene landmarks, so the main
    instrument, the tube and the gripper are always framed.
"""
from __future__ import annotations
import numpy as np
import mujoco
import robotlib
from assetlib import LIB

BENCH_TOP = 0.80
BENCH_HALF_X = 0.42
BENCH_HALF_Y = 0.30
W = 224
H = 224
NL = chr(10)

ROBOT_BASE_X = 0.30
WORK_CENTER = np.array([0.055, 0.0])
WORK_RADIUS = 0.155          # reserved clear area for tube + gripper motion
TUBE_R = 0.011               # tube radius (22 mm diameter)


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


def _rot_xy(hx, hy, yaw):
    """Half extents of a footprint rectangle after yaw rotation (axis aligned bound)."""
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return hx * c + hy * s, hx * s + hy * c


def _place_instruments(rng, asset_id, n_bg=2):
    """Circle-packing placement for the main instrument and the background ones."""
    for attempt in range(400):
        main_scale = float(rng.uniform(0.17, 0.23)) / max(LIB.dims(asset_id)[0], 1e-6)
        main_scale = min(main_scale, 0.21 / max(LIB.dims(asset_id)[2], 1e-6))
        main_scale = max(main_scale, 0.05)
        hx, hy = LIB.footprint(asset_id, main_scale)
        r_main = float(np.hypot(hx, hy))

        placed = []   # (x, y, radius)
        ok = True
        # main instrument: left half of the bench
        for _ in range(160):
            yaw = float(rng.uniform(-np.pi, np.pi))
            x = float(rng.uniform(-0.38, -0.17))
            y = float(rng.uniform(-0.21, 0.21))
            if np.hypot(x - WORK_CENTER[0], y - WORK_CENTER[1]) < r_main + WORK_RADIUS + 0.02:
                continue
            if np.hypot(x - ROBOT_BASE_X, y) < r_main + 0.20:
                continue
            placed.append((x, y, r_main, yaw, main_scale, asset_id))
            break
        else:
            ok = False
        if not ok:
            continue

        for k in range(n_bg):
            bid = None
            for _ in range(80):
                cand = LIB.ids()[int(rng.integers(len(LIB.ids())))]
                if cand != asset_id and all(cand != p[5] for p in placed):
                    bid = cand
                    break
            if bid is None:
                ok = False
                break
            s2 = float(rng.uniform(0.10, 0.14)) / max(max(LIB.dims(bid)[0], LIB.dims(bid)[1]), 1e-6)
            s2 = min(s2, 0.14 / max(LIB.dims(bid)[2], 1e-6))
            s2 = max(s2, 0.03)
            hx2, hy2 = LIB.footprint(bid, s2)
            r2 = float(np.hypot(hx2, hy2))
            for _ in range(200):
                yaw = float(rng.uniform(-np.pi, np.pi))
                x = float(rng.uniform(-0.40, -0.13))
                y = float(rng.uniform(-0.24, 0.24))
                if np.hypot(x - WORK_CENTER[0], y - WORK_CENTER[1]) < r2 + WORK_RADIUS + 0.02:
                    continue
                if np.hypot(x - ROBOT_BASE_X, y) < r2 + 0.19:
                    continue
                if any(np.hypot(x - p[0], y - p[1]) < r2 + p[2] + 0.015 for p in placed):
                    continue
                placed.append((x, y, r2, yaw, s2, bid))
                break
            else:
                ok = False
                break
        if ok and len(placed) == 1 + n_bg:
            return placed
    return None


def _sample_work_points(rng, placed):
    """Tube start/end inside the reserved work area, clear of every instrument."""
    margins = [p[2] for p in placed]
    for _ in range(400):
        sx = float(rng.uniform(-0.02, 0.15))
        sy = float(rng.uniform(-0.13, 0.13))
        if any(np.hypot(sx - p[0], sy - p[1]) < p[2] + 0.06 for p in placed):
            continue
        # destination: mostly towards the bench centre, stays in the work area
        for _ in range(60):
            dx = sx - float(rng.uniform(0.09, 0.15))
            dy = sy + float(rng.uniform(-0.09, 0.09))
            if not (-0.05 <= dx <= 0.16 and -0.15 <= dy <= 0.15):
                continue
            if any(np.hypot(dx - p[0], dy - p[1]) < p[2] + 0.06 for p in placed):
                continue
            if np.hypot(dx - sx, dy - sy) < 0.09:
                continue
            return (sx, sy), (dx, dy)
    return None, None


def _camera_for(rng, landmarks):
    """Random camera that actually frames the landmarks."""
    center = np.mean(np.array(landmarks), axis=0)
    radius = float(np.max(np.linalg.norm(np.array(landmarks) - center, axis=1))) + 0.06
    for _ in range(200):
        az = float(rng.uniform(-np.pi, np.pi))
        el = float(rng.uniform(0.22, 0.75))
        fovy = float(rng.uniform(38.0, 56.0))
        dist = radius / np.tan(np.radians(fovy) / 2.0) * float(rng.uniform(0.88, 1.02))
        eye = center + dist * np.array([np.cos(el) * np.cos(az),
                                        np.cos(el) * np.sin(az),
                                        np.sin(el) + 0.35])
        eye[2] = max(eye[2], center[2] + 0.25)
        quat = quat_lookat(eye, center)
        if _projects_ok(eye, quat, fovy, landmarks):
            return eye, quat, fovy, az, el, dist
    return None


def _projects_ok(eye, quat, fovy, landmarks, margin=0.92):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
    t = np.tan(np.radians(fovy) / 2.0)
    for p in landmarks:
        pc = R.T @ (np.asarray(p, float) - eye)
        if pc[2] > -0.05:
            return False
        x = pc[0] / (-pc[2]) / t
        y = pc[1] / (-pc[2]) / t
        if abs(x) > margin or abs(y) > margin:
            return False
    return True


def make_scene(asset_id, robot_kind, seed, palette=None, n_bg=2):
    rng = np.random.default_rng(seed)
    if palette is None:
        palette = int(seed) % len(robotlib.PALETTES)

    placed = _place_instruments(rng, asset_id, n_bg=n_bg)
    if placed is None:
        return None, None
    (src_xy, dst_xy) = _sample_work_points(rng, placed)
    if src_xy is None:
        return None, None

    # ---- robot placement ------------------------------------------------
    if robot_kind == "gantry_xy":
        base = (ROBOT_BASE_X, 0.0, BENCH_TOP)
    elif robot_kind == "arm_scara":
        # the SCARA stands on a riser at the right of the bench, clear of the
        # work zone where the tube is picked
        base = (0.215, 0.0, BENCH_TOP + 0.125)
    else:
        base = (ROBOT_BASE_X, float(rng.uniform(-0.05, 0.05)), BENCH_TOP)

    # ---- tube -----------------------------------------------------------
    tube_h = 0.035
    obj_src = (round(src_xy[0], 4), round(src_xy[1], 4),
               round(BENCH_TOP + tube_h, 4))
    obj_dst = (round(dst_xy[0], 4), round(dst_xy[1], 4),
               round(BENCH_TOP + tube_h, 4))
    grasp_dz = 0.016                      # pinch 12 mm below the tube top
    op = (obj_src[0], obj_src[1], round(BENCH_TOP + tube_h + grasp_dz, 4))
    op2 = (obj_dst[0], obj_dst[1], round(BENCH_TOP + tube_h + grasp_dz, 4))

    obj_xml = ('<body name="gripped_object" pos="' +
               " ".join(str(v) for v in obj_src) + '">' +
               '<freejoint name="obj_free"/>' +
               '<geom name="gripped_obj_g" type="cylinder" size="0.018 0.035"' +
               ' rgba="0.85 0.30 0.25 1" mass="0.03" friction="1.8 0.05 0.005" condim="4"' +
               ' contype="5" conaffinity="5" solimp="0.95 0.99 0.001" solref="0.01 1"/>' +
               '<geom name="gripped_cap_g" type="cylinder" size="0.0152 0.004"' +
               ' pos="0 0 0.035" rgba="0.92 0.92 0.90 1" mass="0.003"' +
               ' contype="5" conaffinity="5"/>' +
               '</body>')

    # ---- instruments ----------------------------------------------------
    parts = []
    main_info = None
    bg_info = []
    for k, (x, y, r, yaw, sc, aid) in enumerate(placed):
        z = LIB.grounded_z(aid, sc, BENCH_TOP)
        prefix = "main" if k == 0 else "bg" + str(k - 1)
        parts.append(LIB.body_xml(aid, prefix, (x, y, z), yaw, sc))
        rec = dict(id=aid, x=round(x, 4), y=round(y, 4), z=round(z, 4),
                   yaw=round(yaw, 4), scale=round(sc, 5))
        if k == 0:
            main_info = rec
        else:
            bg_info.append(rec)

    robot_xml, arm_joints, grip_joints = robotlib.robot_mjcf(robot_kind, base, palette)
    riser = ""
    if robot_kind == "arm_scara":
        # the SCARA is mounted on a riser: model it so it is not floating
        h = max(0.01, base[2] - BENCH_TOP)
        riser = ('<geom name="scara_riser" type="box" size="0.04 0.04 ' +
                 str(round(h / 2.0, 4)) + '" pos="' +
                 " ".join(str(round(float(v), 4)) for v in (base[0], base[1], BENCH_TOP + h / 2.0)) +
                 '" rgba="0.22 0.26 0.32 1" contype="1" conaffinity="1"/>')
    act = robotlib.robot_actuators(robot_kind)

    # ---- cameras --------------------------------------------------------
    main_scale = main_info["scale"]
    main_top = np.array([main_info["x"], main_info["y"],
                          main_info["z"] + LIB.dims(main_info["id"])[2] * main_scale])
    landmarks = [main_top,
                 np.array([obj_src[0], obj_src[1], obj_src[2]]),
                 np.array([obj_dst[0], obj_dst[1], obj_dst[2]]),
                 np.array([base[0], base[1], base[2] + 0.10])]
    cam = _camera_for(rng, landmarks)
    if cam is None:
        return None, None
    eye, camq, fovy, az, el, dist = cam

    # close-up wrist-like camera above the pick point, always looking at the tube
    ce = np.array(op, float) + np.array([0.055, -0.085, 0.30])
    cq = quat_lookat(ce, np.array(op, float))

    cam_pos = " ".join(str(round(float(v), 4)) for v in eye)
    cam_quat = " ".join(str(round(float(v), 5)) for v in camq)
    cpos = " ".join(str(round(float(v), 4)) for v in ce)
    cquat = " ".join(str(round(float(v), 5)) for v in cq)

    lines = [
        '<mujoco model="v3scene">',
        '  <compiler angle="radian" autolimits="true"/>',
        '  <option timestep="0.002" integrator="implicitfast" impratio="6" iterations="80" tolerance="1e-10" cone="elliptic"/>',
        '  <visual><global azimuth="0" elevation="-20" offwidth="' + str(W) + '" offheight="' + str(H) + '" />',
        '    <quality shadowsize="2048"/>',
        '    <headlight ambient="0.45 0.46 0.48" diffuse="0.40 0.40 0.42" specular="0.12 0.12 0.14"/>',
        '  </visual>',
        '  <asset/>',
        '  <worldbody>',
        '    <light name="key" pos="0.9 -0.9 1.9" dir="-0.4 0.4 -0.9" diffuse="0.85 0.85 0.88" specular="0.20 0.20 0.22" castshadow="true"/>',
        '    <light name="fill" pos="-1.4 1.1 1.7" dir="0.6 -0.4 -0.8" diffuse="0.42 0.43 0.46"/>',
        '    <light name="rim" pos="0.2 1.6 1.5" dir="-0.1 -0.8 -0.6" diffuse="0.30 0.31 0.34"/>',
        '    <geom name="floor" type="plane" size="4 4 0.1" pos="0 0 0" rgba="0.26 0.28 0.31 1" friction="1.2 0.1 0.01"/>',
        '    <geom name="backwall" type="plane" size="2 2 0.1" pos="0 1.4 0.8" euler="1.5708 0 0" rgba="0.34 0.36 0.39 1"/>',
        '    <geom name="table" type="box" size="0.42 0.30 0.014" pos="0 0 0.786" rgba="0.70 0.72 0.75 1" friction="1.5 0.1 0.01" solimp="0.98 0.999 0.0005" solref="0.004 1"/>',
        robot_xml,
        riser,
        NL.join(parts),
        obj_xml,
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
                name_zh=LIB.name_zh(asset_id),
                main_pos=[round(main_info["x"], 4), round(main_info["y"], 4), round(main_info["z"], 4)],
                main_yaw=round(main_info["yaw"], 4),
                main_scale=round(main_info["scale"], 5),
                bg=bg_info,
                op=list(op), op2=list(op2), obj_src=list(obj_src), obj_dst=list(obj_dst),
                obj_rest_z=round(BENCH_TOP + tube_h, 5),
                base=[round(float(v), 4) for v in base],
                arm_joints=arm_joints, grip_joints=grip_joints,
                camera=dict(pos=[round(float(v), 5) for v in eye],
                            quat=[round(float(v), 5) for v in camq],
                            fovy=round(fovy, 3), azimuth=round(az, 4),
                            elevation=round(el, 4), distance=round(dist, 4)))
    return mjcf, info
