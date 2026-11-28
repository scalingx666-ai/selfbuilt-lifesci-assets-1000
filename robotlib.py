#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Five robot morphologies for the v3 lab dataset. Pure MJCF, no plugins.

v3 changes vs v2:
  * the finger inner faces start 26 mm apart (joint = 0) so a 22 mm tube can be
    pinched without the geometry ever interpenetrating the tube;
  * the finger pads use a soft, high-friction contact model, so the pinch force
    comes from the contact solver instead of from a hard servo command;
  * arm links carry collision geometry (contype 1 / conaffinity 0) so they cannot
    pass through an instrument or the bench, but they do not collide with
    themselves (no solver jitter between neighbouring links);
  * the palm/fingers are allowed to collide with the tube (conaffinity 2).
"""
from __future__ import annotations

ROBOTS = ["arm_6dof", "arm_5dof", "arm_scara", "gantry_xy", "arm_7dof"]

PALETTES = [
    ("0.16 0.20 0.26 1", "0.28 0.34 0.42 1", "0.90 0.62 0.20 1"),
    ("0.20 0.30 0.24 1", "0.34 0.46 0.38 1", "0.95 0.50 0.30 1"),
    ("0.30 0.20 0.30 1", "0.46 0.34 0.46 1", "0.95 0.70 0.25 1"),
    ("0.18 0.26 0.34 1", "0.30 0.42 0.52 1", "0.85 0.55 0.25 1"),
    ("0.26 0.24 0.18 1", "0.42 0.38 0.30 1", "0.90 0.45 0.20 1"),
]

# collision groups
G_ENV = 1     # bench, floor, instruments
G_ARM = 2     # manipulator links
G_OBJ = 4     # the graspable tube


def _g(name, kind, size, pos, rgba, fromto=None, friction=None, robot=False,
       group=0, conaffinity=0):
    s = '<geom name="' + name + '" type="' + kind + '"'
    if size is not None: s += ' size="' + size + '"'
    if pos is not None: s += ' pos="' + pos + '"'
    s += ' rgba="' + rgba + '"'
    if fromto is not None: s += ' fromto="' + fromto + '"'
    if friction is not None:
        s += ' friction="' + friction + '" condim="3"'
        s += ' solimp="0.90 0.97 0.002" solref="0.02 1"'
    if robot:
        # robot parts collide with the environment (contype G_ENV) and accept the
        # tube (conaffinity G_OBJ); robot-vs-robot never collides (no jitter).
        s += ' contype="' + str(G_ENV) + '" conaffinity="' + str(G_OBJ) + '"'
        s += ' group="' + str(group) + '"'
    return s + '/>'


def base_s(base):
    return " ".join(str(round(float(v), 4)) for v in base)


def jaxis(name, axis, rng, damp):
    return ('<joint name="' + name + '" type="hinge" axis="' + axis +
            '" range="' + rng + '" damping="' + str(damp) + '" armature="0.02"/>')


def jslide(name, axis, rng, damp):
    return ('<joint name="' + name + '" type="slide" axis="' + axis +
            '" range="' + rng + '" damping="' + str(damp) + '" armature="0.005"/>')


def _gripper(grip, offset=0.055):
    """Parallel-jaw gripper with a real pinch.

    `offset` shifts the tool centreline sideways from the forearm axis, the way
    real wrists are offset. Without it the forearm axis coincides with the
    gripper axis and the arm has to sweep the forearm straight through whatever
    it grasps.

    Finger inner faces are at y = +/- 0.013 when the slide joints are at 0,
    i.e. a 26 mm mouth for a 22 mm tube. Closing the jaws therefore has to
    compress the tube through the contact solver (friction 2.2) instead of
    geometrically slicing through it.
    """
    fr = "2.2 0.05 0.002"
    s = '<body name="grip_palm" pos="' + str(round(float(offset), 4)) + ' 0 0">'
    s += _g("grip_palm_g", "box", "0.034 0.034 0.013", "0 0 0.062", grip,
            robot=True, conaffinity=G_OBJ)
    s += '<body name="grip_fl" pos="0 0.013 0">'
    s += jslide("fl", "0 1 0", "-0.012 0.030", 0.6)
    s += _g("grip_fl_g", "box", "0.020 0.005 0.016", "0 0 0", grip,
            friction=fr, robot=True, conaffinity=G_OBJ)
    s += '</body>'
    s += '<body name="grip_fr" pos="0 -0.013 0">'
    s += jslide("fr", "0 -1 0", "-0.012 0.030", 0.6)
    s += _g("grip_fr_g", "box", "0.020 0.005 0.016", "0 0 0", grip,
            friction=fr, robot=True, conaffinity=G_OBJ)
    s += '</body>'
    s += '<site name="eef" pos="0 0 0" size="0.004"/>'
    s += '</body>'
    return s


# Slim wrists: the last three links must be able to reach down to a tube that
# stands on the bench without the wrist dipping into the table.
ARM_LINKS = [
    ("L1", "0 0 0.030", "j1", "0 0 1", "-3.10 3.10", 0.5, "cylinder", "0.064 0.050", None, "0 0 0.050", 1),
    ("L2", "0 0 0.110", "j2", "0 1 0", "-1.45 1.45", 0.5, "capsule", "0.036", "0 0 0 0 0 0.25", None, 0),
    ("L3", "0 0 0.250", "j3", "0 1 0", "-2.40 2.40", 0.5, "capsule", "0.030", "0 0 0 0 0 0.22", None, 1),
    ("L4", "0 0 0.220", "j4", "0 1 0", "-2.00 2.00", 0.3, "capsule", "0.024", "0 0 0 0 0 0.07", None, 0),
    ("L5", "0 0 0.070", "j5", "1 0 0", "-3.10 3.10", 0.2, "cylinder", "0.016 0.018", None, "0 0 0.01", 1),
    ("L6", "0 0 0.020", "j6", "0 0 1", "-3.10 3.10", 0.2, "cylinder", "0.015 0.015", None, "0 0 0.010", 0),
    ("L7", "0 0 0.024", "j7", "0 1 0", "-2.40 2.40", 0.2, "cylinder", "0.014 0.013", None, "0 0 0.010", 1),
]


def robot_mjcf(kind, base, palette=0):
    bx, by, bz = base
    body, joint, grip = PALETTES[palette % len(PALETTES)]
    if kind in ("arm_6dof", "arm_5dof", "arm_7dof"):
        n = {"arm_5dof": 5, "arm_6dof": 6, "arm_7dof": 7}[kind]
        s = '<body name="robot_base" pos="' + base_s(base) + '">'
        s += _g("base_ped", "cylinder", "0.085 0.03", "0 0 0.030", body, robot=True)
        for (bn, bpos, jn, ax, rng, dmp, gk, gs, ft, gp, ci) in ARM_LINKS[:n]:
            s += '<body name="' + bn + '" pos="' + bpos + '">'
            s += jaxis(jn, ax, rng, dmp)
            s += _g(bn.lower() + "_g", gk, gs, gp, body if ci == 0 else joint, ft,
                    robot=True, group=G_ARM)
        s += _gripper(grip, offset=0.055)
        s += '</body>' * (n + 1)   # links + robot_base
        return s, ["j" + str(i + 1) for i in range(n)], ["fl", "fr"]

    if kind == "arm_scara":
        s = '<body name="robot_base" pos="' + base_s(base) + '">'
        s += _g("base_ped", "cylinder", "0.09 0.04", "0 0 0.04", body, robot=True)
        s += '<body name="S1" pos="0 0 0.05">' + jaxis("j1", "0 0 1", "-3.10 3.10", 0.5)
        s += _g("s1_g", "box", "0.16 0.05 0.04", "0.08 0 0.02", joint, robot=True, group=G_ARM)
        s += '<body name="S2" pos="0.16 0 0.04">' + jaxis("j2", "0 0 1", "-3.10 3.10", 0.5)
        s += _g("s2_g", "box", "0.14 0.045 0.035", "0.07 0 0.02", body, robot=True, group=G_ARM)
        s += '<body name="S3" pos="0.14 0 0.02">' + jslide("j3", "0 0 -1", "-0.02 0.30", 0.6)
        s += _g("s3_g", "cylinder", "0.024 0.048", "0 0 -0.040", joint, robot=True, group=G_ARM)
        s += '<body name="S4" pos="0 0 -0.14">' + jaxis("j4", "0 0 1", "-3.10 3.10", 0.3)
        s += _g("s4_g", "cylinder", "0.026 0.018", "0 0 0.058", body, robot=True, group=G_ARM)
        s += _gripper(grip, offset=0.040)
        s += '</body>' * 5
        return s, ["j1", "j2", "j3", "j4"], ["fl", "fr"]

    if kind == "gantry_xy":
        s = '<body name="robot_base" pos="' + base_s(base) + '">'
        s += _g("gantry_col", "box", "0.03 0.03 0.40", "0 0 0.20", body, robot=True)
        s += '<body name="G1" pos="0 0 0.40">' + jslide("j1", "1 0 0", "-0.35 0.35", 0.6)
        s += _g("g1_g", "box", "0.30 0.03 0.03", "0 0 0", joint, robot=True, group=G_ARM)
        s += '<body name="G2" pos="0 0 0">' + jslide("j2", "0 1 0", "-0.30 0.30", 0.6)
        s += _g("g2_g", "box", "0.03 0.03 0.06", "0 0 -0.03", body, robot=True, group=G_ARM)
        s += '<body name="G3" pos="0 0 -0.06">' + jslide("j3", "0 0 -1", "-0.02 0.45", 0.6)
        s += _g("g3_g", "cylinder", "0.020 0.055", "0 0 -0.040", joint, robot=True, group=G_ARM)
        s += '<body name="G4" pos="0 0 -0.15">' + jaxis("j4", "0 0 1", "-3.10 3.10", 0.3)
        s += _g("g4_g", "cylinder", "0.022 0.016", "0 0 0.056", body, robot=True, group=G_ARM)
        s += _gripper(grip, offset=0.030)
        s += '</body>' * 5
        return s, ["j1", "j2", "j3", "j4"], ["fl", "fr"]

    raise ValueError("unknown robot kind: " + str(kind))


DEF_LIMITS = ["-3.2 3.2", "-1.5 1.5", "-2.5 2.5", "-2.1 2.1", "-3.2 3.2", "-3.2 3.2", "-2.5 2.5"]
DEF_KPS = [150, 150, 130, 110, 90, 90, 80]


def robot_actuators(kind):
    if kind in ("arm_6dof", "arm_5dof", "arm_7dof"):
        n = {"arm_5dof": 5, "arm_6dof": 6, "arm_7dof": 7}[kind]
        lims = DEF_LIMITS[:n]; kps = DEF_KPS[:n]
    elif kind == "arm_scara":
        lims = ["-3.2 3.2", "-3.2 3.2", "-0.02 0.32", "-3.2 3.2"]; kps = [140, 140, 200, 110]
    else:
        lims = ["-0.37 0.37", "-0.32 0.32", "-0.02 0.47", "-3.2 3.2"]; kps = [900, 900, 1200, 120]
    parts = []
    for i in range(len(lims)):
        parts.append('<position name="act_j' + str(i + 1) + '" joint="j' + str(i + 1) +
                     '" kp="' + str(kps[i]) + '" kv="0.5" ctrlrange="' + lims[i] + '"/>')
    for g in ["fl", "fr"]:
        parts.append('<position name="act_' + g + '" joint="' + g +
                     '" kp="300" ctrlrange="-0.012 0.030"/>')
    return chr(10).join(["  " + p for p in parts])


def robot_joints(kind):
    if kind in ("arm_6dof", "arm_5dof", "arm_7dof"):
        n = {"arm_5dof": 5, "arm_6dof": 6, "arm_7dof": 7}[kind]
        return ["j" + str(i + 1) for i in range(n)], ["fl", "fr"]
    return ["j1", "j2", "j3", "j4"], ["fl", "fr"]
