#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a geometry cache for the 727 lab assets.

For every asset we need the TRUE local extents of its geoms (not the crude
bbox size stored in dataset.csv) so that:

  * the asset can be grounded exactly on the table surface (no sinking, no floating),
  * two instruments can be placed without interpenetrating,
  * the manipulator arm can be kept away from the instrument volume.

The cache is a JSON file: {asset_id: {min:[x,y,z], max:[x,y,z], n_geom:int}}
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path("/Users/max/codebase/rsi/lab_instruments_dataset")
OUT = ROOT / "geom_cache.json"

BODY_RE = re.compile(r'<body name="asset"[^>]*>(.*?)</body>', re.S)


def geom_extent(model):
    """Axis-aligned extent of every geom inside the 'asset' body."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "asset")
    lo = np.array([np.inf] * 3)
    hi = np.array([-np.inf] * 3)
    n = 0
    for i in range(model.ngeom):
        if model.geom_bodyid[i] != bid:
            continue
        n += 1
        # world-frame AABB of the geom (geoms have no children here)
        p = np.asarray(model.geom_pos[i], float)
        R = np.asarray(model.geom_quat[i], float)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, R)
        mat = mat.reshape(3, 3)
        t = int(model.geom_type[i])
        sz = np.asarray(model.geom_size[i], float)
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            half = sz
        elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            half = np.array([sz[0], sz[0], sz[1]])
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            half = np.array([sz[0]] * 3)
        elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            half = sz
        else:
            half = sz
        corners = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts = corners @ mat.T + p
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    if not np.all(np.isfinite(lo)):
        return None
    return lo, hi, n


def main():
    cache = {}
    for xml in sorted((ROOT / "assets").glob("*/asset.xml")):
        aid = xml.parent.name
        txt = xml.read_text(encoding="utf-8")
        # Render only the asset body inside a minimal world so the model is valid.
        inner = BODY_RE.search(txt)
        if not inner:
            print("skip (no asset body):", aid)
            continue
        doc = ('<mujoco><worldbody>' + inner.group(0) +
               '</worldbody></mujoco>')
        try:
            model = mujoco.MjModel.from_xml_string(doc)
        except Exception as ex:
            print("parse fail:", aid, ex)
            continue
        ext = geom_extent(model)
        if ext is None:
            continue
        lo, hi, n = ext
        cache[aid] = {
            "min": [round(float(v), 5) for v in lo],
            "max": [round(float(v), 5) for v in hi],
            "size": [round(float(v), 5) for v in (hi - lo)],
            "n_geom": int(n),
        }
    OUT.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    print("assets cached:", len(cache), "->", OUT)
    zs = [v["min"][2] for v in cache.values()]
    print("min-z range: %.4f .. %.4f" % (min(zs), max(zs)))


if __name__ == "__main__":
    main()
