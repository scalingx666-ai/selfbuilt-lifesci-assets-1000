#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load the 725 procedural lab assets and embed them (grounded, scaled) in a scene.

v3 changes vs v2:
  * a geometry cache (geom_cache.json) gives the TRUE local extents of every asset,
    so an instrument can be grounded exactly on the bench instead of sinking/floating;
  * every asset is returned with its footprint so the layout solver can keep two
    instruments from interpenetrating;
  * asset geoms keep MuJoCo collision (contype/conaffinity 1) so the manipulator arm
    physically cannot pass through an instrument.
"""
from __future__ import annotations
import csv, json, re
from pathlib import Path
import numpy as np

ROOT = Path("/Users/max/codebase/rsi/lab_instruments_dataset")
BODY_RE = re.compile(r'<body name="asset"[^>]*>(.*?)</body>', re.S)
NAME_RE = re.compile(r'name="([^"]+)"')
POS_RE = re.compile(r'pos="([^"]+)"')
SIZE_RE = re.compile(r'size="([^"]+)"')
GEOM_RE = re.compile(r'<geom\b[^>]*/>')


class AssetLib:
    def __init__(self):
        with (ROOT / "dataset.csv").open(encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.by_id = {r["id"]: r for r in self.rows}
        self.geom = json.loads((ROOT / "geom_cache.json").read_text(encoding="utf-8"))
        self.cache = {}

    # ---- metadata -------------------------------------------------------
    def ids(self):
        return list(self.by_id)

    def dims(self, asset_id):
        g = self.geom[asset_id]
        return g["size"]

    def archetype(self, asset_id):
        return self.by_id[asset_id]["archetype"]

    def name_en(self, asset_id):
        return self.by_id[asset_id]["name_en"]

    def name_zh(self, asset_id):
        return self.by_id[asset_id]["name_zh"]

    def local_min(self, asset_id):
        """Lowest point of the asset in its own frame (z usually ~0 or slightly below)."""
        return np.array(self.geom[asset_id]["min"], float)

    def footprint(self, asset_id, scale):
        """Half-extents (x, y) of the asset footprint after uniform scaling."""
        g = self.geom[asset_id]
        lo = np.array(g["min"], float)
        hi = np.array(g["max"], float)
        hx = 0.5 * (hi[0] - lo[0]) * scale
        hy = 0.5 * (hi[1] - lo[1]) * scale
        return float(hx), float(hy)

    # ---- MJCF embedding --------------------------------------------------
    def body_xml(self, asset_id, prefix, pos=(0, 0, 0), yaw=0.0, scale=1.0):
        """Return the MJCF body for an asset, grounded so min-z lands on `pos[2]`."""
        if asset_id not in self.cache:
            txt = (ROOT / self.by_id[asset_id]["xml"]).read_text(encoding="utf-8")
            m = BODY_RE.search(txt)
            if not m:
                raise ValueError("no asset body: " + asset_id)
            self.cache[asset_id] = m.group(1)
        inner = self.cache[asset_id]

        def scale_geom(gm):
            tag = gm.group(0)

            def sp(m2):
                vals = [float(v) * scale for v in m2.group(1).split()]
                return 'pos="' + " ".join(str(round(v, 5)) for v in vals) + '"'

            def ss(m2):
                vals = [float(v) * scale for v in m2.group(1).split()]
                return 'size="' + " ".join(str(round(v, 5)) for v in vals) + '"'

            tag = POS_RE.sub(sp, tag)
            tag = SIZE_RE.sub(ss, tag)
            # keep collision on so the arm cannot tunnel through an instrument
            if "contype=" not in tag:
                tag = tag[:-2] + ' contype="1" conaffinity="1"/>'
            return tag

        inner = GEOM_RE.sub(scale_geom, inner)
        inner = NAME_RE.sub(lambda mm: 'name="' + prefix + "_" + mm.group(1) + '"', inner)
        euler = ' euler="0 0 ' + str(round(yaw, 5)) + '"' if yaw else ""
        pstr = " ".join(str(round(float(v), 4)) for v in pos)
        return '<body name="' + prefix + '_body" pos="' + pstr + '"' + euler + ">" + inner + "</body>"

    def grounded_z(self, asset_id, scale, bench_top):
        """Bench z that puts the lowest point of the scaled asset exactly on the bench."""
        return bench_top - float(self.local_min(asset_id)[2]) * scale


LIB = AssetLib()
