#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Load 727 procedural lab assets and embed them (with uniform scaling) into composite scenes."""
from __future__ import annotations
import csv, re
from pathlib import Path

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
        self.cache = {}

    def ids(self):
        return list(self.by_id)

    def dims(self, asset_id):
        r = self.by_id[asset_id]
        return float(r["bbox_x"]), float(r["bbox_y"]), float(r["bbox_z"])

    def archetype(self, asset_id):
        return self.by_id[asset_id]["archetype"]

    def name_en(self, asset_id):
        return self.by_id[asset_id]["name_en"]

    def name_zh(self, asset_id):
        return self.by_id[asset_id]["name_zh"]

    def body_xml(self, asset_id, prefix, pos=(0, 0, 0), yaw=0.0, scale=1.0):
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
            return tag

        inner = GEOM_RE.sub(scale_geom, inner)
        inner = NAME_RE.sub(lambda mm: 'name="' + prefix + "_" + mm.group(1) + '"', inner)
        euler = ' euler="0 0 ' + str(round(yaw, 5)) + '"' if yaw else ""
        pstr = " ".join(str(round(float(v), 4)) for v in pos)
        return '<body name="' + prefix + '_body" pos="' + pstr + '"' + euler + ">" + inner + "</body>"

LIB = AssetLib()
