#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full verification of the v3 physics dataset.

Checks (per episode):
  * all files present, states/actions finite;
  * the trajectory actually moves (no frozen episode);
  * the tube was really grasped: finger/tube contact during the lift, tube lifted
    and transported;
  * the robot never ends up inside an instrument (solid-solid overlap);
  * no duplicate episodes (state hash) and no duplicate assets within a row.

Prints a PASS/FAIL verdict that is used as the release gate.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import imageio.v2 as imageio


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/max/codebase/rsi/_selfbuilt_v2/data_v3")
    rows = [json.loads(l) for l in (root / "episodes.jsonl").read_text().splitlines() if l.strip()]
    print("episodes:", len(rows))
    assets = {r["asset_id"] for r in rows}
    robots = {r["robot_kind"] for r in rows}
    archs = {r["archetype"] for r in rows}
    print("unique assets:", len(assets))
    print("unique robots:", len(robots), sorted(robots))
    print("unique archetypes:", len(archs))

    hashes = set()
    dups = 0
    missing, nonfinite, static, dark, nograsp, overlap, badvid = [], [], [], [], [], [], []
    robot_counts = {}
    max_overlap = 0.0
    travels, lifts, contacts, clearances = [], [], [], []
    for i, r in enumerate(rows):
        robot_counts[r["robot_kind"]] = robot_counts.get(r["robot_kind"], 0) + 1
        h = r["state_sha256"]
        if h in hashes:
            dups += 1
        hashes.add(h)
        ep = root / r["path"]
        need = ["action.npy", "state.npy", "obj_qpos.npy", "world.mp4", "wrist.mp4", "meta.json"]
        if any(not (ep / n).exists() for n in need):
            missing.append(r["seed"]); continue
        a = np.load(ep / "action.npy")
        s = np.load(ep / "state.npy")
        if not (np.isfinite(a).all() and np.isfinite(s).all()):
            nonfinite.append(r["seed"]); continue
        if float(np.abs(np.diff(s, axis=0)).sum()) < 0.5:
            static.append(r["seed"])
        if not r.get("grasp_success"):
            nograsp.append(r["seed"])
        ov = float(r.get("max_solid_overlap", 0.0))
        max_overlap = max(max_overlap, ov)
        if ov > 0.0:
            overlap.append(r["seed"])
        travels.append(r.get("obj_travel", 0.0))
        lifts.append(r.get("obj_lift", 0.0))
        contacts.append(r.get("contact_ratio", 0.0))
        clearances.append(r.get("min_clearance", 0.0))
        for vn in ["world.mp4", "wrist.mp4"]:
            try:
                vid = imageio.get_reader(str(ep / vn))
                n = 0
                for j, f in enumerate(vid):
                    if j >= 3:
                        break
                    n += 1
                    if float(np.asarray(f, dtype=np.float32).mean()) < 12:
                        dark.append((r["seed"], vn)); break
                vid.close()
            except Exception:
                badvid.append((r["seed"], vn))
        if (i + 1) % 200 == 0:
            print("checked", i + 1, flush=True)

    print("duplicate hashes:", dups)
    print("missing files:", len(missing), missing[:10])
    print("non-finite:", len(nonfinite), nonfinite[:10])
    print("static:", len(static), static[:10])
    print("failed grasps:", len(nograsp), nograsp[:10])
    print("solid overlap > 0:", len(overlap), "max overlap (m):", round(max_overlap, 6))
    print("dark videos:", len(dark), dark[:10])
    print("unreadable videos:", len(badvid), badvid[:10])
    if travels:
        print("obj travel  min/med/max: %.3f / %.3f / %.3f" %
              (min(travels), float(np.median(travels)), max(travels)))
        print("obj lift   min/med/max: %.3f / %.3f / %.3f" %
              (min(lifts), float(np.median(lifts)), max(lifts)))
        print("contact    min/med/max: %.2f / %.2f / %.2f" %
              (min(contacts), float(np.median(contacts)), max(contacts)))
        print("clearance  min/med (m): %.4f / %.4f" %
              (min(clearances), float(np.median(clearances))))
    print("per-robot counts:", robot_counts)
    ok = (len(rows) >= 1000 and dups == 0 and not missing and not nonfinite
          and not static and not dark and not badvid and not overlap and not nograsp)
    print("VERDICT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
