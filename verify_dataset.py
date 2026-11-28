#!/usr/bin/env python3
"""Full verification of the v2 dataset."""
from __future__ import annotations
import json, hashlib, sys
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/max/codebase/rsi/_selfbuilt_v2/data")
    rows = [json.loads(l) for l in (root / "episodes.jsonl").read_text().splitlines() if l.strip()]
    print("episodes:", len(rows))
    assets = {r["asset_id"] for r in rows}
    robots = {r["robot_kind"] for r in rows}
    archs = {r["archetype"] for r in rows}
    print("unique assets:", len(assets))
    print("unique robots:", len(robots), sorted(robots))
    print("unique archetypes:", len(archs))
    hashes = set(); dups = 0
    missing = []; nonfinite = []; static = []; badvid = []
    robot_counts = {}; archetype_counts = {}
    for i, r in enumerate(rows):
        robot_counts[r["robot_kind"]] = robot_counts.get(r["robot_kind"], 0) + 1
        archetype_counts[r["archetype"]] = archetype_counts.get(r["archetype"], 0) + 1
        h = r["state_sha256"]
        if h in hashes: dups += 1
        hashes.add(h)
        ep = root / r["path"]
        if not (ep / "traj.npy").exists() or not (ep / "world.mp4").exists() or not (ep / "wrist.mp4").exists():
            missing.append(r["seed"]); continue
        a = np.load(ep / "traj.npy")
        if not np.isfinite(a).all(): nonfinite.append(r["seed"])
        if float(np.abs(np.diff(a, axis=0)).sum()) < 0.1: static.append(r["seed"])
        for vn in ["world.mp4", "wrist.mp4"]:
            vid = imageio.get_reader(str(ep / vn))
            for j, f in enumerate(vid):
                if j >= 3: break
                if float(np.asarray(f, dtype=np.float32).mean()) < 12:
                    badvid.append((r["seed"], vn)); break
        if (i + 1) % 200 == 0:
            print("checked", i + 1, flush=True)
    print("duplicate hashes:", dups)
    print("missing files:", len(missing), missing[:10])
    print("non-finite:", len(nonfinite), nonfinite[:10])
    print("static:", len(static), static[:10])
    print("dark videos:", len(badvid), badvid[:10])
    print("per-robot counts:", robot_counts)
    print("top archetypes:", sorted(archetype_counts.items(), key=lambda x: -x[1])[:12])
    ok = (len(rows) == 1000 and dups == 0 and not missing and not nonfinite and not static and not badvid)
    print("VERDICT:", "PASS" if ok else "FAIL")

if __name__ == "__main__":
    main()
