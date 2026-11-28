#!/usr/bin/env python3
"""Merge parallel generation parts into one dataset directory."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path

src = Path(sys.argv[1]); dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
rows, seen_seed, seen_hash = [], set(), set()
for part in sorted(src.glob("part*")):
    mf = part / "episodes.jsonl"
    if not mf.exists():
        continue
    for line in mf.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["seed"] in seen_seed or r["state_sha256"] in seen_hash:
            continue
        seen_seed.add(r["seed"]); seen_hash.add(r["state_sha256"])
        rows.append(r)
        d = part / r["path"]
        if d.exists() and not (dst / r["path"]).exists():
            shutil.move(str(d), str(dst / r["path"]))
rows.sort(key=lambda r: r["seed"])
with (dst / "episodes.jsonl").open("w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("merged episodes:", len(rows))
