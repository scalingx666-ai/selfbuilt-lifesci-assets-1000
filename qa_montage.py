#!/usr/bin/env python3
"""Build QA contact sheets so the frames can be inspected by eye.

Usage: python qa_montage.py <data_dir> <out.png> [--n 12] [--cols 3]
Each row = one episode, columns = frames spread over the episode.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np


def frames(video: Path, idxs, size=224):
    tmp = video.with_suffix(".qa")
    out = []
    for i in idxs:
        png = Path(str(tmp) + f"_{i}.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
                        "-vf", f"select='eq(n\\,{i})',scale={size}:{size}",
                        "-frames:v", "1", str(png)], check=True)
        out.append(png)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--cam", default="world")
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.data)
    rows = [json.loads(l) for l in (root / "episodes.jsonl").read_text().splitlines() if l.strip()]
    rows = rows[a.start:a.start + a.n]
    tiles = []
    for r in rows:
        ep = root / r["path"]
        n = r["video_frames"]
        idxs = [int(n * f) for f in np.linspace(0.15, 0.95, a.cols)]
        tiles.append(frames(ep / f"{a.cam}.mp4", idxs))
    # compose with PIL
    from PIL import Image, ImageDraw
    W = 224 * a.cols
    H = 224 * len(tiles)
    sheet = Image.new("RGB", (W, H), (16, 16, 18))
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(tiles):
        for c, png in enumerate(row):
            im = Image.open(png).convert("RGB")
            sheet.paste(im, (c * 224, r * 224))
        draw.text((4, r * 224 + 4), f"ep {r}", fill=(255, 255, 0))
    sheet.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
