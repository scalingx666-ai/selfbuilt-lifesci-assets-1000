#!/usr/bin/env python3
"""Export hybrid episodes to LeRobot v3. action=servo command, state=physics qpos."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np
import av
from lerobot.datasets.lerobot_dataset import LeRobotDataset

os.environ.setdefault("MUJOCO_GL", "cgl")
ACT_DIM = 9

def feat(dim):
    return dict(dtype="float32", shape=(dim,), names=["dim_" + str(i) for i in range(dim)])

FEATURES = {
    "observation.state": feat(ACT_DIM),
    "action": feat(ACT_DIM),
    "observation.images.world": dict(dtype="video", shape=(224, 224, 3),
        names=["height", "width", "channels"],
        info={"video.height": 224, "video.width": 224, "video.codec": "h264",
              "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
              "video.fps": 20, "video.channels": 3}),
    "observation.images.wrist": dict(dtype="video", shape=(224, 224, 3),
        names=["height", "width", "channels"],
        info={"video.height": 224, "video.width": 224, "video.codec": "h264",
              "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
              "video.fps": 20, "video.channels": 3}),
}

def video_frames(path):
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/Users/max/codebase/rsi/_selfbuilt_v2/data_hybrid")
    ap.add_argument("--output-dir", default="/Users/max/codebase/rsi/_selfbuilt_v2/lerobot_hybrid_1000")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--checkpoint-every", type=int, default=200)
    a = ap.parse_args()
    raw = Path(a.raw_dir); out = Path(a.output_dir)
    rows = [json.loads(l) for l in (raw / "episodes.jsonl").read_text().splitlines() if l.strip()]
    print("source episodes:", len(rows), flush=True)
    if (out / "meta/info.json").exists():
        ds = LeRobotDataset(out.name, root=out, video_backend="pyav")
    else:
        ds = LeRobotDataset.create(repo_id=out.name, root=out, fps=20,
            features=FEATURES, robot_type="hybrid_lab_multirobot",
            use_videos=True, vcodec="h264", video_backend="pyav",
            encoder_threads=1, streaming_encoding=True)
    done = int(getattr(ds.meta, "total_episodes", 0) or 0)
    print("resume from", done, flush=True)
    for i, r in enumerate(rows[:a.limit]):
        if i < done: continue
        ep = raw / r["path"]
        act = np.load(ep / "action.npy").astype(np.float32)
        sta = np.load(ep / "state.npy").astype(np.float32)
        wf = list(video_frames(ep / "world.mp4"))
        wst = list(video_frames(ep / "wrist.mp4"))
        n = min(len(act), len(sta), len(wf), len(wst))
        for t in range(n):
            ds.add_frame({"observation.state": sta[t], "action": act[t],
                          "observation.images.world": wf[t],
                          "observation.images.wrist": wst[t],
                          "task": r["name_en"]})
        ds.save_episode()
        if (i + 1) % a.checkpoint_every == 0:
            print("checkpoint", i + 1, flush=True)
    ds.finalize()
    print("DONE episodes", ds.meta.total_episodes, "frames", ds.meta.total_frames, flush=True)

if __name__ == "__main__":
    main()