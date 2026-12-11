"""Render LAFAN1 world-joint npy as a stick-figure GIF (side + front view).

Usage:
    python scripts/preview_lafan_skeleton.py --input <file.npy> --output <file.gif> \
        --start 1600 --end 3400 --fps-source 30 --fps-gif 15
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

JOINTS = [
    "Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
]
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (12, 13),
    (11, 14), (14, 15), (15, 16), (16, 17),
    (11, 18), (18, 19), (19, 20), (20, 21),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--fps-source", type=float, default=30.0)
    ap.add_argument("--fps-gif", type=int, default=15)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    args = ap.parse_args()

    pos = np.load(args.input)
    end = len(pos) if args.end < 0 else min(args.end, len(pos))
    pos = pos[args.start:end]
    step = max(1, int(round(args.fps_source / args.fps_gif)))
    max_frames = int(args.max_seconds * args.fps_gif)
    pos = pos[::step][:max_frames]

    # Camera follows the hips so a low crawling pose fills the frame.
    W, H = 320, 320

    frames = []
    for p in pos:
        img = Image.new("RGB", (W, H), (245, 245, 245))
        d = ImageDraw.Draw(img)
        hip = p[0]
        for view in (0, 1):
            ox = 14 + view * 306
            # side: horizontal = z, front: horizontal = x
            haxis = 2 if view == 0 else 0
            def xy(j):
                u = 0.5 + (p[j, haxis] - hip[haxis]) / 2.0
                v = (p[j, 1] - (hip[1] - 0.55)) / 1.4
                return (ox + int(np.clip(u, 0, 1) * 290), H - 12 - int(np.clip(v, 0, 1) * 290))
            for a, b in BONES:
                d.line([xy(a), xy(b)], fill=(30, 90, 160), width=2)
            for j in range(len(JOINTS)):
                x, y = xy(j)
                color = (210, 50, 50) if j in (17, 21) else ((40, 160, 80) if j in (2, 6) else (20, 20, 20))
                r = 3 if j in (0, 17, 21, 2, 6) else 2
                d.ellipse((x - r, y - r, x + r, y + r), fill=color)
        d.text((16, 8), Path(args.input).stem, fill=(80, 80, 80))
        frames.append(img)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps_gif), loop=0)
    print(f"saved {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
