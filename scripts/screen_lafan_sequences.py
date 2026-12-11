"""Screen LAFAN1 ground-motion sequences for genuine hand-and-knee crawling.

Input:  world-joint .npy files produced by Holosoma's extract_global_positions.py
        (shape [T, 22, 3], metres, LAFAN1 joint order).
Output: JSON report with per-sequence candidate segments, classified as
        crawl-like / roll / fall / stand-up, plus a coarse per-frame mask.

Usage:
    python scripts/screen_lafan_sequences.py \
        --input-dir /root/holosoma_sparse/src/holosoma_retargeting/holosoma_retargeting/demo_data/lafan \
        --output /root/elf3/logs/export/lafan_screen.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

# LAFAN1 BVH joint order (22 joints) as read by extract.py.
JOINTS = [
    "Hips", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
]
IDX = {name: i for i, name in enumerate(JOINTS)}


def _spans(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    spans = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                spans.append((start, i - 1))
            start = None
    if start is not None and len(mask) - start >= min_len:
        spans.append((start, len(mask) - 1))
    return spans


def analyse(name: str, pos: np.ndarray, fps: float = 30.0) -> dict:
    """pos: [T, 22, 3] world positions in metres."""
    t = len(pos)
    hips = pos[:, IDX["Hips"]]
    lhand = pos[:, IDX["LeftHand"]]
    rhand = pos[:, IDX["RightHand"]]
    lknee = pos[:, IDX["LeftLeg"]]
    rknee = pos[:, IDX["RightLeg"]]
    lfoot = pos[:, IDX["LeftFoot"]]
    rfoot = pos[:, IDX["RightFoot"]]
    lankle = pos[:, IDX["LeftFoot"]]
    rankle = pos[:, IDX["RightFoot"]]
    head = pos[:, IDX["Head"]]
    lshoulder = pos[:, IDX["LeftShoulder"]]
    rshoulder = pos[:, IDX["RightShoulder"]]
    spine2 = pos[:, IDX["Spine2"]]

    # Ground reference = lowest foot/toe over whole sequence (LAFAN root drifts in y).
    floor = float(np.min(np.concatenate([lfoot[:, 1], rfoot[:, 1]])))
    h = (pos[:, :, 1] - floor)  # height above floor for all joints

    torso = spine2 - hips
    torso_len = np.linalg.norm(torso, axis=1) + 1e-6
    # pitch: 0 = upright, 90 deg = horizontal torso
    pitch = np.degrees(np.arccos(np.clip(torso[:, 1] / torso_len, -1, 1)))
    # roll: left/right shoulder height difference relative to shoulder span
    span = np.linalg.norm(lshoulder - rshoulder, axis=1) + 1e-6
    roll = np.degrees(np.arctan2(np.abs(h[:, IDX["LeftShoulder"]] - h[:, IDX["RightShoulder"]]), span))

    # Feet must stay below the knees (rolling puts the feet in the air);
    # torso pitch must be in a horizontal band, not >120 deg (inverted).
    feet_down = (h[:, IDX["LeftFoot"]] < h[:, IDX["LeftLeg"]] + 0.06) | \
                (h[:, IDX["RightFoot"]] < h[:, IDX["RightLeg"]] + 0.06)
    hand_low = np.maximum(h[:, IDX["LeftHand"]], h[:, IDX["RightHand"]]) < 0.36
    knee_low = np.maximum(h[:, IDX["LeftLeg"]], h[:, IDX["RightLeg"]]) < 0.42
    body_low = (h[:, IDX["Hips"]] > 0.30) & (h[:, IDX["Hips"]] < 0.95)
    torso_flat = (pitch > 50) & (pitch < 110)
    upright_roll = roll < 35
    head_reasonable = (h[:, IDX["Head"]] > 0.20) & (h[:, IDX["Head"]] < 1.10)

    crawl = hand_low & knee_low & body_low & torso_flat & upright_roll & feet_down & head_reasonable
    roll_over = ((pitch > 110) | (roll > 45) | (~feet_down & (h[:, IDX["Hips"]] < 0.7)))
    low_body = (h[:, IDX["Hips"]] < 0.70) & ~crawl & ~roll_over

    min_frames = int(0.45 * fps)
    spans = {
        "crawl": _spans(crawl, min_frames),
        "roll": _spans(roll_over, min_frames),
        "low_other": _spans(low_body, min_frames),
    }

    def summarise(sp):
        out = []
        for a, b in sp:
            mid = slice(a, b + 1)
            out.append({
                "start": int(a), "end": int(b),
                "seconds": round((b - a + 1) / fps, 2),
                "hips_z_mean": round(float(np.mean(h[mid, IDX["Hips"]])), 3),
                "hand_z_mean": round(float(np.mean(np.minimum(h[mid, IDX["LeftHand"]], h[mid, IDX["RightHand"]]))), 3),
                "pitch_deg_mean": round(float(np.mean(pitch[mid])), 1),
                "roll_deg_mean": round(float(np.mean(roll[mid])), 1),
            })
        return sorted(out, key=lambda d: -d["seconds"])[:8]

    return {
        "name": name,
        "frames": int(t),
        "fps_assumed": fps,
        "floor_y": round(floor, 3),
        "hips_z_range": [round(float(np.min(h[:, IDX["Hips"]])), 3), round(float(np.max(h[:, IDX["Hips"]])), 3)],
        "pitch_range": [round(float(np.min(pitch)), 1), round(float(np.max(pitch)), 1)],
        "crawl_frame_ratio": round(float(np.mean(crawl)), 3),
        "segments": {k: summarise(v) for k, v in spans.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    files = sorted(Path(args.input_dir).glob("*.npy"))
    report = []
    for f in files:
        pos = np.load(f)
        if pos.ndim == 3 and pos.shape[1] == 22:
            report.append(analyse(f.stem, pos, args.fps))
        else:
            report.append({"name": f.stem, "error": f"unexpected shape {pos.shape}"})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in report:
        if "error" in r:
            print(r["name"], r["error"])
            continue
        crawl = r["segments"]["crawl"]
        print(f"{r['name']:24s} crawl_ratio={r['crawl_frame_ratio']:.3f} "
              f"best_crawl={crawl[0]['seconds'] if crawl else 0:.2f}s "
              f"best_roll={r['segments']['roll'][0]['seconds'] if r['segments']['roll'] else 0:.2f}s")
    print(f"report -> {args.output}")


if __name__ == "__main__":
    main()
