# SPDX-License-Identifier: MIT
"""Locate a local clip in a candidate source using sampled image similarity."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


FPS = 4
SIDE = 48
MAX_SECONDS = 600
CROPS = (48, 42, 36, 30, 24)
SPEEDS = (1.0, *[step / 20 for step in range(10, 41) if step != 20])


def frames(path):
    if not path.is_file():
        raise ValueError(f"Not a local file: {path}")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-i", str(path.resolve()), "-an", "-vf", f"fps={FPS},scale={SIDE}:{SIDE},format=gray",
         "-frames:v", str(MAX_SECONDS * FPS + 1), "-f", "rawvideo", "-threads", "1", "pipe:1"],
        capture_output=True, timeout=120,
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "FFmpeg decoding failed")
    output = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, SIDE, SIDE)
    if len(output) > MAX_SECONDS * FPS:
        raise ValueError(f"Video exceeds the {MAX_SECONDS}-second limit")
    if len(output) < 3 * FPS:
        raise ValueError("Each video needs at least three seconds of sampled footage")
    return output


def signatures(video, width):
    edge = (SIDE - width) / 2
    # Compare the interior to reduce the influence of captions and border overlays.
    rows = np.linspace(edge + width * 0.15, edge + width * 0.70, 12).astype(int)
    cols = np.linspace(edge + width * 0.10, edge + width * 0.89, 16).astype(int)
    values = video[:, rows[:, None], cols].reshape(len(video), -1).astype(np.float32)
    values -= values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1)


def locate(source, clip, *, search_speed=False):
    query = signatures(clip, SIDE)
    speeds = SPEEDS if search_speed else (1.0,)
    spans = {speed: max(1, round(len(clip) * speed)) for speed in speeds}
    scores_by_speed = {
        speed: np.full(len(source) - span + 1, -1.0)
        for speed, span in spans.items() if span <= len(source)
    }
    if not scores_by_speed:
        raise ValueError("The clip does not fit in the source at the speeds being searched")
    if np.mean(np.linalg.norm(np.diff(query, axis=0), axis=1)) < 0.06:
        return {"status": "inconclusive", "reason": "insufficient_visual_change"}
    # Evenly sample up to 64 query frames, including both ends of the clip.
    indices = np.unique(np.linspace(0, len(clip) - 1, min(len(clip), 64)).astype(int))
    for width in CROPS:
        candidate = signatures(source, width)
        similarities = query[indices] @ candidate.T
        for speed, scores in scores_by_speed.items():
            steps = np.minimum(np.rint(indices * speed).astype(int), spans[speed] - 1)
            aligned = similarities[np.arange(len(indices))[:, None], steps[:, None] + np.arange(len(scores))]
            # Discount alignments where only a small subset of frames match.
            alignment = 0.75 * aligned.mean(axis=0) + 0.25 * np.quantile(aligned, 0.2, axis=0)
            np.maximum(scores, alignment, out=scores)

    speed = max(scores_by_speed, key=lambda rate: scores_by_speed[rate].max())
    scores = scores_by_speed[speed]
    best = int(scores.argmax())
    score = float(scores[best])
    alternatives = [
        float(elsewhere.max())
        for scores in scores_by_speed.values()
        if (elsewhere := scores[np.abs(np.arange(len(scores)) - best) >= FPS]).size
    ]
    gap = score - max(alternatives) if alternatives else None
    report = {"similarity": round(score, 4), "alternative_gap": round(gap, 4) if gap is not None else None}
    if score < 0.68:
        return {**report, "status": "inconclusive", "reason": "weak_similarity"}
    if gap is not None and gap < 0.05:
        return {**report, "status": "inconclusive", "reason": "multiple_similar_segments"}
    return {
        **report, "status": "candidate_match",
        "start_seconds": best / FPS,
        "end_seconds": (best + spans[speed]) / FPS,
        "estimated_playback_speed": speed,
        "context_start_seconds": max(0, best / FPS - 5),
        "context_end_seconds": min(len(source) / FPS, (best + spans[speed]) / FPS + 5),
        "sampling_interval_seconds": 1 / FPS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--search-speed", action="store_true", help="also search 0.50× to 2.00× playback")
    args = parser.parse_args()
    try:
        result = locate(frames(args.source), frames(args.clip), search_speed=args.search_speed)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "candidate_match" else 1


if __name__ == "__main__":
    sys.exit(main())
