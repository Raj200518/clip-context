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
MAX_REFERENCES = 8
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


def match_window(sources, chunk, search_speed):
    shortest = round(len(chunk) * (min(SPEEDS) if search_speed else 1))
    candidates = []
    for source_id, source in enumerate(sources, 1):
        if shortest <= len(source):
            match = locate(source, chunk, search_speed=search_speed)
            candidates.append({"source_id": source_id, **match})
    if not candidates:
        return {"status": "inconclusive", "reason": "window_longer_than_source"}
    candidates.sort(key=lambda match: match.get("similarity", -1), reverse=True)
    best = candidates[0]
    if best.get("similarity", 0) >= 0.68 and len(candidates) > 1:
        rival = candidates[1]
        gap = best["similarity"] - rival.get("similarity", -1)
        if gap < 0.05:
            return {
                "status": "inconclusive",
                "reason": "multiple_similar_sources",
                "source_candidates": candidates[:2],
            }
        return {**best, "cross_source_gap": round(gap, 4)}
    return best


def montage(source, clip, *, window_seconds=4, search_speed=False, references=()):
    """Map fixed-duration clip windows back to independently matched source intervals."""
    width = window_seconds * FPS
    windows = []
    transitions = []
    matched_samples = 0
    sources = (source, *references)
    for start in range(0, len(clip), width):
        end = min(start + width, len(clip))
        chunk = clip[start:end]
        if len(chunk) < 3 * FPS:
            result = {"status": "inconclusive", "reason": "window_too_short"}
        else:
            result = match_window(sources, chunk, search_speed)
        result = {**result, "clip_start_seconds": start / FPS, "clip_end_seconds": end / FPS}
        if result["status"] == "candidate_match":
            matched_samples += len(chunk)
            if windows and windows[-1]["status"] == "candidate_match":
                previous = windows[-1]
                same_source = previous["source_id"] == result["source_id"]
                delta = result["start_seconds"] - previous["end_seconds"] if same_source else None
                if not same_source:
                    kind = "source_switch"
                elif result["start_seconds"] < previous["start_seconds"] - 1 / FPS:
                    kind = "backward_jump"
                elif delta < -1 / FPS:
                    kind = "source_overlap"
                elif delta > 1 / FPS:
                    kind = "forward_gap"
                else:
                    kind = "contiguous"
                transitions.append({
                    "kind": kind,
                    "clip_boundary_seconds": start / FPS,
                    "source_delta_seconds": round(delta, 3) if delta is not None else None,
                    "previous_source_id": previous["source_id"],
                    "next_source_id": result["source_id"],
                    "previous_source_end_seconds": previous["end_seconds"],
                    "next_source_start_seconds": result["start_seconds"],
                })
        windows.append(result)

    status = "inconclusive"
    if matched_samples:
        status = "candidate_match" if matched_samples == len(clip) else "partial_match"
    return {
        "mode": "montage",
        "status": status,
        "window_seconds": window_seconds,
        "matched_clip_fraction": round(matched_samples / len(clip), 4),
        "windows": windows,
        "transitions": transitions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--search-speed", action="store_true", help="also search 0.50× to 2.00× playback")
    parser.add_argument("--montage", action="store_true", help="audit separate windows of an edited clip")
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="add a candidate source in montage mode (repeatable)")
    parser.add_argument("--window-seconds", type=int, choices=range(3, 13), default=4,
                        metavar="3–12", help="montage window length (default: 4)")
    args = parser.parse_args()
    if args.reference and not args.montage:
        parser.error("--reference requires --montage")
    if len(args.reference) >= MAX_REFERENCES:
        parser.error(f"at most {MAX_REFERENCES} total source files are supported")
    try:
        source, clip = frames(args.source), frames(args.clip)
        if args.montage:
            extra = [frames(path) for path in args.reference]
            result = montage(source, clip, window_seconds=args.window_seconds,
                             search_speed=args.search_speed, references=extra)
            result["sources"] = [
                {"id": index, "filename": path.name}
                for index, path in enumerate((args.source, *args.reference), 1)
            ]
        else:
            result = locate(source, clip, search_speed=args.search_speed)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"candidate_match", "partial_match"} else 1


if __name__ == "__main__":
    sys.exit(main())
