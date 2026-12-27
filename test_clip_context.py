# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from clip_context import FPS, locate, montage


def synthetic_frames(seed):
    tiles = np.random.default_rng(seed).integers(0, 256, (12, 12, 12), dtype=np.uint8)
    return tiles.repeat(8, axis=1).repeat(8, axis=2).repeat(FPS, axis=0)


def ffmpeg(*arguments, input_bytes=None):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *map(str, arguments)],
        input=input_bytes, check=True, capture_output=True, timeout=30,
    )


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for integration checks")
class ClipTests(unittest.TestCase):
    def test_edited_clip_and_unrelated_video(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mkv"
            clip = Path(directory) / "clip.mp4"
            unrelated = Path(directory) / "unrelated.mkv"
            for path, seed in ((source, 42), (unrelated, 77)):
                ffmpeg("-f", "rawvideo", "-pixel_format", "gray", "-video_size", "96x96",
                       "-framerate", FPS, "-i", "pipe:0", "-c:v", "ffv1", path,
                       input_bytes=synthetic_frames(seed).tobytes())
            ffmpeg("-ss", 4, "-i", source, "-t", 5, "-vf",
                   "crop=72:72,scale=96:96,drawbox=y=72:w=96:h=20:color=white:t=fill",
                   "-c:v", "mpeg4", "-q:v", 9, clip)
            for video, code in ((clip, 0), (unrelated, 1)):
                run = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).with_name("clip_context.py")),
                     str(source), str(video)], capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(run.returncode, code, run.stdout + run.stderr)
                result = json.loads(run.stdout)
                if code == 0:
                    self.assertAlmostEqual(result["start_seconds"], 4.0, delta=0.25)
                    self.assertAlmostEqual(result["end_seconds"], 9.0, delta=0.25)
                else:
                    self.assertEqual(result["status"], "inconclusive")


class AmbiguityTests(unittest.TestCase):
    def test_repeat_and_static_footage_are_inconclusive(self):
        clip = synthetic_frames(42)[:16, ::2, ::2]
        repeated = np.concatenate([clip, clip])
        self.assertEqual(locate(repeated, clip)["reason"], "multiple_similar_segments")
        blank = np.zeros((16, 48, 48), dtype=np.uint8)
        self.assertEqual(locate(blank, blank)["reason"], "insufficient_visual_change")

    def test_speed_search_recovers_faster_and_slower_clips(self):
        source = np.random.default_rng(11).integers(0, 256, (100, 48, 48), dtype=np.uint8)
        for expected_speed in (0.75, 1.25, 1.70):
            with self.subTest(speed=expected_speed):
                indices = 28 + np.rint(np.arange(20) * expected_speed).astype(int)
                result = locate(source, source[indices], search_speed=True)
                self.assertEqual(result["status"], "candidate_match")
                self.assertEqual(result["start_seconds"], 7)
                self.assertAlmostEqual(result["estimated_playback_speed"], expected_speed, delta=0.05)
                self.assertAlmostEqual(result["end_seconds"], 7 + 5 * expected_speed, delta=0.25)

    def test_speed_search_rejects_repeated_segments(self):
        clip = synthetic_frames(42)[:16, ::2, ::2]
        result = locate(np.concatenate([clip, clip]), clip, search_speed=True)
        self.assertEqual(result["reason"], "multiple_similar_segments")


class MontageTests(unittest.TestCase):
    def setUp(self):
        self.source = np.random.default_rng(12).integers(0, 256, (120, 48, 48), dtype=np.uint8)

    def test_reordered_and_missing_source_intervals(self):
        clip = np.concatenate([self.source[48:64], self.source[16:32], self.source[96:112]])
        result = montage(self.source, clip)
        self.assertEqual(result["status"], "candidate_match")
        self.assertEqual([row["start_seconds"] for row in result["windows"]], [12, 4, 24])
        self.assertEqual([row["kind"] for row in result["transitions"]], ["backward_jump", "forward_gap"])
        self.assertEqual([row["source_delta_seconds"] for row in result["transitions"]], [-12, 16])

    def test_unknown_windows_do_not_create_transitions(self):
        unknown = np.zeros_like(self.source[:16])
        clip = np.concatenate([self.source[48:64], unknown, self.source[16:32], self.source[:2]])
        result = montage(self.source, clip)
        self.assertEqual(result["status"], "partial_match")
        self.assertEqual(result["matched_clip_fraction"], 0.64)
        self.assertEqual(result["transitions"], [])
        self.assertEqual(result["windows"][-1]["reason"], "window_too_short")

    def test_contiguous_source_remains_contiguous(self):
        result = montage(self.source, self.source[32:64])
        self.assertEqual(result["transitions"][0]["kind"], "contiguous")

    def test_cross_source_montage_marks_switch_without_time_delta(self):
        other = np.random.default_rng(33).integers(0, 256, (120, 48, 48), dtype=np.uint8)
        clip = np.concatenate((self.source[48:64], other[16:32], self.source[0:16]))
        result = montage(self.source, clip, references=[other])
        self.assertEqual(result["status"], "candidate_match")
        self.assertEqual([row["source_id"] for row in result["windows"]], [1, 2, 1])
        self.assertEqual([row["start_seconds"] for row in result["windows"]], [12, 4, 0])
        for transition in result["transitions"]:
            self.assertEqual(transition["kind"], "source_switch")
            self.assertIsNone(transition["source_delta_seconds"])

    def test_identical_candidate_sources_are_inconclusive(self):
        result = montage(self.source, self.source[:16], references=[self.source.copy()])
        self.assertEqual(result["status"], "inconclusive")
        window = result["windows"][0]
        self.assertEqual(window["reason"], "multiple_similar_sources")
        self.assertEqual([row["source_id"] for row in window["source_candidates"]], [1, 2])
        self.assertNotIn("source_id", window)


if __name__ == "__main__":
    unittest.main()
