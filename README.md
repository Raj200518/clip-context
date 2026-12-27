# Clip Context

Find where a social media clip may have been cut from a video you already have. Clip Context compares two local files and reports a candidate timestamp and a five-second context window on each side when available.

```bash
python -m pip install -r requirements.txt
python clip_context.py original.mp4 repost.mp4
python clip_context.py original.mp4 repost.mp4 --search-speed
python clip_context.py original.mp4 montage.mp4 --montage --window-seconds 4
python clip_context.py original-a.mp4 montage.mp4 --montage --reference original-b.mp4
```

Requires Python 3.10+ and FFmpeg on the PATH. Each file must contain at least three seconds of video and be at most ten minutes long. The tool makes no network requests and processes video frames without audio.

The JSON report is shareable without sending either video. A candidate match includes the start and end times, context window, visual similarity score, and gap from the best alignment at least one second away. Exit codes are 0 for candidate match, 1 for inconclusive, and 2 for a decoding or input error.

Use `--search-speed` when a repost appears sped up or slowed down. This searches constant playback rates from 0.50× to 2.00× in steps of 0.05× and reports the best tested rate as `estimated_playback_speed`. Timestamps refer to the candidate source. This mode takes longer and estimates a single rate for the entire clip. The default compares at 1.00×.

## Audit a montage

`--montage` maps each non-overlapping clip window independently. For example, windows at clip times 0–4, 4–8 and 8–12 seconds might map to source start times 12, 4 and 24 seconds. The transition report would show a backward jump, followed by a forward gap. A contiguous sequence is reported as contiguous. The report also gives the matched fraction and keeps inconclusive windows in the timeline.

Transitions are compared only across adjacent matched windows. A cut inside a window may cause the window to be inconclusive, and reporting a transition at a window boundary does not localize an edit to that exact frame. Try a different window length to inspect a missed boundary. Combining `--montage` with `--search-speed` allows a different constant rate per window. Montage mode exits 0 if at least one window matches.

Repeat `--reference` to search up to eight candidate source files in total. Each matched window carries a source ID and timestamps local to that file. A `source_switch` marks a transition between files without subtracting timestamps across unrelated timelines. If the two best source scores are within 0.05 above the match threshold, the window stays inconclusive and lists both candidates. Source IDs identify the supplied files, without attributing authorship or priority to either.

## Method and scope

The matcher samples four frames per second, compares normalized grayscale signatures at several centered crop sizes, and discounts alignments where only some of the frames match. It excludes the lower part of each frame from the signature to reduce sensitivity to lower captions. Repetitive footage, unusual crops, variable playback speed, and heavy edits can reduce reliability.

Similarity is heuristic, not a calibrated confidence score. A match supports a visual comparison between the supplied files. It cannot establish who recorded the footage, which upload came first, whether the footage is authentic, or whether a social media claim is true.

Run `python -m unittest -v` for a synthetic end-to-end check. No media is downloaded by the tests.

## Contributing

Run `python -m unittest -v`. For matching changes, include the expected source ID, timestamp tolerance, and whether the correct result is a match or an inconclusive report. Use synthetic or authorized footage and keep large video files out of pull requests.

**First contribution:** Add a synthetic fixture for two adjacent matched windows that overlap in the source. Assert that the transition is `source_overlap` and that the signed gap is negative.

Core maintainer: **Rajwardhan Narayan Kamble**. [MIT license](LICENSE).
