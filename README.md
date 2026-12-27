# Clip Context

Find where a social media clip may have been cut from a video you already have. Clip Context compares two local files and reports a candidate timestamp and a five-second context window on each side when available.

```bash
python -m pip install -r requirements.txt
python clip_context.py original.mp4 repost.mp4
python clip_context.py original.mp4 repost.mp4 --search-speed
```

Requires Python 3.10+ and FFmpeg on the PATH. Each file must contain at least three seconds of video and be at most ten minutes long. The tool makes no network requests and processes video frames without audio.

The JSON report is shareable without sending either video. A candidate match includes the start and end times, context window, visual similarity score, and gap from the best alignment at least one second away. Exit codes are 0 for candidate match, 1 for inconclusive, and 2 for a decoding or input error.

Use `--search-speed` when a repost appears sped up or slowed down. This searches constant playback rates from 0.50× to 2.00× in steps of 0.05× and reports the best tested rate as `estimated_playback_speed`. Timestamps refer to the candidate source. This mode takes longer and estimates a single rate for the entire clip. The default compares at 1.00×.

## Method and scope

The matcher samples four frames per second, compares normalized grayscale signatures at several centered crop sizes, and discounts alignments where only some of the frames match. It excludes the lower part of each frame from the signature to reduce sensitivity to lower captions. Repetitive footage, unusual crops, variable playback speed, and heavy edits can reduce reliability.

Similarity is heuristic, not a calibrated confidence score. A match supports a visual comparison between the supplied files. It cannot establish who recorded the footage, which upload came first, whether the footage is authentic, or whether a social media claim is true.

Run `python -m unittest -v` for a synthetic end-to-end check. No media is downloaded by the tests.

Core maintainer: **Rajwardhan Narayan Kamble**. [MIT license](LICENSE).
