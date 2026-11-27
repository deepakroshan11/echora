"""
services/timeline.py — put every dubbed line back where it was said.

Each line keeps its original start time, so pauses, turn-taking between
speakers and the moments a face is on screen stay in sync with the video.
A line that is longer than its slot is sped up a little (at most 1.35x);
if it still does not fit, the following lines slide later and, at the very
end, the video is extended (frozen last frame) — speech is never cut off.
"""
from __future__ import annotations

import logging
import subprocess

import numpy as np

logger = logging.getLogger("echora.timeline")

SOFT_MAX_TEMPO = 1.15    # nudge towards the original line length
MAX_TEMPO = 1.35         # hard limit to fit before the next line starts
MIN_TEMPO = 0.90         # slow down at most 10 % (slower sounds draggy)
MIN_GAP_S = 0.08         # silence kept between consecutive lines


def plan_timeline(items: list[dict], video_dur: float) -> tuple[list[dict], float]:
    """
    items: [{"id", "start", "end", "dur"}] — original line times + dubbed clip length.
    Returns (placements [{"id", "at", "tempo", "end"}], end of the last line).
    """
    items = sorted(items, key=lambda it: it["start"])
    plan, cursor = [], 0.0
    for i, it in enumerate(items):
        at = max(float(it["start"]), cursor)
        nxt = items[i + 1]["start"] if i + 1 < len(items) else max(video_dur, it["end"])
        slot = max(0.3, nxt - at - MIN_GAP_S)
        span = max(0.3, it["end"] - it["start"])
        d = float(it["dur"])
        tempo = 1.0
        if d > span:
            tempo = min(d / span, SOFT_MAX_TEMPO)
        elif d < 0.9 * span:
            tempo = max(d / span, MIN_TEMPO)
        if d / tempo > slot:
            tempo = max(tempo, min(d / slot, MAX_TEMPO))
        if abs(tempo - 1.0) < 0.03:
            tempo = 1.0
        out = d / tempo
        plan.append({"id": it["id"], "at": round(at, 3), "tempo": round(tempo, 3), "end": round(at + out, 3)})
        cursor = at + out + MIN_GAP_S
    return plan, max((p["end"] for p in plan), default=0.0)


def time_stretch(audio: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    """Change speed without changing pitch (ffmpeg atempo, WSOLA-based)."""
    if abs(tempo - 1.0) < 1e-3 or len(audio) == 0:
        return audio
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-filter:a", f"atempo={tempo:.4f}", "-f", "f32le", "pipe:1"],
        input=audio.astype(np.float32).tobytes(), capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def render_timeline(clips: list[dict], plan: list[dict], sr: int, total_s: float):
    """
    Mix the clips at their planned positions.

    Returns (mix, per_speaker_tracks {speaker: array}, spoken_intervals {speaker: [(a, b)]}).
    """
    import librosa

    n = int(np.ceil(total_s * sr)) + 1
    mix = np.zeros(n, np.float32)
    per: dict[int, np.ndarray] = {}
    spans: dict[int, list] = {}
    by_id = {c["id"]: c for c in clips}
    for p in plan:
        c = by_id[p["id"]]
        a = c["audio"].astype(np.float32)
        if c["sr"] != sr:
            a = librosa.resample(a, orig_sr=c["sr"], target_sr=sr)
        a = time_stretch(a, sr, p["tempo"])
        i0 = int(round(p["at"] * sr))
        seg = a[: max(0, n - i0)]
        mix[i0: i0 + len(seg)] += seg
        track = per.setdefault(c["speaker"], np.zeros(n, np.float32))
        track[i0: i0 + len(seg)] += seg
        spans.setdefault(c["speaker"], []).append((round(p["at"], 3), round(p["at"] + len(seg) / sr, 3)))
    return mix, per, spans
