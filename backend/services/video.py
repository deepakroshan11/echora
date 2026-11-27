"""
services/video.py

FFmpeg helpers: audio extraction and dubbed-audio remuxing.

Requirements:
  - ffmpeg must be installed and on PATH
  - pip install ffmpeg-python
"""
from __future__ import annotations

import logging
import os

import ffmpeg

logger = logging.getLogger(__name__)

FFmpegError = getattr(ffmpeg, "Error", Exception)

OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Speech-rate limits for fitting the dub to the original timing.
MIN_TEMPO = 0.92        # slow down at most ~8 % (slower sounds draggy)
SOFT_MAX_TEMPO = 1.25   # preferred speed-up limit
HARD_MAX_TEMPO = 1.5    # used only when needed to fit inside the video
BACKGROUND_GAIN_DB = float(os.environ.get("ECHORA_BACKGROUND_GAIN_DB", "0"))


def _ffmpeg_error(exc: Exception) -> str:
    return exc.stderr.decode(errors="replace") if getattr(exc, "stderr", None) else str(exc)


def extract_audio(
    video_path: str,
    output_wav: str | None = None,
    sample_rate: int = 16000,
    channels: int = 1,
) -> str:
    """
    Extract the audio track of video_path as PCM WAV.

    Defaults (16 kHz mono) suit Whisper. Use sample_rate=44100, channels=2
    for the full-band copy used for vocal separation and the voice reference.
    """
    if output_wav is None:
        base, _ = os.path.splitext(video_path)
        suffix = "_audio" if sample_rate == 16000 and channels == 1 else f"_audio_{sample_rate // 1000}k"
        output_wav = f"{base}{suffix}.wav"

    logger.info("Extracting audio (%d Hz, %d ch): '%s' → '%s'", sample_rate, channels, video_path, output_wav)
    try:
        (
            ffmpeg
            .input(video_path)
            .output(output_wav, vn=None, ar=sample_rate, ac=channels, acodec="pcm_s16le")
            .overwrite_output()
            .run(quiet=True)
        )
    except FFmpegError as exc:
        raise RuntimeError(f"ffmpeg audio extraction failed: {_ffmpeg_error(exc)}") from exc
    return output_wav


def get_duration(media_path: str) -> float:
    """Return the duration of a media file in seconds using ffprobe."""
    try:
        return float(ffmpeg.probe(media_path)["format"]["duration"])
    except Exception as exc:
        logger.warning("Could not probe duration for '%s': %s", media_path, exc)
        return 0.0


def plan_audio_sync(
    video_dur: float,
    audio_dur: float,
    speech_start: float = 0.0,
    speech_dur: float = 0.0,
) -> tuple[float, float]:
    """
    Decide how to fit the dubbed speech to the video.

    Returns (tempo, extend_s):
      tempo     atempo factor (>1 = faster) bringing the dub close to the
                original speech duration, within natural limits.
      extend_s  seconds to extend the video (freezing the last frame) when the
                dub still does not fit — so speech is never cut off mid-sentence.
    """
    if audio_dur <= 0:
        return 1.0, 0.0
    speech_start = max(0.0, speech_start or 0.0)
    window = max(0.5, video_dur - speech_start) if video_dur > 0 else audio_dur
    target = min(speech_dur, window) if speech_dur and speech_dur > 0.5 else window

    tempo = min(max(audio_dur / target, MIN_TEMPO), SOFT_MAX_TEMPO)
    if audio_dur / tempo > window:
        tempo = min(audio_dur / window, HARD_MAX_TEMPO)
    if abs(tempo - 1.0) < 0.03:
        tempo = 1.0

    extend = 0.0
    if video_dur > 0:
        overflow = speech_start + audio_dur / tempo - video_dur
        if overflow > 0:
            extend = overflow + 0.3
    return round(tempo, 3), round(extend, 3)


def replace_audio(
    video_path: str,
    new_audio_path: str,
    output_path: str | None = None,
    speech_start: float = 0.0,
    speech_dur: float = 0.0,
    background_path: str | None = None,
    voice_track_out: str | None = None,
    prealigned: bool = False,
) -> str:
    """
    Replace the speech in video_path with new_audio_path.

    - Delays the dub to the original speech onset.
    - Adjusts tempo towards the original speech duration (see plan_audio_sync).
    - If background_path (music/ambience stem) is given it is mixed back in.
    - Video is stream-copied when possible; it is re-encoded only when it has
      to be extended to fit the dub.
    - voice_track_out: also write the speech alone (16 kHz mono), aligned to
      the output timeline — used to drive lip sync.
    - prealigned: new_audio_path already starts at 0 s and has every line in
      place (services.timeline) — no tempo change or delay is applied; the
      video is only extended if the dub runs past its end.
    """
    if output_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(OUTPUTS_DIR, f"{base}_dubbed.mp4")

    video_dur = get_duration(video_path)
    audio_dur = get_duration(new_audio_path)
    speech_start = max(0.0, float(speech_start or 0.0))
    if prealigned:
        speech_start, tempo = 0.0, 1.0
        extend = round(audio_dur - video_dur + 0.3, 3) if video_dur > 0 and audio_dur > video_dur + 0.05 else 0.0
    else:
        tempo, extend = plan_audio_sync(video_dur, audio_dur, speech_start, float(speech_dur or 0.0))
    out_dur = (video_dur + extend) if video_dur > 0 else (speech_start + audio_dur / tempo)

    logger.info(
        "Remux: video=%.2fs dub=%.2fs start=%.2fs → tempo=%.3f extend=%.2fs background=%s",
        video_dur, audio_dur, speech_start, tempo, extend, bool(background_path),
    )

    def aligned_voice():
        v = ffmpeg.input(new_audio_path).audio
        if tempo != 1.0:
            v = v.filter("atempo", tempo)
        if speech_start >= 0.06:
            ms = int(speech_start * 1000)
            v = v.filter("adelay", f"{ms}|{ms}")
        return v

    if voice_track_out:
        try:
            (
                ffmpeg.output(aligned_voice().filter("apad"), voice_track_out, ar=16000, ac=1, t=out_dur)
                .overwrite_output().run(quiet=True)
            )
        except FFmpegError as exc:
            raise RuntimeError(f"ffmpeg voice-track export failed: {_ffmpeg_error(exc)}") from exc

    voice = aligned_voice().filter("aresample", 44100).filter("aformat", channel_layouts="stereo")

    if background_path and os.path.exists(background_path):
        bg = ffmpeg.input(background_path).audio.filter("aresample", 44100).filter("aformat", channel_layouts="stereo")
        if BACKGROUND_GAIN_DB:
            bg = bg.filter("volume", f"{BACKGROUND_GAIN_DB}dB")
        mixed = ffmpeg.filter([voice, bg], "amix", inputs=2, duration="longest", normalize=0, dropout_transition=0)
        audio_out = mixed.filter("alimiter", limit=0.95).filter("apad")
    else:
        audio_out = voice.filter("apad")

    video_in = ffmpeg.input(video_path).video
    audio_kwargs = {"acodec": "aac", "ar": "44100", "b:a": "192k", "t": out_dur}
    reencode = {"vcodec": "libx264", "preset": "veryfast", "crf": 20, "pix_fmt": "yuv420p"}

    def _run(video_stream, vkwargs):
        (
            ffmpeg
            .output(video_stream, audio_out, output_path, **vkwargs, **audio_kwargs)
            .overwrite_output()
            .run(quiet=True)
        )

    try:
        if extend > 0:
            _run(video_in.filter("tpad", stop_mode="clone", stop_duration=extend), reencode)
        else:
            try:
                _run(video_in, {"vcodec": "copy"})
            except FFmpegError as copy_exc:
                logger.warning("Stream-copy remux failed (%s) — re-encoding video.", _ffmpeg_error(copy_exc)[-300:])
                _run(video_in, reencode)
    except FFmpegError as exc:
        raise RuntimeError(f"ffmpeg remux failed: {_ffmpeg_error(exc)}") from exc

    logger.info("Remux complete: '%s'", output_path)
    return output_path
