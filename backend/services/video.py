"""
services/video.py

FFmpeg helpers for audio extraction and audio-replacement in video files.

Requirements:
  - ffmpeg must be installed and on PATH (on Debian/Ubuntu: apt-get install -y ffmpeg)
  - pip install ffmpeg-python
"""
import os
import logging
import subprocess
import ffmpeg

logger = logging.getLogger(__name__)

# Safely reference ffmpeg-python Error class
FFmpegError = getattr(ffmpeg, "Error", Exception)

OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def extract_audio(video_path: str, output_wav: str | None = None) -> str:
    """
    Extract the audio track from video_path and save it as a 16 kHz mono WAV.
    Whisper works best with 16 kHz mono audio.

    Args:
        video_path:  Path to the source video file.
        output_wav:  Destination path for the extracted WAV.
                     If None, saved alongside the video with a .wav extension.

    Returns:
        Path to the extracted WAV file.

    Raises:
        RuntimeError: If ffmpeg exits with a non-zero status.
    """
    if output_wav is None:
        base, _ = os.path.splitext(video_path)
        output_wav = f"{base}_audio.wav"

    logger.info(f"Extracting audio: '{video_path}' → '{output_wav}'")
    try:
        (
            ffmpeg
            .input(video_path)
            .output(
                output_wav,
                vn=None,          # no video
                ar=16000,         # sample rate: 16 kHz (Whisper optimum)
                ac=1,             # mono
                acodec="pcm_s16le",
            )
            .overwrite_output()
            .run(quiet=True)
        )
    except FFmpegError as exc:
        err_msg = exc.stderr.decode(errors="replace") if getattr(exc, "stderr", None) else str(exc)
        raise RuntimeError(f"ffmpeg audio extraction failed: {err_msg}") from exc

    logger.info(f"Audio extracted to '{output_wav}'.")
    return output_wav


def trim_audio(audio_path: str, duration_sec: float = 8.0, output_path: str | None = None) -> str:
    """
    Extract a high-SNR, normalized voice reference clip for zero-shot voice cloning.
    Skips the first second to avoid intro stingers/silence, filters rumble, and normalizes level.
    """
    if output_path is None:
        base, ext = os.path.splitext(audio_path)
        output_path = f"{base}_ref{ext}"

    logger.info(f"Extracting clean voice reference clip ({duration_sec}s) …")
    try:
        (
            ffmpeg
            .input(audio_path, ss=1.0, t=duration_sec)
            .filter('highpass', f=80)
            .filter('lowpass', f=8000)
            .filter('loudnorm')
            .output(output_path, acodec="pcm_s16le", ar=22050, ac=1)
            .overwrite_output()
            .run(quiet=True)
        )
    except FFmpegError as exc:
        logger.warning(f"Filtered trim failed, falling back to basic trim: {exc}")
        (
            ffmpeg
            .input(audio_path, ss=0, t=duration_sec)
            .output(output_path, acodec="pcm_s16le", ar=22050, ac=1)
            .overwrite_output()
            .run(quiet=True)
        )

    logger.info(f"Voice reference clip saved to '{output_path}'.")
    return output_path



def get_duration(media_path: str) -> float:
    """Return the duration of a media file in seconds using ffprobe."""
    try:
        probe = ffmpeg.probe(media_path)
        return float(probe["format"]["duration"])
    except Exception as exc:
        logger.warning(f"Could not probe duration for '{media_path}': {exc}")
        return 0.0


def replace_audio(
    video_path: str,
    new_audio_path: str,
    output_path: str | None = None,
    speech_start: float = 0.0,
    speech_dur: float = 0.0,
) -> str:
    """
    Replace the audio track of video_path with new_audio_path with precision voice sync.
    - Synchronizes speech onset with speech_start (when speaker begins talking).
    - Dynamically matches speech tempo/cadence within natural range (0.75x - 1.35x).
    - Preserves exact video duration with seamless audio padding.
    - Video stream is COPIED (no re-encode) when possible for maximum speed and quality.

    Args:
        video_path:      Source video file.
        new_audio_path:  WAV file with the dubbed audio.
        output_path:     Destination for the output .mp4.
        speech_start:    Timestamp (sec) where speaker starts speaking in original video.
        speech_dur:      Active speech duration (sec) in original video.

    Returns:
        Path to the remuxed .mp4 file.
    """
    if output_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(OUTPUTS_DIR, f"{base}_dubbed.mp4")

    video_dur = get_duration(video_path)
    audio_dur = get_duration(new_audio_path)
    speech_start = max(0.0, float(speech_start or 0.0))

    logger.info(
        f"Remuxing & voice syncing video (dur={video_dur:.2f}s) + audio (dur={audio_dur:.2f}s, "
        f"speech_start={speech_start:.2f}s) → '{output_path}'"
    )

    try:
        audio_stream = ffmpeg.input(new_audio_path)
        use_dur = video_dur if video_dur > 0 else (audio_dur + speech_start)

        # 1. Pacing & Cadence Synchronization
        if video_dur > 0 and audio_dur > 0:
            target_speaking_window = max(1.0, video_dur - speech_start)
            tempo_ratio = audio_dur / target_speaking_window
            # Natural speech pacing adjustment clamp (0.75x to 1.35x)
            if 0.75 <= tempo_ratio <= 1.35 and abs(tempo_ratio - 1.0) > 0.03:
                logger.info(f"Voice sync: Applying tempo pacing factor {tempo_ratio:.3f}x")
                audio_stream = audio_stream.filter("atempo", round(tempo_ratio, 3))

        # 2. Speech Onset Delay (sync with speaker mouth opening)
        if speech_start >= 0.06:
            delay_ms = int(speech_start * 1000)
            logger.info(f"Voice sync: Delaying audio by {delay_ms}ms to match mouth onset")
            audio_stream = audio_stream.filter("adelay", f"{delay_ms}|{delay_ms}")

        # 3. Seamless ambient pad to fill video duration cleanly
        audio_stream = audio_stream.filter("apad")

        video_in = ffmpeg.input(video_path)

        kwargs = {
            "vcodec": "copy",
            "acodec": "aac",
            "ar": "44100",
            "b:a": "192k",
            "t": use_dur,
        }

        try:
            (
                ffmpeg
                .output(
                    video_in.video,
                    audio_stream,
                    output_path,
                    **kwargs,
                )
                .overwrite_output()
                .run(quiet=True)
            )
        except FFmpegError as copy_exc:
            logger.warning(
                f"Direct stream copy remux failed ({copy_exc}), falling back to libx264 transcode for compatibility..."
            )
            fallback_kwargs = {
                "vcodec": "libx264",
                "preset": "ultrafast",
                "crf": 22,
                "pix_fmt": "yuv420p",
                "acodec": "aac",
                "ar": "44100",
                "b:a": "192k",
                "t": use_dur,
            }
            (
                ffmpeg
                .output(
                    video_in.video,
                    audio_stream,
                    output_path,
                    **fallback_kwargs,
                )
                .overwrite_output()
                .run(quiet=True)
            )
    except FFmpegError as exc:
        err_msg = exc.stderr.decode(errors="replace") if getattr(exc, "stderr", None) else str(exc)
        raise RuntimeError(f"ffmpeg remux failed: {err_msg}") from exc

    logger.info(f"Remux & voice sync complete: '{output_path}'.")
    return output_path

