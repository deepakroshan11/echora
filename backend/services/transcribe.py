"""
services/transcribe.py

Whisper-based speech-to-text.
Model is loaded ONCE at module import time so it's ready for all requests.
Default source language is Tamil ("ta").
"""
import logging
import whisper

logger = logging.getLogger(__name__)

# ── Load model at import time (not per-request) ──────────────────────────────
# "base" is the best speed/accuracy tradeoff for CPU-only free-tier hosts.
# Fall back to "tiny" by setting env var WHISPER_MODEL=tiny
import os
_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")
logger.info(f"Loading Whisper model '{_MODEL_SIZE}'…")
_model = whisper.load_model(_MODEL_SIZE)
logger.info("Whisper model loaded.")


def transcribe(audio_path: str, source_lang: str = "auto") -> tuple[str, str, dict]:
    """
    Transcribe audio_path and return (transcript, detected_lang, speech_meta).
    Uses automatic language identification if source_lang is 'auto' or None.
    speech_meta includes:
      - speech_start: first timestamp when speaker starts talking (sec)
      - speech_end: last timestamp when speaker stops talking (sec)
      - speech_duration: total active speech duration (sec)
      - segments: detailed list of phrase segments
    """
    logger.info(f"Transcribing '{audio_path}' (source_lang={source_lang}) …")
    
    lang = None if source_lang in ("auto", None, "") else source_lang
    try:
        kwargs = {
            "fp16": False,
            "verbose": False,
            "task": "transcribe",
            "temperature": 0.0,
            "condition_on_previous_text": True,
        }
        if lang:
            kwargs["language"] = lang
            if lang == "ta":
                kwargs["initial_prompt"] = "வணக்கம், இந்த வீடியோவில் நாம் பேசும் முக்கியமான விஷயங்கள்."

        result = _model.transcribe(audio_path, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"Whisper transcription failed: {exc}") from exc

    text = result.get("text", "").strip()
    detected_lang = result.get("language", "ta")
    if not text:
        raise RuntimeError("Whisper returned an empty transcript — check audio quality.")

    # Extract speech boundaries for voice-sync alignment
    raw_segments = result.get("segments", [])
    if raw_segments:
        first_start = max(0.0, float(raw_segments[0].get("start", 0.0)))
        last_end = max(first_start, float(raw_segments[-1].get("end", 0.0)))
        speech_dur = max(0.1, last_end - first_start)
        clean_segs = [
            {
                "start": float(s.get("start", 0.0)),
                "end": float(s.get("end", 0.0)),
                "text": s.get("text", "").strip(),
            }
            for s in raw_segments
            if s.get("text", "").strip()
        ]
    else:
        first_start = 0.0
        last_end = 0.0
        speech_dur = 0.0
        clean_segs = []

    speech_meta = {
        "speech_start": round(first_start, 3),
        "speech_end": round(last_end, 3),
        "speech_duration": round(speech_dur, 3),
        "segments": clean_segs,
    }

    logger.info(
        f"Transcription complete (lang={detected_lang}, chars={len(text)}, "
        f"speech_start={first_start:.2f}s, speech_end={last_end:.2f}s, dur={speech_dur:.2f}s): {text[:80]}…"
    )
    return text, detected_lang, speech_meta


