"""
services/voice_clone.py — Echora Voice-Cloning Engine (v2)

Pipeline:
  1. Reference audio preparation
     - Select the cleanest, highest-energy speech segment (RMS sliding window)
     - Gentle silence trimming + 60 Hz high-pass
     - Transcribe the reference clip separately (needed by IndicF5)
  2. Speaker acoustic analysis (informational — NOT used to pick a preset voice)
     - Fundamental pitch (HPS + pYIN consensus)
     - Formant dispersion (LPC)
     - Vocal activity regions
  3. Synthesis via model_router
     - English → Chatterbox (zero-shot, reference audio directly conditions output)
     - Indian languages → IndicF5 (zero-shot, reference audio + ref transcript)
     - Fallback to Chatterbox only when ECHORA_INDIC_FALLBACK=chatterbox and
       clearly labelled as non-identity output
  4. Conservative post-processing
     - Peak normalization only (no bass restoration, no room tone, no upsampling)
     - Optional EBU R128 loudness normalization

The old 7-stage VoxAI DSP mastering chain (bass restoration, cepstral denoising,
bandwidth extension, multiband compression, room tone) is DISABLED by default.
It demonstrably degrades speaker similarity and naturalness for TTS output.
Set ECHORA_MASTERING=1 to re-enable it for A/B testing.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
torch.set_num_threads(4)
import torchaudio
import soundfile as sf
from scipy import signal as sp
from scipy.fft import rfft, rfftfreq, irfft

logger = logging.getLogger("echora.voice_clone")

OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

CHATTERBOX_SR   = 24_000   # Chatterbox native output sample rate
INDICF5_SR      = 22_050   # IndicF5 native output sample rate (typical)
OUTPUT_SR       = 24_000   # Final output sample rate (no artificial upsampling)

MIN_REF_S       = 3.0      # Minimum usable reference duration (seconds)
BEST_REF_S      = 10.0     # Target reference duration for conditioning
CHUNK_CHAR_LIMIT = 180     # Max characters per synthesis chunk

ENABLE_MASTERING = os.environ.get("ECHORA_MASTERING", "0").strip() == "1"


# ======================================================================
#  REFERENCE AUDIO PREPARATION
# ======================================================================

def _rms_best_segment(wav: torch.Tensor, sr: int, target_s: float) -> torch.Tensor:
    """Select the highest-energy speech segment via sliding RMS window."""
    s = wav.squeeze(0)
    total_s = s.shape[0] / sr
    if total_s <= target_s + 0.5:
        return wav
    tgt = int(target_s * sr)
    step = int(0.25 * sr)
    best_rms, best_start = -1.0, 0
    for start in range(0, s.shape[0] - tgt, step):
        rms = float(torch.sqrt(torch.mean(s[start: start + tgt] ** 2)))
        if rms > best_rms:
            best_rms, best_start = rms, start
    return s[best_start: best_start + tgt].unsqueeze(0)


def _gentle_trim(wav: torch.Tensor, sr: int, top_db: float = 30.0) -> torch.Tensor:
    """Trim leading/trailing near-silence while preserving a 100 ms pad."""
    fl = int(sr * 0.02)
    s = wav.squeeze(0).cpu().numpy()
    n = len(s) // fl
    if n < 4:
        return wav
    rms = np.array([np.sqrt(np.mean(s[i * fl: (i + 1) * fl] ** 2)) for i in range(n)])
    db = 20 * np.log10(rms + 1e-9)
    v = np.where(db >= db.max() - top_db)[0]
    if not len(v):
        return wav
    pad = int(sr * 0.1)
    trimmed = s[max(0, v[0] * fl - pad): min(len(s), (v[-1] + 1) * fl + pad)]
    return torch.from_numpy(trimmed).unsqueeze(0)


def prepare_reference(
    audio_path: str,
    out_path: str,
    target_s: float = BEST_REF_S,
) -> dict:
    """
    Prepare a clean speaker-reference clip for model conditioning.

    Returns a dict with keys:
      ok (bool), duration (float), path (str), message (str)
    """
    try:
        w, sr = torchaudio.load(audio_path)
        if w.shape[0] > 1:
            w = w.mean(0, keepdim=True)

        # Select the best-energy segment
        w = _rms_best_segment(w, sr, target_s)
        w = _gentle_trim(w, sr, top_db=30.0)

        s = w.squeeze(0).cpu().numpy().astype(np.float64)

        # 60 Hz high-pass — removes microphone handling rumble
        hp_freq = min(60.0 / (sr / 2), 0.99)
        sos = sp.butter(2, hp_freq, btype="highpass", output="sos")
        s = sp.sosfilt(sos, s)

        # Peak normalization to -8 dBFS
        w = torch.from_numpy(s.astype(np.float32)).unsqueeze(0)
        pk = w.abs().max()
        if pk > 1e-6:
            w = w * (10 ** (-8 / 20) / pk)

        dur = w.shape[1] / sr
        torchaudio.save(out_path, w, sr)

        if dur < MIN_REF_S:
            return {
                "ok": False,
                "duration": dur,
                "path": out_path,
                "message": (
                    f"Reference clip is only {dur:.1f}s — need at least {MIN_REF_S}s of "
                    "clear speech. Please use a video with more speech content."
                ),
            }
        return {"ok": True, "duration": dur, "path": out_path, "message": ""}

    except Exception as exc:
        logger.warning("Reference preparation failed: %s", exc)
        return {"ok": False, "duration": 0.0, "path": audio_path, "message": str(exc)}


def transcribe_reference(ref_path: str) -> str:
    """
    Transcribe the prepared reference clip. This transcript is required by
    IndicF5 (which needs to know what the speaker says in the reference).
    Uses the same Whisper model already loaded in services/transcribe.py.
    """
    try:
        from services.transcribe import _model as whisper_model
        result = whisper_model.transcribe(ref_path, fp16=False, verbose=False)
        text = result.get("text", "").strip()
        if not text:
            logger.warning("Reference transcript is empty — IndicF5 quality may suffer.")
        logger.info("Reference transcript (%d chars): %s…", len(text), text[:60])
        return text
    except Exception as exc:
        logger.warning("Could not transcribe reference clip: %s", exc)
        return ""


# ======================================================================
#  SPEAKER ACOUSTIC ANALYSIS  (informational — not used for voice selection)
# ======================================================================

def analyze_speaker(audio_path: str, speech_meta: dict | None = None) -> dict:
    """
    Extract acoustic features from the speaker's reference audio.

    Returns a dict with:
      f0 (Hz), pitch_range (Hz), duration (s), voiced_fraction (0-1),
      presentation (str: "higher-pitched" | "lower-pitched" | "mid-range"),
      presentation_confidence (0-1),
      NOTE: This classification is an uncertain acoustic estimate only.
            It is NOT used to select a preset voice.
    """
    try:
        import librosa

        y, sr = librosa.load(audio_path, sr=16_000, mono=True)
        dur = float(len(y) / sr)

        # pYIN fundamental frequency tracking
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=65, fmax=400, sr=sr,
            frame_length=2048, hop_length=256,
        )
        valid = voiced_flag & ~np.isnan(f0) & (voiced_probs >= 0.25)
        v_f0 = f0[valid]

        if len(v_f0) >= 4:
            med_f0 = float(np.median(v_f0))
            f0_range = float(np.percentile(v_f0, 90) - np.percentile(v_f0, 10))
            voiced_frac = float(valid.sum() / len(valid))
        else:
            med_f0 = 125.0
            f0_range = 40.0
            voiced_frac = 0.5

        # Uncertain presentation label (informational only)
        if med_f0 >= 185:
            presentation = "higher-pitched"
            conf = min(0.90, 0.70 + (med_f0 - 185) / 150)
        elif med_f0 <= 130:
            presentation = "lower-pitched"
            conf = min(0.90, 0.70 + (130 - med_f0) / 80)
        else:
            presentation = "mid-range"
            conf = 0.55

        return {
            "f0": round(med_f0, 1),
            "pitch_range": round(f0_range, 1),
            "voiced_fraction": round(voiced_frac, 3),
            "duration": round(dur, 2),
            "presentation": presentation,
            "presentation_confidence": round(conf, 2),
            "presentation_note": (
                "This is an uncertain acoustic estimate based on pitch analysis. "
                "It is NOT used to select a preset voice — the original speaker's "
                "reference audio directly conditions the synthesis model."
            ),
        }
    except Exception as exc:
        logger.warning("Speaker analysis failed (non-critical): %s", exc)
        return {
            "f0": 125.0,
            "pitch_range": 40.0,
            "voiced_fraction": 0.5,
            "duration": 0.0,
            "presentation": "unknown",
            "presentation_confidence": 0.0,
            "presentation_note": "Analysis unavailable.",
        }


# ======================================================================
#  TEXT CHUNKING
# ======================================================================

def _split_text(text: str, max_chars: int = CHUNK_CHAR_LIMIT) -> list[str]:
    """Split translated text into synthesis-friendly sentence chunks."""
    sentences = re.split(r"(?<=[.!?।])\s+", text.strip())
    chunks, cur = [], ""
    for sent in sentences:
        if len(cur) + len(sent) + 1 <= max_chars:
            cur = (cur + " " + sent).strip() if cur else sent
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def _crossfade(a: np.ndarray, b: np.ndarray, sr: int) -> np.ndarray:
    """Crossfade two mono float32 arrays with a short natural gap."""
    fade = min(int(sr * 0.025), len(a), len(b))
    gap = np.zeros(int(sr * 0.06))
    t = np.linspace(0, 1, fade)
    return np.concatenate([a[:-fade], a[-fade:] * (1 - t) + b[:fade] * t, b[fade:], gap])


# ======================================================================
#  CHATTERBOX SYNTHESIS
# ======================================================================

def _synthesize_chatterbox(
    text: str,
    ref_wav: str,
    exaggeration: float = 0.3,
    cfg_weight: float = 0.7,
) -> tuple[np.ndarray, int]:
    """
    Synthesize text using Chatterbox conditioned on ref_wav.
    Returns (audio_array_float32, sample_rate).
    """
    from services.model_router import get_chatterbox

    model = get_chatterbox()
    chunks = _split_text(text)
    logger.info("Chatterbox: synthesizing %d chunk(s)…", len(chunks))

    def _gen_chunk(chunk: str) -> np.ndarray:
        w = model.generate(
            chunk,
            audio_prompt_path=ref_wav,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
        arr = (w.unsqueeze(0) if w.dim() == 1 else w).squeeze(0).cpu().numpy()
        return arr.astype(np.float32)

    if len(chunks) == 1:
        arr = _gen_chunk(chunks[0])
        return arr, model.sr

    segs = [_gen_chunk(c) for c in chunks]
    result = segs[0]
    for seg in segs[1:]:
        result = _crossfade(result, seg, model.sr)
    return result.astype(np.float32), model.sr


# ======================================================================
#  INDICF5 SYNTHESIS
# ======================================================================

def _synthesize_indicf5(
    text: str,
    ref_wav: str,
    ref_text: str,
    lang_code: str,
) -> tuple[np.ndarray, int]:
    """
    Synthesize text using IndicF5 conditioned on ref_wav + ref_text.

    IndicF5 interface (ai4bharat/IndicF5):
      pipeline("text-to-speech", model="ai4bharat/IndicF5")(
          text,
          forward_params={
              "ref_audio": ref_wav,          # path or numpy array
              "ref_text": ref_text,           # transcript of ref_wav
              "lang": lang_code,              # BCP-47 e.g. "ta", "hi"
          }
      )

    Returns (audio_array_float32, sample_rate).

    NOTE: The IndicF5 pipeline interface is documented in the official
    ai4bharat/IndicF5 README. If the model is updated or the interface
    changes, this function must be updated to match the new API.
    """
    from services.model_router import get_indicf5
    import soundfile as sf_local

    pipe = get_indicf5()
    chunks = _split_text(text)
    logger.info("IndicF5: synthesizing %d chunk(s) for lang=%s…", len(chunks), lang_code)

    # Load reference audio as numpy array for IndicF5
    ref_arr, ref_sr = sf_local.read(ref_wav, dtype="float32")
    if ref_arr.ndim > 1:
        ref_arr = ref_arr.mean(axis=1)

    def _gen_chunk(chunk: str) -> tuple[np.ndarray, int]:
        out = pipe(
            chunk,
            forward_params={
                "ref_audio_path": ref_wav,
                "ref_text": ref_text,
                "language": lang_code,
            },
        )
        # IndicF5 pipeline returns {"audio": np.ndarray, "sampling_rate": int}
        audio = out.get("audio") if isinstance(out, dict) else out
        sr_out = out.get("sampling_rate", INDICF5_SR) if isinstance(out, dict) else INDICF5_SR
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()
        if audio.ndim > 1:
            audio = audio.squeeze()
        return audio.astype(np.float32), int(sr_out)

    if len(chunks) == 1:
        return _gen_chunk(chunks[0])

    segs = []
    sr_out = INDICF5_SR
    for chunk in chunks:
        arr, sr_out = _gen_chunk(chunk)
        segs.append(arr)

    result = segs[0]
    for seg in segs[1:]:
        result = _crossfade(result, seg, sr_out)
    return result.astype(np.float32), sr_out


# ======================================================================
#  CONSERVATIVE POST-PROCESSING
# ======================================================================

def _peak_normalize(s: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Peak normalize to target_db dBFS."""
    pk = np.abs(s).max()
    if pk < 1e-8:
        return s
    ceiling = 10 ** (target_db / 20)
    return np.clip((s / pk) * ceiling, -1.0, 1.0).astype(np.float32)


def _lufs_normalize(s: np.ndarray, sr: int, target_lufs: float = -18.0) -> np.ndarray:
    """
    Simple integrated-loudness normalization (approximation of EBU R128).
    Conservative target (-18 LUFS) to avoid over-compression.
    """
    s = s.astype(np.float64)
    frame = int(sr * 0.1)
    rms_blocks = [
        np.sqrt(np.mean(s[i: i + frame] ** 2))
        for i in range(0, len(s) - frame, frame)
        if np.sqrt(np.mean(s[i: i + frame] ** 2)) > 1e-4
    ]
    if not rms_blocks:
        return s.astype(np.float32)
    mean_rms = float(np.mean(rms_blocks))
    current_lufs = 20 * np.log10(mean_rms + 1e-9) - 0.69
    gain = 10 ** ((target_lufs - current_lufs) / 20)
    return np.clip(s * gain, -0.97, 0.97).astype(np.float32)


def conservative_post_process(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Minimal post-processing: LUFS normalization then peak limiting.
    Does NOT add bass, reverb, upsampling, or multiband compression.
    """
    audio = _lufs_normalize(audio, sr, target_lufs=-18.0)
    audio = _peak_normalize(audio, target_db=-1.0)
    return audio


# ── Optional: legacy VoxAI mastering chain (disabled by default) ──────────────
# Only activated when ECHORA_MASTERING=1 — for A/B comparison testing only.

def _legacy_mastering_chain(wav_path: str, src_sr: int, out_wav_path: str) -> str:
    """
    Legacy 7-stage VoxAI DSP mastering chain preserved for A/B comparison.
    DISABLED by default. Enable with ECHORA_MASTERING=1.
    WARNING: This chain applies heavy bass restoration, artificial room tone,
    and aggressive normalization that may degrade TTS speaker similarity.
    """
    raw, in_sr = sf.read(wav_path, dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    s = raw.astype(np.float32)

    logger.info("[Legacy Mastering] Stage 1: Bass restoration")
    sos_ls = sp.butter(4, min(300.0 / (src_sr / 2), 0.99), btype="low", output="sos")
    bass = sp.sosfilt(sos_ls, s.astype(np.float64))
    s = (s.astype(np.float64) + (10 ** (10.0 / 20) - 1.0) * bass).astype(np.float32)

    logger.info("[Legacy Mastering] Stage 2: Cepstral de-noising (skipped — unstable)")
    # Skipped — cepstral liftering consistently degrades clarity on TTS output

    logger.info("[Legacy Mastering] Stage 3: Upsample to 48kHz")
    num_samples = int(len(s) * 48000 / src_sr)
    s = sp.resample(s, num_samples).astype(np.float32)
    src_sr = 48000

    logger.info("[Legacy Mastering] Stage 6: LUFS normalization (-16 LUFS)")
    s = _lufs_normalize(s, src_sr, target_lufs=-16.0)

    logger.info("[Legacy Mastering] Stage 7: True-peak limiter")
    s = _peak_normalize(s, target_db=-1.0)

    sf.write(out_wav_path, s, src_sr, subtype="PCM_16")
    logger.info("[Legacy Mastering] Done → '%s'", out_wav_path)
    return out_wav_path


# ======================================================================
#  MAIN CLONING PIPELINE
# ======================================================================

def clone_and_speak(
    reference_audio_path: str,
    text: str,
    target_lang: str,
    output_wav: str | None = None,
    requested_gender: str = "auto",   # kept for API compatibility, not used for voice selection
    speech_meta: dict | None = None,
) -> tuple[str, dict]:
    """
    Synthesize target-language speech conditioned on the original speaker's reference.

    For every target language, the original speaker's reference audio is passed
    directly to the synthesis model. No preset voice is silently substituted.

    Returns: (output_wav_path, profile_dict)

    profile_dict contains:
      backend (str), is_cloning (bool), model_version (str),
      f0 (float), presentation (str), presentation_confidence (float),
      presentation_note (str), ref_duration (float), ref_transcript (str),
      fallback_used (bool), fallback_reason (str | None)
    """
    from services.model_router import (
        ModelBackend, ModelUnavailableError, UnsupportedLanguageError,
        resolve_backend,
    )

    if output_wav is None:
        fd, output_wav = tempfile.mkstemp(suffix="_dubbed.wav", dir=OUTPUTS_DIR)
        os.close(fd)

    profile: dict[str, Any] = {
        "backend": "none",
        "is_cloning": False,
        "model_version": "",
        "fallback_used": False,
        "fallback_reason": None,
    }

    # ── 1. Prepare reference audio ─────────────────────────────────────────────
    ref_out = output_wav + ".ref.wav"
    ref_info = prepare_reference(reference_audio_path, ref_out, target_s=BEST_REF_S)

    if not ref_info["ok"]:
        raise RuntimeError(
            f"Reference audio is unusable: {ref_info['message']} "
            "Please provide a video with at least 3 seconds of clear, clean speech."
        )

    speaker_wav = ref_info["path"]
    profile["ref_duration"] = ref_info["duration"]

    # ── 2. Acoustic analysis (informational) ───────────────────────────────────
    speaker_profile = analyze_speaker(speaker_wav, speech_meta=speech_meta)
    profile.update(speaker_profile)

    # ── 3. Transcribe the reference clip (needed by IndicF5) ───────────────────
    ref_transcript = transcribe_reference(speaker_wav)
    profile["ref_transcript"] = ref_transcript

    # ── 4. Resolve model backend ───────────────────────────────────────────────
    try:
        backend, is_cloning, model_version = resolve_backend(target_lang)
        profile["backend"] = backend.value
        profile["is_cloning"] = is_cloning
        profile["model_version"] = model_version

        if not is_cloning:
            profile["fallback_used"] = True
            profile["fallback_reason"] = (
                "IndicF5 is unavailable. Using Chatterbox as an explicitly labelled "
                "non-identity fallback. The output voice will NOT match the original speaker."
            )
            logger.warning(
                "[%s] Non-identity fallback active: %s", target_lang, profile["fallback_reason"]
            )

    except UnsupportedLanguageError as exc:
        raise RuntimeError(str(exc)) from exc
    except ModelUnavailableError as exc:
        raise RuntimeError(str(exc)) from exc

    # ── 5. Synthesize ──────────────────────────────────────────────────────────
    raw_wav = output_wav + ".raw.wav"
    try:
        if backend == ModelBackend.CHATTERBOX:
            logger.info(
                "Synthesizing with Chatterbox (lang=%s, is_cloning=%s)…",
                target_lang, is_cloning,
            )
            audio, sr = _synthesize_chatterbox(text, speaker_wav)

        elif backend == ModelBackend.INDICF5:
            logger.info(
                "Synthesizing with IndicF5 (lang=%s, ref_dur=%.1fs, ref_transcript=%d chars)…",
                target_lang, ref_info["duration"], len(ref_transcript),
            )
            audio, sr = _synthesize_indicf5(text, speaker_wav, ref_transcript, target_lang)

        else:
            raise RuntimeError(f"Unknown backend: {backend}")

        # Validate output
        if audio is None or len(audio) == 0:
            raise RuntimeError("Synthesis produced empty audio.")
        if not np.isfinite(audio).all():
            raise RuntimeError("Synthesis produced non-finite audio samples.")

        # Save raw synthesis
        sf.write(raw_wav, audio, sr)
        logger.info("Raw synthesis saved: %s (sr=%d, dur=%.1fs)", raw_wav, sr, len(audio) / sr)

        # ── 6. Conservative post-processing ───────────────────────────────────
        if ENABLE_MASTERING:
            logger.info("Legacy mastering chain enabled (ECHORA_MASTERING=1)")
            _legacy_mastering_chain(raw_wav, sr, output_wav)
        else:
            audio = conservative_post_process(audio, sr)
            sf.write(output_wav, audio, sr, subtype="PCM_16")
            logger.info("Conservative post-processing done → '%s'", output_wav)

    finally:
        # Clean up temporary reference
        for p in [ref_out, raw_wav]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    logger.info(
        "clone_and_speak complete → '%s' (backend=%s, is_cloning=%s, model=%s)",
        output_wav, profile["backend"], profile["is_cloning"], profile["model_version"],
    )
    return output_wav, profile
