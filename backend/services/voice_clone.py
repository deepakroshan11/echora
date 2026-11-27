"""
services/voice_clone.py — Echora voice-cloning engine (v3)

Pipeline
  1. Reference clip
     - Cut on *word boundaries* from the Whisper transcript (4–11 s of the
       clearest, highest-confidence speech), so the reference transcript that
       IndicF5 needs matches the audio exactly. A mismatched reference
       transcript is the main cause of F5-family models mumbling, repeating
       words or drifting away from the speaker's voice.
     - Taken from full-band audio (44.1 kHz, ideally the Demucs vocals stem),
       not the 16 kHz Whisper input — a band-limited reference produces a
       duller voice that sounds less like the speaker.
     - Falls back to the highest-energy window + a separate transcription if
       no transcript timing is available.
  2. Speaker acoustic analysis (informational only)
  3. Synthesis via model_router
     - Chatterbox Multilingual: speaker conditionals are computed once per job;
       cfg_weight is lowered for cross-language dubbing to limit accent bleed.
     - IndicF5: generation length per chunk is derived from the speaker's own
       speaking rate (script-neutral character count), instead of F5's
       UTF-8-byte heuristic that over-estimates duration ~3x when the
       reference is English and the target is an Indic script.
  4. Conservative post-processing (loudness + peak normalisation only)
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import re
import tempfile
import unicodedata
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
import torchaudio
import soundfile as sf
from scipy import signal as sp

logger = logging.getLogger("echora.voice_clone")

OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

MIN_REF_S        = 3.0     # Minimum usable reference duration (seconds)
BEST_REF_S       = 9.0     # Target reference duration
MAX_REF_S        = 11.0    # F5 clips references longer than 12 s (breaking ref-text alignment)
CHUNK_CHAR_LIMIT = 180     # Max characters per synthesis chunk
SENTENCE_GAP_S   = 0.12    # Silence inserted between synthesized chunks

ENABLE_MASTERING = os.environ.get("ECHORA_MASTERING", "0").strip() == "1"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# ======================================================================
#  REFERENCE SELECTION (transcript-aligned)
# ======================================================================

def _ref_units(speech_meta: dict, confident_only: bool = True) -> list[dict]:
    """Flatten Whisper segments into word-level (or segment-level) units."""
    units: list[dict] = []
    for si, seg in enumerate(speech_meta.get("segments") or []):
        if confident_only and (seg.get("no_speech_prob", 0.0) > 0.6 or seg.get("avg_logprob", 0.0) < -1.0):
            continue
        words = [w for w in seg.get("words") or [] if w.get("end", 0) > w.get("start", 0)]
        if words:
            for wi, w in enumerate(words):
                units.append({
                    "start": float(w["start"]), "end": float(w["end"]), "text": w["word"],
                    "prob": float(w.get("probability", 1.0)), "seg": si,
                    "seg_start": wi == 0, "seg_end": wi == len(words) - 1, "joiner": "",
                })
        elif seg.get("end", 0) > seg.get("start", 0):
            units.append({
                "start": float(seg["start"]), "end": float(seg["end"]), "text": seg.get("text", ""),
                "prob": float(np.exp(min(0.0, seg.get("avg_logprob", 0.0)))), "seg": si,
                "seg_start": True, "seg_end": True, "joiner": " ",
            })
    return units


def _best_window(units: list[dict], min_s: float, max_s: float, target_s: float) -> dict | None:
    n = len(units)
    if n == 0:
        return None

    def gap_before(i: int) -> float:
        return units[i]["start"] - units[i - 1]["end"] if i > 0 else 1.0

    def gap_after(j: int) -> float:
        return units[j + 1]["start"] - units[j]["end"] if j < n - 1 else 1.0

    def natural_start(i: int) -> bool:
        return units[i]["seg_start"] or gap_before(i) >= 0.3

    def natural_end(j: int) -> bool:
        return units[j]["seg_end"] or gap_after(j) >= 0.3

    best, best_score = None, -1.0
    for strict in (True, False):
        for i in range(n):
            if strict and not natural_start(i):
                continue
            probs: list[float] = []
            for j in range(i, n):
                if j > i and units[j]["start"] - units[j - 1]["end"] > 1.5:
                    break                                   # long pause inside the window
                probs.append(units[j]["prob"])
                span = units[j]["end"] - units[i]["start"]
                if span > max_s:
                    break
                if span < min_s or (strict and not natural_end(j)):
                    continue
                conf = float(np.mean(probs))
                score = conf * min(span, target_s) / target_s - 0.02 * max(0.0, span - target_s)
                if score > best_score:
                    best_score, best = score, (i, j, conf)
        if best:
            break
    if not best:
        return None

    i, j, conf = best
    start = max(0.0, units[i]["start"] - min(0.2, max(0.0, gap_before(i)) / 2))
    end = units[j]["end"] + min(0.25, max(0.0, gap_after(j)) / 2)
    text = "".join(u["joiner"] + u["text"] for u in units[i: j + 1])
    text = re.sub(r"\s+", " ", text).strip()
    return {"start": round(start, 3), "end": round(end, 3), "text": text, "confidence": round(conf, 3)}


def select_reference_window(
    speech_meta: dict | None,
    min_s: float = 4.0,
    max_s: float = MAX_REF_S,
    target_s: float = BEST_REF_S,
) -> dict | None:
    """
    Choose the best contiguous stretch of speech to use as the voice reference.

    Prefers windows that start and end at natural pauses, are close to
    target_s long, contain no long internal pause and have high word
    confidence. Low-confidence segments and shorter (≥ MIN_REF_S) windows
    are only used as a last resort. Returns {"start", "end", "text",
    "confidence"} or None (no timed transcript at all).
    """
    if not speech_meta:
        return None
    confident = _ref_units(speech_meta, confident_only=True)
    everything = _ref_units(speech_meta, confident_only=False)
    for units, lo in ((confident, min_s), (everything, min_s), (everything, MIN_REF_S)):
        window = _best_window(units, lo, max_s, target_s)
        if window:
            return window
    return None


# ======================================================================
#  REFERENCE AUDIO PREPARATION
# ======================================================================

def _rms_best_segment(wav: torch.Tensor, sr: int, target_s: float) -> torch.Tensor:
    """Select the highest-energy segment via sliding RMS window."""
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
    window: dict | None = None,
) -> dict:
    """
    Prepare a clean speaker-reference clip for model conditioning.

    window: optional {"start", "end"} (seconds) from select_reference_window —
            cut exactly there. Otherwise the highest-energy window is used.

    Returns {ok, duration, path, message, selection}.
    """
    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        s = data.mean(axis=1)

        if window:
            a = max(0, int(window["start"] * sr))
            b = min(len(s), int(window["end"] * sr))
            s = s[a:b]
            selection = "transcript-aligned"
        else:
            w = _rms_best_segment(torch.from_numpy(s).unsqueeze(0), sr, target_s)
            w = _gentle_trim(w, sr, top_db=30.0)
            s = w.squeeze(0).numpy()
            selection = "energy-window"

        # 60 Hz high-pass — removes microphone handling rumble
        sos = sp.butter(2, min(60.0 / (sr / 2), 0.99), btype="highpass", output="sos")
        s = sp.sosfilt(sos, s.astype(np.float64)).astype(np.float32)

        # Peak normalisation to -8 dBFS
        pk = float(np.abs(s).max()) if len(s) else 0.0
        if pk > 1e-6:
            s = s * (10 ** (-8 / 20) / pk)

        dur = len(s) / sr
        sf.write(out_path, s, sr, subtype="PCM_16")

        if dur < MIN_REF_S:
            return {
                "ok": False, "duration": dur, "path": out_path, "selection": selection,
                "message": (
                    f"Reference clip is only {dur:.1f}s — need at least {MIN_REF_S}s of "
                    "clear speech. Please use a video with more speech content."
                ),
            }
        return {"ok": True, "duration": dur, "path": out_path, "message": "", "selection": selection}

    except Exception as exc:
        logger.warning("Reference preparation failed: %s", exc)
        return {"ok": False, "duration": 0.0, "path": audio_path, "message": str(exc), "selection": "none"}


def transcribe_reference(ref_path: str, source_lang: str | None = None) -> str:
    """Transcribe the reference clip (fallback when no aligned transcript exists)."""
    try:
        from services.transcribe import transcribe_text
        text = transcribe_text(ref_path, source_lang)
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

    Returns f0, pitch_range, duration, voiced_fraction, presentation,
    presentation_confidence and presentation_note.
    NOTE: The presentation label is an uncertain acoustic estimate only and
          is NOT used to select a preset voice.
    """
    try:
        import librosa

        y, sr = librosa.load(audio_path, sr=16_000, mono=True)
        dur = float(len(y) / sr)

        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=65, fmax=400, sr=sr, frame_length=2048, hop_length=256,
        )
        valid = voiced_flag & ~np.isnan(f0) & (voiced_probs >= 0.25)
        v_f0 = f0[valid]

        if len(v_f0) >= 4:
            med_f0 = float(np.median(v_f0))
            f0_range = float(np.percentile(v_f0, 90) - np.percentile(v_f0, 10))
            voiced_frac = float(valid.sum() / len(valid))
        else:
            med_f0, f0_range, voiced_frac = 125.0, 40.0, 0.5

        if med_f0 >= 185:
            presentation, conf = "higher-pitched", min(0.90, 0.70 + (med_f0 - 185) / 150)
        elif med_f0 <= 130:
            presentation, conf = "lower-pitched", min(0.90, 0.70 + (130 - med_f0) / 80)
        else:
            presentation, conf = "mid-range", 0.55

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
            "f0": 125.0, "pitch_range": 40.0, "voiced_fraction": 0.5, "duration": 0.0,
            "presentation": "unknown", "presentation_confidence": 0.0,
            "presentation_note": "Analysis unavailable.",
        }


# ======================================================================
#  TEXT CHUNKING
# ======================================================================

_SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:،、])\s+")


def _hard_wrap(piece: str, max_chars: int) -> list[str]:
    """Split an over-long sentence at clause marks, then at spaces."""
    if len(piece) <= max_chars:
        return [piece]
    out, cur = [], ""
    for part in _CLAUSE_SPLIT.split(piece):
        for word in ([part] if len(part) <= max_chars else part.split(" ")):
            if cur and len(cur) + 1 + len(word) > max_chars:
                out.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip() if cur else word
    if cur:
        out.append(cur)
    return out


def _split_text(text: str, max_chars: int = CHUNK_CHAR_LIMIT) -> list[str]:
    """Split translated text into synthesis-friendly chunks (sentence-aligned)."""
    pieces: list[str] = []
    for sent in _SENT_SPLIT.split(text.strip()):
        sent = sent.strip()
        if sent:
            pieces.extend(_hard_wrap(sent, max_chars))
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip() if cur else p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def _speech_units(text: str) -> int:
    """Script-neutral length: letters, combining marks and digits (no spaces/punctuation)."""
    return sum(1 for ch in text if unicodedata.category(ch)[0] in ("L", "M", "N"))


def _trim_silence(a: np.ndarray, sr: int, top_db: float = 40.0, pad_s: float = 0.05) -> np.ndarray:
    """Trim leading/trailing silence from a synthesized chunk."""
    frame = max(1, int(sr * 0.02))
    n = len(a) // frame
    if n < 4:
        return a
    rms = np.sqrt(np.mean(a[: n * frame].reshape(n, frame) ** 2, axis=1))
    db = 20 * np.log10(rms + 1e-9)
    keep = np.where(db >= db.max() - top_db)[0]
    if not len(keep):
        return a
    pad = int(pad_s * sr)
    return a[max(0, keep[0] * frame - pad): min(len(a), (keep[-1] + 1) * frame + pad)]


def _join_segments(segs: list[np.ndarray], sr: int, gap_s: float = SENTENCE_GAP_S) -> np.ndarray:
    """Join chunks with 10 ms edge fades and a short pause between them."""
    if not segs:
        return np.zeros(0, dtype=np.float32)
    fade = int(sr * 0.01)
    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    out = []
    for k, s in enumerate(segs):
        s = s.astype(np.float32).copy()
        if len(s) > 2 * fade:
            s[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            s[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        out.append(s)
        if k < len(segs) - 1:
            out.append(gap)
    return np.concatenate(out)


# ======================================================================
#  SPEAKER VOICES  (one cloned voice per person)
# ======================================================================

class SpeakerVoice:
    """Everything needed to speak in one person's cloned voice."""

    def __init__(self, speaker: int, ref_path: str, ref_text: str | None, info: dict):
        self.speaker = speaker
        self.ref_path = ref_path
        self.ref_text = ref_text or ""
        self.info = info
        self.conds = None            # Chatterbox speaker conditionals
        self.f5: dict | None = None  # IndicF5 reference audio / text / speaking rate


def _chatterbox_params(cross_lingual: bool) -> dict:
    """
    Tunables (env): CHATTERBOX_EXAGGERATION (0.5), CHATTERBOX_CFG_WEIGHT (0.5),
    CHATTERBOX_CROSS_LINGUAL_CFG (0.3 — used when the reference is in another
    language; lower = less source-language accent), CHATTERBOX_TEMPERATURE (0.8).
    """
    return {
        "exaggeration": _env_float("CHATTERBOX_EXAGGERATION", 0.5),
        "cfg_weight": (_env_float("CHATTERBOX_CROSS_LINGUAL_CFG", 0.3) if cross_lingual
                       else _env_float("CHATTERBOX_CFG_WEIGHT", 0.5)),
        "temperature": _env_float("CHATTERBOX_TEMPERATURE", 0.8),
    }


def _chatterbox_prepare(model, voice: SpeakerVoice, params: dict) -> None:
    model.prepare_conditionals(voice.ref_path, exaggeration=params["exaggeration"])
    voice.conds = model.conds


def _chatterbox_speak(model, voice: SpeakerVoice, text: str, lang_code: str, params: dict) -> np.ndarray:
    if voice.conds is not None:
        model.conds = voice.conds          # switch to this person's voice
    segs = []
    for chunk in _split_text(text):
        try:
            w = model.generate(chunk, language_id=lang_code, **params)
        except TypeError:   # English-only ChatterboxTTS has no language_id
            w = model.generate(chunk, **params)
        arr = (w.squeeze(0) if w.dim() > 1 else w).detach().cpu().numpy().astype(np.float32)
        segs.append(_trim_silence(arr, model.sr))
    return _join_segments(segs, model.sr)


def _indicf5_prepare(utils_infer, voice: SpeakerVoice) -> None:
    # f5_tts print()s the (Indic-script) reference text; on Windows with a
    # redirected/cp1252 stdout that raises UnicodeEncodeError. Capture it.
    with contextlib.redirect_stdout(io.StringIO()):
        ref_audio_path, ref_text_p = utils_infer.preprocess_ref_audio_text(
            voice.ref_path, voice.ref_text or "", show_info=logger.debug)
    audio, sr = torchaudio.load(ref_audio_path)
    ref_sec = audio.shape[-1] / sr
    units = _speech_units(ref_text_p)
    rate = float(np.clip(units / ref_sec, 8.0, 22.0)) if units >= 5 and ref_sec > 0 else 13.0
    voice.f5 = {"audio": audio, "sr": sr, "ref_text": ref_text_p, "ref_sec": ref_sec, "units": units, "rate": rate}


def _indicf5_speak(engine, utils_infer, voice: SpeakerVoice, text: str,
                   target_s: float | None = None) -> tuple[np.ndarray, int, dict]:
    """
    Each chunk's duration = (chunk speech units) / (speaker's units-per-second
    in the reference) x pace; pace nudges the line towards target_s (the
    original line's duration), clamped to +/-15 % so speech stays natural.
    Tunables (env): INDICF5_NFE_STEPS (32; e.g. 16 = ~2x faster), INDICF5_CFG_STRENGTH (2.0).
    """
    f5 = voice.f5
    chunks = _split_text(text)
    natural = [max(0.6, _speech_units(c) / f5["rate"]) for c in chunks]
    pace = 1.0
    if target_s and target_s > 0 and sum(natural) > 0:
        pace = float(np.clip(target_s / sum(natural), 0.85, 1.15))
    nfe = int(_env_float("INDICF5_NFE_STEPS", 32))
    cfg = _env_float("INDICF5_CFG_STRENGTH", 2.0)
    segs, sr_out = [], engine.sr
    for chunk, nat in zip(chunks, natural):
        gen_sec = float(min(nat * pace, 22.0))
        with contextlib.redirect_stdout(io.StringIO()):
            wave, sr_out, _ = next(utils_infer.infer_batch_process(
                (f5["audio"], f5["sr"]), f5["ref_text"], [chunk], engine.model, engine.vocoder,
                mel_spec_type="vocos", progress=None, nfe_step=nfe, cfg_strength=cfg,
                fix_duration=f5["ref_sec"] + gen_sec, device="cpu",
            ))
        if wave is None:
            raise RuntimeError(f"IndicF5 produced no audio for chunk: {chunk[:40]}...")
        segs.append(_trim_silence(np.asarray(wave, dtype=np.float32), sr_out))
    params = {"nfe_step": nfe, "cfg_strength": cfg, "speech_rate": round(f5["rate"], 2), "pace": round(pace, 3)}
    return _join_segments(segs, sr_out), sr_out, params


def _synthesize_chatterbox(
    text: str,
    ref_wav: str,
    lang_code: str = "en",
    cross_lingual: bool = False,
) -> tuple[np.ndarray, int, dict]:
    """Synthesize text with Chatterbox conditioned on ref_wav (single voice)."""
    from services.model_router import get_chatterbox

    model = get_chatterbox()
    params = _chatterbox_params(cross_lingual)
    voice = SpeakerVoice(0, ref_wav, "", {})
    _chatterbox_prepare(model, voice, params)       # conditionals computed once, not per chunk
    logger.info("Chatterbox: lang=%s, params=%s", lang_code, params)
    return _chatterbox_speak(model, voice, text, lang_code, params), model.sr, params


def _synthesize_indicf5(
    text: str,
    ref_wav: str,
    ref_text: str,
    lang_code: str,
    target_total_s: float | None = None,
) -> tuple[np.ndarray, int, dict]:
    """Synthesize text with IndicF5 conditioned on ref_wav + its exact transcript (single voice)."""
    from services.model_router import _import_f5, get_indicf5

    engine = get_indicf5()
    utils_infer = _import_f5()[0]
    voice = SpeakerVoice(0, ref_wav, ref_text, {})
    _indicf5_prepare(utils_infer, voice)
    logger.info("IndicF5: lang=%s, ref=%.1fs/%d units -> %.1f units/s",
                lang_code, voice.f5["ref_sec"], voice.f5["units"], voice.f5["rate"])
    return _indicf5_speak(engine, utils_infer, voice, text, target_total_s)


# ======================================================================
#  PER-SPEAKER REFERENCE
# ======================================================================

def _concat_reference(audio_path: str, out_path: str, lines: list[dict]) -> dict:
    """
    Build a reference from several short lines of one speaker (when no single
    stretch of 4 s+ exists): the longest lines, in time order, joined by short
    pauses; the reference text is their transcripts in the same order.
    """
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    s = data.mean(axis=1)
    picked, total = [], 0.0
    for ln in sorted(lines, key=lambda l: l["end"] - l["start"], reverse=True):
        if total >= BEST_REF_S:
            break
        dur = ln["end"] - ln["start"]
        if dur < 0.4 or total + dur > MAX_REF_S:
            continue
        picked.append(ln)
        total += dur + 0.15
    picked.sort(key=lambda l: l["start"])
    gap = np.zeros(int(0.15 * sr), np.float32)
    parts, texts = [], []
    for ln in picked:
        a, b = max(0, int((ln["start"] - 0.05) * sr)), min(len(s), int((ln["end"] + 0.1) * sr))
        parts += [s[a:b], gap]
        texts.append(ln["text"])
    if not parts:
        return {"ok": False, "duration": 0.0, "path": out_path, "message": "no speech for this speaker",
                "selection": "none"}
    clip = np.concatenate(parts[:-1])
    sos = sp.butter(2, min(60.0 / (sr / 2), 0.99), btype="highpass", output="sos")
    clip = sp.sosfilt(sos, clip.astype(np.float64)).astype(np.float32)
    pk = float(np.abs(clip).max()) if len(clip) else 0.0
    if pk > 1e-6:
        clip = clip * (10 ** (-8 / 20) / pk)
    sf.write(out_path, clip, sr, subtype="PCM_16")
    dur = len(clip) / sr
    return {"ok": dur >= 2.0, "duration": dur, "path": out_path, "selection": "joined-lines",
            "text": " ".join(texts), "message": "" if dur >= 2.0 else f"only {dur:.1f}s of speech"}


def _speaker_reference(audio_path: str, out_path: str, lines: list[dict], allow_energy_fallback: bool) -> dict:
    """Pick the clearest stretch of *this* speaker's speech (and its exact transcript)."""
    meta = {"segments": [{"start": l["start"], "end": l["end"], "text": l["text"], "avg_logprob": 0.0,
                          "no_speech_prob": 0.0, "words": l.get("words") or []} for l in lines]}
    window = select_reference_window(meta)
    if window:
        info = prepare_reference(audio_path, out_path, window=window)
        if info["ok"]:
            info.update(text=window["text"], window=[window["start"], window["end"]],
                        confidence=window["confidence"])
            return info
    info = _concat_reference(audio_path, out_path, lines) if lines else {"ok": False, "message": "no lines"}
    if info.get("ok"):
        return info
    if allow_energy_fallback:
        info = prepare_reference(audio_path, out_path, target_s=BEST_REF_S)
        info["text"] = None                      # transcribed later if the model needs it
    return info


# ======================================================================
#  MULTI-SPEAKER DUBBING
# ======================================================================

def dub_script(
    script: list[dict],
    translations: dict,
    reference_audio_path: str,
    target_lang: str,
    source_lang: str | None = None,
) -> dict:
    """
    Voice every translated line of a (multi-speaker) script in the voice of
    the person who said it.

    script: [{"id", "speaker", "start", "end", "text", "words"}] (services.script)
    translations: {line id: translated text}
    reference_audio_path: full-band original speech (ideally the vocals stem)

    Returns {"clips": [{"id", "speaker", "start", "end", "audio", "sr"}], "sr",
             "backend", "is_cloning", "model_version", "fallback_reason",
             "speakers": {speaker: profile}, "synthesis_params"}.
    """
    from services.model_router import (
        ModelBackend, ModelUnavailableError, UnsupportedLanguageError, resolve_backend,
    )

    try:
        backend, is_cloning, model_version, fallback_reason = resolve_backend(target_lang)
    except (UnsupportedLanguageError, ModelUnavailableError) as exc:
        raise RuntimeError(str(exc)) from exc

    speakers = sorted({ln["speaker"] for ln in script})
    talk = {s: sum(ln["end"] - ln["start"] for ln in script if ln["speaker"] == s) for s in speakers}
    voices: dict[int, SpeakerVoice] = {}
    profiles: dict[int, dict] = {}
    tmp_refs: list[str] = []
    cross_lingual = bool(source_lang) and source_lang not in ("auto", target_lang)
    clips: list[dict] = []
    params: dict = {}
    sr = 24000
    try:
        # Most-talking speaker first, so a voice can be borrowed from them if needed
        for spk in sorted(speakers, key=lambda s: -talk[s]):
            lines = [ln for ln in script if ln["speaker"] == spk]
            fd, ref_path = tempfile.mkstemp(suffix=f"_ref_s{spk}.wav", dir=OUTPUTS_DIR)
            os.close(fd)
            tmp_refs.append(ref_path)
            info = _speaker_reference(reference_audio_path, ref_path, lines,
                                      allow_energy_fallback=len(speakers) == 1)
            if not info.get("ok"):
                if voices:      # too little speech to clone this person: use the main speaker's voice
                    main = max(voices, key=lambda s: talk[s])
                    voices[spk] = voices[main]
                    profiles[spk] = {"talk_seconds": round(talk[spk], 1),
                                     "voice": f"borrowed from speaker {main + 1}", "note": info.get("message")}
                    continue
                raise RuntimeError(
                    f"Reference audio is unusable: {info.get('message')} "
                    "Please provide a video with at least 3 seconds of clear, clean speech.")
            voices[spk] = SpeakerVoice(spk, info["path"], info.get("text"), info)
            prof = analyze_speaker(info["path"])
            prof.update(talk_seconds=round(talk[spk], 1), voice="cloned", ref_duration=round(info["duration"], 2),
                        ref_selection=info.get("selection"), ref_window=info.get("window"),
                        ref_confidence=info.get("confidence"))
            profiles[spk] = prof

        unique = list({id(v): v for v in voices.values()}.values())
        if backend == ModelBackend.CHATTERBOX:
            from services.model_router import get_chatterbox
            model = get_chatterbox()
            params = _chatterbox_params(cross_lingual)
            for v in unique:
                _chatterbox_prepare(model, v, params)
            sr = model.sr
            for ln in script:
                text = (translations.get(ln["id"]) or "").strip()
                if text:
                    audio = _chatterbox_speak(model, voices[ln["speaker"]], text, target_lang, params)
                    clips.append({**{k: ln[k] for k in ("id", "speaker", "start", "end")}, "audio": audio, "sr": sr})
        elif backend == ModelBackend.INDICF5:
            from services.model_router import _import_f5, get_indicf5
            engine = get_indicf5()
            utils_infer = _import_f5()[0]
            for v in unique:
                if not v.ref_text:
                    v.ref_text = transcribe_reference(v.ref_path, source_lang)
                _indicf5_prepare(utils_infer, v)
            sr = engine.sr
            for ln in script:
                text = (translations.get(ln["id"]) or "").strip()
                if text:
                    audio, sr, params = _indicf5_speak(engine, utils_infer, voices[ln["speaker"]], text,
                                                       target_s=ln["end"] - ln["start"])
                    clips.append({**{k: ln[k] for k in ("id", "speaker", "start", "end")}, "audio": audio, "sr": sr})
        else:
            raise RuntimeError(f"Unknown backend: {backend}")
    finally:
        for p in tmp_refs:
            try:
                os.remove(p)
            except OSError:
                pass

    for c in clips:
        if c["audio"] is None or len(c["audio"]) == 0 or not np.isfinite(c["audio"]).all():
            raise RuntimeError(f"Synthesis produced invalid audio for line {c['id']}.")
    logger.info("Dubbed %d line(s) for %d speaker(s) with %s.", len(clips), len(speakers), backend.value)
    return {
        "clips": clips, "sr": sr, "backend": backend.value, "is_cloning": is_cloning,
        "model_version": model_version, "fallback_reason": fallback_reason,
        "speakers": profiles, "synthesis_params": params,
    }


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
    """Simple integrated-loudness normalisation (approximation of EBU R128)."""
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
    """Loudness normalisation then peak limiting — no EQ, reverb or upsampling."""
    audio = _lufs_normalize(audio, sr, target_lufs=-18.0)
    return _peak_normalize(audio, target_db=-1.0)


def _legacy_mastering_chain(wav_path: str, src_sr: int, out_wav_path: str) -> str:
    """
    Legacy VoxAI DSP mastering chain preserved for A/B comparison.
    DISABLED by default. Enable with ECHORA_MASTERING=1.
    """
    raw, _ = sf.read(wav_path, dtype="float32")
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    s = raw.astype(np.float32)

    logger.info("[Legacy Mastering] Bass restoration")
    sos_ls = sp.butter(4, min(300.0 / (src_sr / 2), 0.99), btype="low", output="sos")
    bass = sp.sosfilt(sos_ls, s.astype(np.float64))
    s = (s.astype(np.float64) + (10 ** (10.0 / 20) - 1.0) * bass).astype(np.float32)

    logger.info("[Legacy Mastering] Upsample to 48kHz")
    s = sp.resample(s, int(len(s) * 48000 / src_sr)).astype(np.float32)
    src_sr = 48000

    s = _lufs_normalize(s, src_sr, target_lufs=-16.0)
    s = _peak_normalize(s, target_db=-1.0)
    sf.write(out_wav_path, s, src_sr, subtype="PCM_16")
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
    source_lang: str | None = None,
) -> tuple[str, dict]:
    """
    Synthesize target-language speech in the original speaker's voice.

    reference_audio_path should be full-band audio of the original speech
    (ideally the separated vocals stem). speech_meta (from transcribe()) is
    used to cut a transcript-aligned reference clip.

    Returns (output_wav_path, profile_dict).
    """
    from services.model_router import (
        ModelBackend, ModelUnavailableError, UnsupportedLanguageError, resolve_backend,
    )

    if output_wav is None:
        fd, output_wav = tempfile.mkstemp(suffix="_dubbed.wav", dir=OUTPUTS_DIR)
        os.close(fd)

    profile: dict[str, Any] = {
        "backend": "none", "is_cloning": False, "model_version": "",
        "fallback_used": False, "fallback_reason": None,
    }

    # ── 1. Reference clip ─────────────────────────────────────────────────────
    window = select_reference_window(speech_meta)
    ref_out = output_wav + ".ref.wav"
    ref_info = prepare_reference(reference_audio_path, ref_out, target_s=BEST_REF_S, window=window)
    if window and not ref_info["ok"]:
        window = None
        ref_info = prepare_reference(reference_audio_path, ref_out, target_s=BEST_REF_S)
    if not ref_info["ok"]:
        raise RuntimeError(
            f"Reference audio is unusable: {ref_info['message']} "
            "Please provide a video with at least 3 seconds of clear, clean speech."
        )
    speaker_wav = ref_info["path"]
    profile["ref_duration"] = round(ref_info["duration"], 2)
    profile["ref_selection"] = ref_info.get("selection")
    if window:
        profile["ref_window"] = [window["start"], window["end"]]
        profile["ref_confidence"] = window["confidence"]

    # ── 2. Acoustic analysis (informational) ──────────────────────────────────
    profile.update(analyze_speaker(speaker_wav, speech_meta=speech_meta))

    # ── 3. Resolve model backend ──────────────────────────────────────────────
    try:
        backend, is_cloning, model_version, fallback_reason = resolve_backend(target_lang)
    except (UnsupportedLanguageError, ModelUnavailableError) as exc:
        raise RuntimeError(str(exc)) from exc
    profile.update(backend=backend.value, is_cloning=is_cloning, model_version=model_version)
    if fallback_reason:
        profile.update(fallback_used=True, fallback_reason=fallback_reason)

    cross_lingual = bool(source_lang) and source_lang not in ("auto", target_lang)
    target_total = (speech_meta or {}).get("speech_duration") or None

    # ── 4. Synthesize ─────────────────────────────────────────────────────────
    raw_wav = output_wav + ".raw.wav"
    try:
        if backend == ModelBackend.CHATTERBOX:
            audio, sr, params = _synthesize_chatterbox(text, speaker_wav, target_lang, cross_lingual)
        elif backend == ModelBackend.INDICF5:
            ref_text = window["text"] if window else transcribe_reference(speaker_wav, source_lang)
            profile["ref_transcript"] = ref_text
            audio, sr, params = _synthesize_indicf5(text, speaker_wav, ref_text, target_lang, target_total)
        else:
            raise RuntimeError(f"Unknown backend: {backend}")
        profile["synthesis_params"] = params

        if audio is None or len(audio) == 0:
            raise RuntimeError("Synthesis produced empty audio.")
        if not np.isfinite(audio).all():
            raise RuntimeError("Synthesis produced non-finite audio samples.")

        sf.write(raw_wav, audio, sr)
        logger.info("Raw synthesis: %.1fs @ %d Hz", len(audio) / sr, sr)

        # ── 5. Conservative post-processing ───────────────────────────────────
        if ENABLE_MASTERING:
            _legacy_mastering_chain(raw_wav, sr, output_wav)
        else:
            sf.write(output_wav, conservative_post_process(audio, sr), sr, subtype="PCM_16")
    finally:
        for p in (ref_out, raw_wav):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    logger.info(
        "clone_and_speak complete → '%s' (backend=%s, is_cloning=%s, ref=%s %.1fs)",
        output_wav, profile["backend"], profile["is_cloning"], profile["ref_selection"], profile["ref_duration"],
    )
    return output_wav, profile
