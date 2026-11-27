"""
services/transcribe.py — speech-to-text.

A wrong transcript can only produce a wrong translation, so this is where
most "the dub says something different" problems start.

Models
  * General model — faster-whisper (CTranslate2, int8 on CPU), default
    large-v3-turbo. Used for language detection and for languages without a
    dedicated model.
  * Language-specific fine-tunes — for colloquial Indian-language speech the
    general Whisper models (base, turbo) garble words and even insert random
    Latin-script words. A Whisper model fine-tuned on that language is far
    more accurate. Tamil uses vasista22/whisper-tamil-small by default; any
    language can be overridden with WHISPER_MODEL_<LANG> (e.g.
    WHISPER_MODEL_HI=vasista22/whisper-hindi-small). Hugging Face checkpoints
    are converted to CTranslate2 int8 once and cached.

  If faster-whisper is not installed, or WHISPER_ENGINE=openai, openai-whisper
  is used for everything (no language-specific models).

Environment
  WHISPER_ENGINE        faster | openai               (default: faster)
  WHISPER_MODEL         general model                 (default: large-v3-turbo)
  WHISPER_MODEL_<LANG>  per-language model, "none" to disable (default: ta → vasista22/whisper-tamil-small)
  WHISPER_COMPUTE_TYPE  CTranslate2 compute type      (default: int8)
  WHISPER_BEAM_SIZE     beam size                     (default: 5)
  WHISPER_VAD           1 = Silero VAD pre-filter     (default: 0 — the vocals stem is already clean,
                                                       and VAD cut words off on short clips)
  ECHORA_CT2_CACHE      where converted models go     (default: ~/.cache/echora/ct2)

Only one ASR model is kept in memory at a time.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENGINE = os.environ.get("WHISPER_ENGINE", "faster").strip().lower()
MODEL_SIZE = os.environ.get("WHISPER_MODEL", "large-v3-turbo").strip()
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8").strip()
BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "5"))
CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", os.environ.get("OMP_NUM_THREADS", "4")))
USE_VAD = os.environ.get("WHISPER_VAD", "0").strip() in ("1", "true", "on")
CT2_CACHE = Path(os.environ.get("ECHORA_CT2_CACHE", Path.home() / ".cache" / "echora" / "ct2"))

# Verified on real colloquial Tamil: general models produced garbled text
# with stray English/Portuguese words; the Tamil fine-tunes transcribe it
# cleanly. medium is the most accurate one that converts within ~8 GB RAM
# (large-v2 needs ~12 GB); WHISPER_MODEL_TA=vasista22/whisper-tamil-small is ~3x faster.
DEFAULT_LANG_MODELS = {"ta": "vasista22/whisper-tamil-medium"}

# Retry with higher temperatures only when a segment fails the
# compression-ratio / log-prob checks (standard Whisper fallback).
_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# Languages the UI lets the user pick as the *spoken* language.
SOURCE_LANGUAGES = [
    {"code": "auto", "name": "Auto-detect"},
    {"code": "ta", "name": "Tamil"},
    {"code": "en", "name": "English"},
    {"code": "hi", "name": "Hindi"},
    {"code": "te", "name": "Telugu"},
    {"code": "kn", "name": "Kannada"},
    {"code": "ml", "name": "Malayalam"},
    {"code": "mr", "name": "Marathi"},
    {"code": "bn", "name": "Bengali"},
    {"code": "gu", "name": "Gujarati"},
    {"code": "pa", "name": "Punjabi"},
    {"code": "ur", "name": "Urdu"},
]
SOURCE_LANG_CODES = {lang["code"] for lang in SOURCE_LANGUAGES}

# Below this language-ID probability the auto-detected language is flagged.
LOW_LANG_CONFIDENCE = 0.6
# Pause length that marks a sentence break in unpunctuated transcripts.
SENTENCE_PAUSE_S = 0.7


def lang_model_for(lang: str | None) -> str | None:
    """Model id of the language-specific ASR model for lang, if any."""
    if not lang or ENGINE != "faster":
        return None
    value = os.environ.get(f"WHISPER_MODEL_{lang.upper()}", DEFAULT_LANG_MODELS.get(lang, "")).strip()
    return None if value.lower() in ("", "none", "0", "off") else value


def _ensure_ct2(model_id: str) -> str:
    """Return a CTranslate2 directory for model_id, converting a HF checkpoint once."""
    if Path(model_id).is_dir() and (Path(model_id) / "model.bin").exists():
        return model_id
    if "/" in model_id and model_id.split("/")[0].lower() == "systran":
        return model_id                                   # already CTranslate2 on the Hub
    out = CT2_CACHE / model_id.replace("/", "--")
    if (out / "model.bin").exists() and (out / "tokenizer.json").exists():
        return str(out)

    import ctranslate2
    from huggingface_hub import list_repo_files
    from transformers import WhisperTokenizerFast

    logger.info("Converting %s to CTranslate2 int8 (one-time)…", model_id)
    # transformers otherwise starts a background thread that downloads a second,
    # safetensors copy of .bin checkpoints (another 3–6 GB) while we convert.
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    out.mkdir(parents=True, exist_ok=True)
    try:
        repo_files = set(list_repo_files(model_id))
    except Exception:
        repo_files = set()
    copy = [f for f in ("preprocessor_config.json",) if f in repo_files]
    # float16 + low_cpu_mem_usage halves peak RAM (large-v2 would need ~12 GB in fp32).
    ctranslate2.converters.TransformersConverter(
        model_id, copy_files=copy, load_as_float16=True, low_cpu_mem_usage=True,
    ).convert(str(out), quantization="int8", force=True)
    if not (out / "tokenizer.json").exists():
        WhisperTokenizerFast.from_pretrained(model_id).backend_tokenizer.save(str(out / "tokenizer.json"))
    logger.info("Converted model cached at %s", out)
    if os.environ.get("ECHORA_CT2_PRUNE_SOURCE", "1").strip() != "0":
        _delete_hf_download(model_id)
    return str(out)


def _delete_hf_download(model_id: str) -> None:
    """Remove the original HF download once the int8 copy exists (it is 4–8x larger)."""
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
        hashes = [rev.commit_hash for repo in cache.repos if repo.repo_id == model_id for rev in repo.revisions]
        if hashes:
            strategy = cache.delete_revisions(*hashes)
            logger.info("Freed %s by removing the original %s download.", strategy.expected_freed_size_str, model_id)
            strategy.execute()
    except Exception as exc:
        logger.warning("Could not remove the original %s download: %s", model_id, exc)


# ── Engine adapters — both return the same normalised dict ────────────────────

class _FasterWhisperEngine:
    def __init__(self, model: str, fine_tuned: bool = False):
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper/{model}"
        self.fine_tuned = fine_tuned
        path = _ensure_ct2(model) if fine_tuned else model
        self._m = WhisperModel(path, device="cpu", compute_type=COMPUTE_TYPE, cpu_threads=CPU_THREADS)

    def detect_language(self, audio_path: str) -> tuple[str, float]:
        from faster_whisper import decode_audio

        lang, prob, _ = self._m.detect_language(decode_audio(audio_path, sampling_rate=16000))
        return lang, float(prob)

    def transcribe(self, audio_path: str, language: str | None = None, word_timestamps: bool = True) -> dict:
        segments, info = self._m.transcribe(
            audio_path,
            language=language,
            task="transcribe",
            beam_size=BEAM_SIZE,
            temperature=list(_TEMPERATURES),
            # Not conditioning on previous text stops the repetition loops
            # Whisper falls into on long clips with music or pauses.
            condition_on_previous_text=False,
            vad_filter=USE_VAD,
            vad_parameters={"min_silence_duration_ms": 500} if USE_VAD else None,
            word_timestamps=word_timestamps,
            # Fine-tunes are usually trained without timestamp tokens; asking for
            # them produces bogus segment times. Word timings still come from
            # cross-attention alignment.
            without_timestamps=self.fine_tuned,
        )
        segs = []
        for s in segments:  # generator — decoding happens here
            segs.append({
                "start": float(s.start),
                "end": float(s.end),
                "text": s.text,
                "avg_logprob": float(s.avg_logprob),
                "no_speech_prob": float(s.no_speech_prob),
                "words": [
                    {"start": float(w.start), "end": float(w.end), "word": w.word,
                     "probability": float(w.probability)}
                    for w in (s.words or [])
                ],
            })
        return {
            "text": " ".join(s["text"].strip() for s in segs if s["text"].strip()),
            "language": info.language,
            "language_probability": float(info.language_probability or 0.0),
            "segments": segs,
        }


class _OpenAIWhisperEngine:
    fine_tuned = False

    def __init__(self, size: str):
        import whisper

        size = {"large-v3-turbo": "turbo"}.get(size, size)
        self.name = f"openai-whisper/{size}"
        self._m = whisper.load_model(size)

    def transcribe(self, audio_path: str, language: str | None = None, word_timestamps: bool = True) -> dict:
        r = self._m.transcribe(
            audio_path,
            language=language,
            task="transcribe",
            fp16=False,
            verbose=None,
            temperature=_TEMPERATURES,
            condition_on_previous_text=False,
            word_timestamps=word_timestamps,
        )
        segs = [
            {
                "start": float(s.get("start", 0.0)),
                "end": float(s.get("end", 0.0)),
                "text": s.get("text", ""),
                "avg_logprob": float(s.get("avg_logprob", 0.0)),
                "no_speech_prob": float(s.get("no_speech_prob", 0.0)),
                "words": [
                    {"start": float(w["start"]), "end": float(w["end"]), "word": w["word"],
                     "probability": float(w.get("probability", 1.0))}
                    for w in s.get("words", []) or []
                ],
            }
            for s in r.get("segments", [])
        ]
        return {
            "text": r.get("text", ""),
            "language": r.get("language"),
            "language_probability": 1.0 if language else 0.0,
            "segments": segs,
        }


# ── Model cache (one model at a time) ─────────────────────────────────────────

_model: Any = None          # tests patch this with a mock exposing .transcribe(...)
_model_key: str | None = None
_last_name: str | None = None
_lock = threading.RLock()


def _engine_kind() -> str:
    if ENGINE == "faster":
        try:
            import faster_whisper  # noqa: F401
            return "faster"
        except ImportError:
            logger.warning("faster-whisper not installed — falling back to openai-whisper.")
    return "openai"


def get_model(lang_model: str | None = None):
    """
    Return the ASR engine: the general model (lang_model=None) or a
    language-specific fine-tune. Loads on first use; swaps out whatever
    other ASR model was loaded.
    """
    global _model, _model_key
    key = lang_model or "__general__"
    with _lock:
        if _model is not None and (_model_key in (None, key) or hasattr(_model, "assert_called")):
            return _model
        if _model is not None:
            logger.info("Swapping ASR model %s → %s", _model_key, key)
            _model = None
            gc.collect()
        kind = _engine_kind()
        if lang_model and kind == "faster":
            logger.info("Loading language-specific ASR model %s…", lang_model)
            _model = _FasterWhisperEngine(lang_model, fine_tuned=True)
        else:
            logger.info("Loading ASR model (engine=%s, model=%s)…", kind, MODEL_SIZE)
            _model = _FasterWhisperEngine(MODEL_SIZE) if kind == "faster" else _OpenAIWhisperEngine(MODEL_SIZE)
        _model_key = key
        logger.info("ASR model ready: %s", _model.name)
    return _model


def release_model() -> None:
    """Free the ASR model (low-memory mode does this before loading a TTS model)."""
    global _model, _model_key
    with _lock:
        if _model is not None and not hasattr(_model, "assert_called"):   # keep test mocks
            logger.info("Releasing ASR model to free memory for synthesis.")
            _model, _model_key = None, None
    gc.collect()


def model_name() -> str:
    """Name of the model that produced the most recent transcript."""
    return _last_name or getattr(_model, "name", None) or f"{ENGINE}/{MODEL_SIZE}"


def _normalise_lang(source_lang: str | None) -> str | None:
    return None if source_lang in (None, "", "auto") else source_lang


def _punctuate_pauses(seg: dict) -> str:
    """
    Fine-tuned models often emit no punctuation at all. Mark long pauses as
    sentence breaks so translation and TTS get sentence-sized pieces.
    """
    text = (seg.get("text") or "").strip()
    words = seg.get("words") or []
    if not words or re.search(r"[.!?।॥]", text):
        return text
    out = []
    for k, w in enumerate(words):
        out.append(w["word"])
        if k < len(words) - 1 and words[k + 1]["start"] - w["end"] >= SENTENCE_PAUSE_S:
            out.append(".")
    return re.sub(r"\s+\.", ".", "".join(out)).strip()


# ── Public API ────────────────────────────────────────────────────────────────

def _run(audio_path: str, lang: str | None) -> tuple[dict, Any]:
    """Pick the engine for lang (detecting it first if needed) and transcribe."""
    lang_prob = 1.0 if lang else 0.0
    general = None
    if lang is None:
        general = get_model(None)
        if isinstance(general, _FasterWhisperEngine) and lang_model_for_any():
            lang, lang_prob = general.detect_language(audio_path)
            logger.info("Detected spoken language: %s (p=%.2f)", lang, lang_prob)
            if lang_model_for(lang) is None:
                result = general.transcribe(audio_path, language=lang, word_timestamps=True)
                result["language_probability"] = lang_prob
                return result, general
        else:
            return general.transcribe(audio_path, language=None, word_timestamps=True), general

    special = lang_model_for(lang)
    engine = None
    if special:
        try:
            engine = get_model(special)
        except Exception as exc:
            logger.warning("Could not load %s (%s) — using the general model.", special, exc)
    engine = engine or get_model(None)
    result = engine.transcribe(audio_path, language=lang, word_timestamps=True)
    result["language"] = lang
    result["language_probability"] = lang_prob
    return result, engine


TURN_PAD_S = 0.15   # audio kept around each speaker turn when transcribing turns separately


def _load_16k(audio_path: str):
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _run_turns(audio_path: str, lang: str | None, turns: list[dict]) -> tuple[dict, Any]:
    """
    Transcribe each speaker turn on its own (as WhisperX does with VAD chunks).

    Decoding the whole file across abrupt speaker changes can skip the first
    words of the new speaker (seen on a 2-person reel: a 3 s turn reduced to
    two words). A turn holds one voice, so nothing is dropped and every word
    already belongs to the right person.
    """
    lang_prob = 1.0 if lang else 0.0
    if lang is None:
        general = get_model(None)
        if isinstance(general, _FasterWhisperEngine):
            lang, lang_prob = general.detect_language(audio_path)
            logger.info("Detected spoken language: %s (p=%.2f)", lang, lang_prob)
    special = lang_model_for(lang) if lang else None
    engine = None
    if special:
        try:
            engine = get_model(special)
        except Exception as exc:
            logger.warning("Could not load %s (%s) — using the general model.", special, exc)
    engine = engine or get_model(None)

    audio = _load_16k(audio_path)
    sr = 16000
    segs: list[dict] = []
    for t in sorted(turns, key=lambda t: t["start"]):
        a = max(0, int((t["start"] - TURN_PAD_S) * sr))
        b = min(len(audio), int((t["end"] + TURN_PAD_S) * sr))
        if b - a < int(0.3 * sr):
            continue
        r = engine.transcribe(audio[a:b], language=lang, word_timestamps=True)
        lang = lang or r.get("language")
        off = a / sr
        lo, hi = t["start"] - 0.1, t["end"] + 0.1
        for s in r.get("segments", []) or []:
            words = [{**w, "start": w["start"] + off, "end": w["end"] + off} for w in s.get("words") or []]
            kept = [w for w in words if lo <= (w["start"] + w["end"]) / 2 <= hi]
            if words and not kept:
                continue                       # only a neighbour's word bled in
            text = "".join(w["word"] for w in kept).strip() if words else s.get("text", "")
            segs.append({**s, "start": s["start"] + off, "end": s["end"] + off, "text": text,
                         "words": kept, "speaker": t["speaker"]})
    return {
        "text": " ".join(s["text"].strip() for s in segs if s["text"].strip()),
        "language": lang, "language_probability": lang_prob, "segments": segs,
    }, engine


def lang_model_for_any() -> bool:
    """True if any language-specific model is configured (auto-detect then runs language ID first)."""
    codes = {c["code"] for c in SOURCE_LANGUAGES if c["code"] != "auto"}
    return any(lang_model_for(c) for c in codes)


def transcribe(audio_path: str, source_lang: str = "auto", turns: list[dict] | None = None) -> tuple[str, str, dict]:
    """
    Transcribe audio_path and return (transcript, detected_lang, speech_meta).

    turns: speaker turns from diarization. With two or more speakers every
    turn is transcribed separately (see _run_turns).

    speech_meta:
      speech_start / speech_end / speech_duration (sec)
      language_probability  — 0..1 confidence of language ID (1.0 if given)
      language_forced       — True if the caller specified the language
      segments              — [{start, end, text, avg_logprob, no_speech_prob,
                                words: [{start, end, word, probability}]}]
    """
    global _last_name
    lang = _normalise_lang(source_lang)
    logger.info("Transcribing '%s' (source_lang=%s)…", audio_path, lang or "auto")
    try:
        if turns and len({t["speaker"] for t in turns}) > 1:
            result, engine = _run_turns(audio_path, lang, turns)
        else:
            result, engine = _run(audio_path, lang)
    except Exception as exc:
        raise RuntimeError(f"Whisper transcription failed: {exc}") from exc
    _last_name = getattr(engine, "name", None)

    detected_lang = lang or result.get("language") or "en"
    lang_prob = float(result.get("language_probability", 1.0 if lang else 0.0) or 0.0)
    if not lang and lang_prob and lang_prob < LOW_LANG_CONFIDENCE:
        logger.warning(
            "Low language-ID confidence (%s, p=%.2f). If the transcript looks wrong, "
            "choose the spoken language explicitly.", detected_lang, lang_prob,
        )

    clean_segs = []
    for s in result.get("segments", []) or []:
        seg_text = _punctuate_pauses(s)
        if not seg_text:
            continue
        words = list(s.get("words", []) or [])
        clean_segs.append({
            # Word timings are more precise than segment timings (and segment
            # timings are just the 30 s window for fine-tuned models).
            "start": float(words[0]["start"] if words else s.get("start", 0.0)),
            "end": float(words[-1]["end"] if words else s.get("end", 0.0)),
            "text": seg_text,
            "avg_logprob": float(s.get("avg_logprob", 0.0)),
            "no_speech_prob": float(s.get("no_speech_prob", 0.0)),
            "words": words,
            **({"speaker": s["speaker"]} if "speaker" in s else {}),
        })

    text = " ".join(s["text"] for s in clean_segs).strip() or (result.get("text") or "").strip()
    if not text:
        raise RuntimeError("Whisper returned an empty transcript — check audio quality.")

    if clean_segs:
        first_start = max(0.0, clean_segs[0]["start"])
        last_end = max(first_start, clean_segs[-1]["end"])
        speech_dur = max(0.1, last_end - first_start)
    else:
        first_start = last_end = speech_dur = 0.0

    speech_meta = {
        "speech_start": round(first_start, 3),
        "speech_end": round(last_end, 3),
        "speech_duration": round(speech_dur, 3),
        "language_probability": round(lang_prob, 3),
        "language_forced": bool(lang),
        "segments": clean_segs,
    }

    logger.info(
        "Transcription complete (%s, lang=%s p=%.2f, chars=%d, speech %.2f–%.2fs): %s…",
        _last_name, detected_lang, lang_prob, len(text), first_start, last_end, text[:80],
    )
    return text, detected_lang, speech_meta


def transcribe_text(audio_path: str, source_lang: str | None = None) -> str:
    """Plain transcript of a (short) clip — used for the voice reference fallback."""
    lang = _normalise_lang(source_lang)
    engine = get_model(lang_model_for(lang)) if lang_model_for(lang) else get_model(None)
    result = engine.transcribe(audio_path, language=lang, word_timestamps=False)
    return (result.get("text") or "").strip()
