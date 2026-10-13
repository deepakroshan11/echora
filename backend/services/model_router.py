"""
services/model_router.py — Echora Model-Routing Layer

Maps supported target language codes to verified synthesis model configurations.
Models are loaded lazily and cached — never re-initialized per request.
A thread lock prevents duplicate concurrent initialization.

Supported routes:
  en          → Chatterbox (ResembleAI, zero-shot cross-lingual, MIT licensed)
  ta/hi/te/
  kn/ml/mr    → IndicF5 (AI4Bharat, zero-shot Indian-language TTS, MIT licensed)
               Fallback: Chatterbox (labelled as non-cloning fallback)

Fallback policy:
  - Fallback to a preset voice is NEVER done silently.
  - If IndicF5 is unavailable, the route is marked UNAVAILABLE and the caller
    must surface a clear error to the user.
  - An opt-in Chatterbox fallback (cross-lingual, lower quality) is available
    but must be explicitly requested via ECHORA_INDIC_FALLBACK=chatterbox env var.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("echora.model_router")

# ── Environment toggles ────────────────────────────────────────────────────────
# Set ECHORA_INDIC_FALLBACK=chatterbox to allow Chatterbox as an explicit,
# labelled fallback for Indian languages when IndicF5 is unavailable.
INDIC_FALLBACK_MODE = os.environ.get("ECHORA_INDIC_FALLBACK", "none").strip().lower()

# Local cache dirs (override via env)
CHATTERBOX_LOCAL = os.environ.get(
    "CHATTERBOX_LOCAL",
    str(Path.home() / ".cache" / "huggingface" / "hub" /
        "models--ResembleAI--chatterbox" / "snapshots" /
        "05e904af2b5c7f8e482687a9d7336c5c824467d9"),
)
INDICF5_LOCAL = os.environ.get(
    "INDICF5_LOCAL",
    str(Path.home() / ".cache" / "huggingface" / "hub" / "models--ai4bharat--IndicF5"),
)


class ModelBackend(str, Enum):
    CHATTERBOX = "chatterbox"
    INDICF5 = "indicf5"
    EDGE_TTS = "edge_tts"      # preset voice — NOT a cloning model
    UNAVAILABLE = "unavailable"


@dataclass
class RouteConfig:
    """Describes how to synthesize speech for one target language."""
    lang_code: str
    backend: ModelBackend
    is_cloning: bool           # True only when the original speaker reference is used
    fallback_backend: ModelBackend | None = None
    fallback_is_cloning: bool = False
    notes: str = ""


# ── Verified language routing table ───────────────────────────────────────────
# Each entry documents exactly what the model can do and whether it constitutes
# genuine cross-lingual voice conditioning on the original speaker's reference.
#
# IndicF5 documented languages (ai4bharat/IndicF5 README, verified 2025-10):
#   Assamese (as), Bengali (bn), Gujarati (gu), Hindi (hi), Kannada (kn),
#   Maithili (mai), Malayalam (ml), Marathi (mr), Odia (or), Punjabi (pa),
#   Sanskrit (sa), Sindhi (sd), Tamil (ta), Telugu (te), Urdu (ur)
#
# Chatterbox documented languages (resemble-ai/chatterbox README, verified 2025-10):
#   English — primary. Cross-lingual zero-shot is possible for many scripts but
#   official quality guarantees apply only to English.

LANGUAGE_ROUTES: dict[str, RouteConfig] = {
    "en": RouteConfig(
        lang_code="en",
        backend=ModelBackend.CHATTERBOX,
        is_cloning=True,
        notes="Chatterbox zero-shot — reference audio directly conditions generation.",
    ),
    "ta": RouteConfig(
        lang_code="ta",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Tamil — reference audio + reference transcript required.",
    ),
    "hi": RouteConfig(
        lang_code="hi",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Hindi.",
    ),
    "te": RouteConfig(
        lang_code="te",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Telugu.",
    ),
    "kn": RouteConfig(
        lang_code="kn",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Kannada.",
    ),
    "ml": RouteConfig(
        lang_code="ml",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Malayalam.",
    ),
    "mr": RouteConfig(
        lang_code="mr",
        backend=ModelBackend.INDICF5,
        is_cloning=True,
        notes="IndicF5 zero-shot Marathi.",
    ),
}

# ── Model state tracking ───────────────────────────────────────────────────────
@dataclass
class ModelState:
    initialized: bool = False
    available: bool = False
    model: Any = None
    error: str = ""
    version: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)


_chatterbox_state = ModelState()
_indicf5_state = ModelState()


# ── Chatterbox loader ──────────────────────────────────────────────────────────

def _load_chatterbox() -> ModelState:
    global _chatterbox_state
    with _chatterbox_state.lock:
        if _chatterbox_state.initialized:
            return _chatterbox_state
        try:
            import perth
            if getattr(perth, "PerthImplicitWatermarker", None) is None:
                perth.PerthImplicitWatermarker = getattr(perth, "DummyWatermarker", None)

            from chatterbox.tts import ChatterboxTTS
            local = Path(CHATTERBOX_LOCAL)
            if local.exists():
                logger.info("Loading Chatterbox from local cache: %s", local)
                model = ChatterboxTTS.from_local(local, device="cpu")
            else:
                logger.info("Downloading Chatterbox from HuggingFace Hub…")
                model = ChatterboxTTS.from_pretrained(device="cpu")

            _chatterbox_state.model = model
            _chatterbox_state.available = True
            _chatterbox_state.version = "ResembleAI/chatterbox"
            logger.info("Chatterbox ready (sr=%d).", model.sr)
        except Exception as exc:
            _chatterbox_state.error = str(exc)
            logger.error("Chatterbox init failed: %s", exc)
        finally:
            _chatterbox_state.initialized = True
    return _chatterbox_state


# ── IndicF5 loader ─────────────────────────────────────────────────────────────

def _load_indicf5() -> ModelState:
    global _indicf5_state
    with _indicf5_state.lock:
        if _indicf5_state.initialized:
            return _indicf5_state
        try:
            # IndicF5 requires: transformers, torch, soundfile
            # Model card: https://huggingface.co/ai4bharat/IndicF5
            from transformers import pipeline as hf_pipeline
            import torch

            device = 0 if torch.cuda.is_available() else -1
            local = Path(INDICF5_LOCAL)

            if local.exists():
                model_id = str(local)
                logger.info("Loading IndicF5 from local cache: %s", model_id)
            else:
                model_id = "ai4bharat/IndicF5"
                logger.info("Downloading IndicF5 from HuggingFace Hub: %s", model_id)

            # IndicF5 is a text-to-speech pipeline that accepts reference audio
            pipe = hf_pipeline(
                "text-to-speech",
                model=model_id,
                device=device,
            )
            _indicf5_state.model = pipe
            _indicf5_state.available = True
            _indicf5_state.version = model_id
            logger.info("IndicF5 ready (device=%s).", "cuda" if device == 0 else "cpu")
        except ImportError as exc:
            _indicf5_state.error = (
                f"IndicF5 dependency missing: {exc}. "
                "Install: pip install transformers>=4.40.0"
            )
            logger.error("IndicF5 import failed: %s", exc)
        except Exception as exc:
            _indicf5_state.error = str(exc)
            logger.error("IndicF5 init failed: %s", exc)
        finally:
            _indicf5_state.initialized = True
    return _indicf5_state


# ── Public API ─────────────────────────────────────────────────────────────────

class UnsupportedLanguageError(ValueError):
    """Raised when the target language has no available synthesis route."""
    pass


class ModelUnavailableError(RuntimeError):
    """Raised when the required model failed to initialize."""
    pass


def get_route(lang_code: str) -> RouteConfig:
    """
    Return the RouteConfig for a given BCP-47 language code.
    Raises UnsupportedLanguageError if the language is not in the routing table.
    """
    route = LANGUAGE_ROUTES.get(lang_code)
    if route is None:
        supported = sorted(LANGUAGE_ROUTES.keys())
        raise UnsupportedLanguageError(
            f"Language '{lang_code}' is not supported for voice cloning. "
            f"Supported languages: {supported}"
        )
    return route


def get_chatterbox():
    """Return the initialized Chatterbox model or raise ModelUnavailableError."""
    state = _load_chatterbox()
    if not state.available:
        raise ModelUnavailableError(
            f"Chatterbox TTS is not available: {state.error}. "
            "Check that chatterbox-tts is installed and the model can be downloaded."
        )
    return state.model


def get_indicf5():
    """Return the initialized IndicF5 pipeline or raise ModelUnavailableError."""
    state = _load_indicf5()
    if not state.available:
        raise ModelUnavailableError(
            f"IndicF5 TTS is not available: {state.error}. "
            "Install transformers>=4.40.0 and ensure ai4bharat/IndicF5 can be downloaded. "
            "Set ECHORA_INDIC_FALLBACK=chatterbox to use Chatterbox as an explicitly "
            "labelled non-identity fallback."
        )
    return state.model


def resolve_backend(lang_code: str) -> tuple[ModelBackend, bool, str]:
    """
    Resolve which backend to actually use for a target language, considering
    model availability and fallback policy.

    Returns:
        (backend, is_cloning, model_version_string)

    Raises:
        UnsupportedLanguageError — language not in routing table
        ModelUnavailableError    — required model unavailable and no allowed fallback
    """
    route = get_route(lang_code)

    if route.backend == ModelBackend.CHATTERBOX:
        cb_state = _load_chatterbox()
        if cb_state.available:
            return ModelBackend.CHATTERBOX, True, cb_state.version
        raise ModelUnavailableError(
            f"Chatterbox is unavailable for language '{lang_code}': {cb_state.error}"
        )

    if route.backend == ModelBackend.INDICF5:
        ind_state = _load_indicf5()
        if ind_state.available:
            return ModelBackend.INDICF5, True, ind_state.version

        # IndicF5 unavailable — check fallback policy
        try:
            from dotenv import load_dotenv
            load_dotenv(override=True)
        except Exception:
            pass
        fallback_mode = os.environ.get("ECHORA_INDIC_FALLBACK", INDIC_FALLBACK_MODE).strip().lower()
        if fallback_mode == "chatterbox":
            cb_state = _load_chatterbox()
            if cb_state.available:
                logger.warning(
                    "IndicF5 unavailable for '%s'. Using Chatterbox as explicit "
                    "non-identity fallback (ECHORA_INDIC_FALLBACK=chatterbox). "
                    "Output will NOT match the original speaker's voice identity.",
                    lang_code,
                )
                return ModelBackend.CHATTERBOX, False, cb_state.version
            raise ModelUnavailableError(
                f"Both IndicF5 and Chatterbox (fallback) are unavailable for '{lang_code}'."
            )

        raise ModelUnavailableError(
            f"IndicF5 is unavailable for language '{lang_code}': {ind_state.error}. "
            "Set ECHORA_INDIC_FALLBACK=chatterbox to use a labelled Chatterbox fallback, "
            "or fix the IndicF5 installation."
        )

    raise ModelUnavailableError(f"No usable backend for language '{lang_code}'.")


def get_model_status() -> dict:
    """Return a dict describing the current readiness of all models."""
    cb = _chatterbox_state
    ind = _indicf5_state
    return {
        "chatterbox": {
            "initialized": cb.initialized,
            "available": cb.available,
            "version": cb.version,
            "error": cb.error or None,
        },
        "indicf5": {
            "initialized": ind.initialized,
            "available": ind.available,
            "version": ind.version,
            "error": ind.error or None,
        },
        "indic_fallback_mode": INDIC_FALLBACK_MODE,
        "routes": {
            code: {
                "backend": cfg.backend.value,
                "is_cloning": cfg.is_cloning,
                "notes": cfg.notes,
            }
            for code, cfg in LANGUAGE_ROUTES.items()
        },
    }
