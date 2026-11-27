"""
services/model_router.py — Echora model-routing layer.

Maps each target language to a voice-cloning TTS model. Models are loaded
lazily, cached, and guarded by a lock so concurrent jobs never double-load.

Routes
  en                 → Chatterbox Multilingual (ResembleAI, MIT)
  hi                 → IndicF5 (AI4Bharat, MIT); fallback Chatterbox Multilingual (Hindi)
  ta / te / kn / ml / mr → IndicF5

  Both models are zero-shot cloners: the original speaker's reference clip
  directly conditions the output voice.

Fallback policy
  A fallback is only ever used if the fallback model can actually speak the
  target language. (Previously Tamil/Telugu/… text was handed to the
  English-only Chatterbox model when IndicF5 failed to load, which produced
  unintelligible audio in a voice that did not match the speaker.)
  ECHORA_INDIC_FALLBACK=chatterbox enables the Hindi → Chatterbox fallback.
  For languages Chatterbox cannot speak, a clear error is raised instead.

Memory
  ECHORA_LOW_MEMORY=1 (default) keeps only one TTS model in RAM at a time —
  loading one releases the other. Chatterbox Multilingual needs ~3.5 GB and
  IndicF5 ~1.5 GB; on an 8 GB machine holding both plus Whisper is too much.
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import types
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger("echora.model_router")

# ── Environment toggles ────────────────────────────────────────────────────────
INDIC_FALLBACK_MODE = os.environ.get("ECHORA_INDIC_FALLBACK", "none").strip().lower()

HF_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
CHATTERBOX_LOCAL = os.environ.get("CHATTERBOX_LOCAL", "")
INDICF5_LOCAL = os.environ.get("INDICF5_LOCAL", "")
INDICF5_REPO = "ai4bharat/IndicF5"

CHATTERBOX_MTL_FILES = (
    "ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json",
)
INDICF5_FILES = ("model.safetensors", "checkpoints/vocab.txt")


def _low_memory() -> bool:
    return os.environ.get("ECHORA_LOW_MEMORY", "1").strip() not in ("0", "false", "off")


def _fallback_mode() -> str:
    """Re-read .env so the fallback policy can change without a restart."""
    try:
        from dotenv import load_dotenv
        load_dotenv(override=True)
    except Exception:
        pass
    return os.environ.get("ECHORA_INDIC_FALLBACK", INDIC_FALLBACK_MODE).strip().lower()


class ModelBackend(str, Enum):
    CHATTERBOX = "chatterbox"
    INDICF5 = "indicf5"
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
# IndicF5 (ai4bharat/IndicF5 model card): as, bn, gu, hi, kn, ml, mr, or, pa, ta, te
# Chatterbox Multilingual (chatterbox.mtl_tts.SUPPORTED_LANGUAGES): 23 languages
#   incl. en and hi — but NOT ta / te / kn / ml / mr.

LANGUAGE_ROUTES: dict[str, RouteConfig] = {
    "en": RouteConfig("en", ModelBackend.CHATTERBOX, True,
                      notes="Chatterbox Multilingual zero-shot cloning (English)."),
    "hi": RouteConfig("hi", ModelBackend.INDICF5, True,
                      fallback_backend=ModelBackend.CHATTERBOX, fallback_is_cloning=True,
                      notes="IndicF5 Hindi; Chatterbox Multilingual Hindi as opt-in fallback."),
    "ta": RouteConfig("ta", ModelBackend.INDICF5, True, notes="IndicF5 zero-shot Tamil."),
    "te": RouteConfig("te", ModelBackend.INDICF5, True, notes="IndicF5 zero-shot Telugu."),
    "kn": RouteConfig("kn", ModelBackend.INDICF5, True, notes="IndicF5 zero-shot Kannada."),
    "ml": RouteConfig("ml", ModelBackend.INDICF5, True, notes="IndicF5 zero-shot Malayalam."),
    "mr": RouteConfig("mr", ModelBackend.INDICF5, True, notes="IndicF5 zero-shot Marathi."),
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


def _release(state: ModelState, name: str) -> None:
    """Drop a loaded model so its memory can be reclaimed (it reloads on next use)."""
    with state.lock:
        if state.model is None:
            return
        logger.info("Low-memory mode: releasing %s to make room.", name)
        state.model = None
        state.available = False
        state.initialized = False
        state.error = ""
    gc.collect()


def release_all() -> None:
    """Free every loaded TTS model (low-memory mode, before Whisper runs)."""
    _release(_chatterbox_state, "Chatterbox")
    _release(_indicf5_state, "IndicF5")


def _find_snapshot(repo_dir: str, required: tuple[str, ...]) -> Path | None:
    """Return the newest cached HF snapshot of repo_dir that contains all required files."""
    snaps = HF_HUB_CACHE / repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    candidates = [p for p in snaps.iterdir() if p.is_dir() and all((p / f).exists() for f in required)]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


# ── Chatterbox Multilingual loader ─────────────────────────────────────────────

def _load_chatterbox() -> ModelState:
    if _low_memory() and _indicf5_state.model is not None:
        _release(_indicf5_state, "IndicF5")
    with _chatterbox_state.lock:
        if _chatterbox_state.initialized:
            return _chatterbox_state
        try:
            import perth
            if getattr(perth, "PerthImplicitWatermarker", None) is None:
                perth.PerthImplicitWatermarker = getattr(perth, "DummyWatermarker", None)

            from chatterbox.mtl_tts import ChatterboxMultilingualTTS

            local = Path(CHATTERBOX_LOCAL) if CHATTERBOX_LOCAL else _find_snapshot(
                "models--ResembleAI--chatterbox", CHATTERBOX_MTL_FILES)
            if local and local.exists():
                logger.info("Loading Chatterbox Multilingual from local cache: %s", local)
                model = ChatterboxMultilingualTTS.from_local(local, device="cpu")
            else:
                logger.info("Downloading Chatterbox Multilingual from HuggingFace Hub…")
                model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

            _chatterbox_state.model = model
            _chatterbox_state.available = True
            _chatterbox_state.error = ""
            _chatterbox_state.version = "ResembleAI/chatterbox (multilingual v2)"
            logger.info("Chatterbox Multilingual ready (sr=%d).", model.sr)
        except Exception as exc:
            _chatterbox_state.error = str(exc)
            logger.error("Chatterbox init failed: %s", exc)
        finally:
            # A failed load (e.g. out of memory) is retried by the next job instead of
            # being remembered until the server restarts.
            _chatterbox_state.initialized = _chatterbox_state.available
            if not _chatterbox_state.available:
                gc.collect()
    return _chatterbox_state


# ── IndicF5 loader ─────────────────────────────────────────────────────────────

class IndicF5Engine:
    """IndicF5 weights loaded into the f5_tts CFM/DiT + Vocos classes."""
    sr = 24_000
    hop_length = 256

    def __init__(self, model, vocoder, snapshot: Path):
        self.model = model
        self.vocoder = vocoder
        self.snapshot = snapshot


def _import_f5():
    """
    Import the f5_tts inference pieces.

    f5_tts.model/__init__ also imports the *training* Trainer, which drags in
    wandb / datasets / accelerate (and a numpy-2-only pyarrow). Inference
    never touches it, so a placeholder module is registered first.
    """
    if "f5_tts.model.trainer" not in sys.modules:
        stub = types.ModuleType("f5_tts.model.trainer")
        stub.Trainer = None
        sys.modules["f5_tts.model.trainer"] = stub
    from f5_tts.infer import utils_infer
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer
    return utils_infer, CFM, DiT, get_tokenizer


def _load_indicf5() -> ModelState:
    if _low_memory() and _chatterbox_state.model is not None:
        _release(_chatterbox_state, "Chatterbox")
    with _indicf5_state.lock:
        if _indicf5_state.initialized:
            return _indicf5_state
        try:
            import torch
            from safetensors.torch import load_file

            utils_infer, CFM, DiT, get_tokenizer = _import_f5()

            snap = Path(INDICF5_LOCAL) if INDICF5_LOCAL else _find_snapshot(
                "models--ai4bharat--IndicF5", INDICF5_FILES)
            if snap is None or not snap.exists():
                from huggingface_hub import snapshot_download
                logger.info("Downloading IndicF5 from HuggingFace Hub (gated — needs HF_TOKEN)…")
                snap = Path(snapshot_download(
                    INDICF5_REPO, allow_patterns=["model.safetensors", "checkpoints/vocab.txt", "config.json"],
                    token=os.getenv("HF_TOKEN"),
                ))

            vocab_map, vocab_size = get_tokenizer(str(snap / "checkpoints" / "vocab.txt"), "custom")
            # Architecture = F5-TTS v0 "Base" (what IndicF5 was trained with).
            model = CFM(
                transformer=DiT(
                    dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                    text_mask_padding=False, pe_attn_head=1,
                    text_num_embeds=vocab_size, mel_dim=100,
                ),
                mel_spec_kwargs=dict(
                    n_fft=1024, hop_length=IndicF5Engine.hop_length, win_length=1024,
                    n_mel_channels=100, target_sample_rate=IndicF5Engine.sr, mel_spec_type="vocos",
                ),
                odeint_kwargs=dict(method="euler"),
                vocab_char_map=vocab_map,
            )
            state = load_file(str(snap / "model.safetensors"), device="cpu")
            ema = {k.removeprefix("ema_model._orig_mod."): v for k, v in state.items()
                   if k.startswith("ema_model._orig_mod.")}
            voc = {k.removeprefix("vocoder._orig_mod."): v for k, v in state.items()
                   if k.startswith("vocoder._orig_mod.")}
            missing, unexpected = model.load_state_dict(ema, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"IndicF5 weights do not match the model ({len(missing)} missing, "
                    f"{len(unexpected)} unexpected keys) — f5-tts version mismatch?")
            model.eval()

            vocoder = utils_infer.load_vocoder(vocoder_name="vocos", is_local=False, device="cpu")
            if voc:
                vocoder.load_state_dict(voc, strict=False)
            vocoder.eval()
            del state, ema, voc

            _indicf5_state.model = IndicF5Engine(model, vocoder, snap)
            _indicf5_state.available = True
            _indicf5_state.error = ""
            _indicf5_state.version = INDICF5_REPO
            logger.info("IndicF5 ready (snapshot=%s, device=cpu, torch threads=%d).", snap, torch.get_num_threads())
        except ImportError as exc:
            _indicf5_state.error = (
                f"IndicF5 dependency missing: {exc}. Install with: "
                "pip install --no-deps f5-tts==1.2.0 && pip install vocos x-transformers torchdiffeq "
                "ema-pytorch pydub rjieba"
            )
            logger.error("IndicF5 import failed: %s", exc)
        except Exception as exc:
            _indicf5_state.error = str(exc)
            logger.error("IndicF5 init failed: %s", exc)
        finally:
            # A failed load (e.g. out of memory) is retried by the next job instead of
            # being remembered until the server restarts.
            _indicf5_state.initialized = _indicf5_state.available
            if not _indicf5_state.available:
                gc.collect()
    return _indicf5_state


# ── Public API ─────────────────────────────────────────────────────────────────

class UnsupportedLanguageError(ValueError):
    """Raised when the target language has no available synthesis route."""


class ModelUnavailableError(RuntimeError):
    """Raised when the required model failed to initialize."""


class Resolution(NamedTuple):
    backend: ModelBackend
    is_cloning: bool
    model_version: str
    fallback_reason: str | None = None


def get_route(lang_code: str) -> RouteConfig:
    route = LANGUAGE_ROUTES.get(lang_code)
    if route is None:
        raise UnsupportedLanguageError(
            f"Language '{lang_code}' is not supported for voice cloning. "
            f"Supported languages: {sorted(LANGUAGE_ROUTES)}"
        )
    return route


def get_chatterbox():
    """Return the initialized Chatterbox Multilingual model or raise ModelUnavailableError."""
    state = _load_chatterbox()
    if not state.available:
        raise ModelUnavailableError(
            f"Chatterbox TTS is not available: {state.error}. "
            "Check that chatterbox-tts is installed and the model can be downloaded."
        )
    return state.model


def get_indicf5() -> IndicF5Engine:
    """Return the initialized IndicF5 engine or raise ModelUnavailableError."""
    state = _load_indicf5()
    if not state.available:
        raise ModelUnavailableError(
            f"IndicF5 TTS is not available: {state.error}. "
            "IndicF5 is a gated model: accept its licence at https://huggingface.co/ai4bharat/IndicF5 "
            "and set HF_TOKEN in backend/.env."
        )
    return state.model


def resolve_backend(lang_code: str) -> Resolution:
    """
    Decide which backend to use for a target language.

    Raises UnsupportedLanguageError (unknown language) or ModelUnavailableError
    (required model failed and no usable fallback is allowed).
    """
    route = get_route(lang_code)

    if route.backend == ModelBackend.CHATTERBOX:
        cb = _load_chatterbox()
        if cb.available:
            return Resolution(ModelBackend.CHATTERBOX, True, cb.version)
        raise ModelUnavailableError(f"Chatterbox is unavailable for language '{lang_code}': {cb.error}")

    if route.backend == ModelBackend.INDICF5:
        ind = _load_indicf5()
        if ind.available:
            return Resolution(ModelBackend.INDICF5, True, ind.version)

        if route.fallback_backend == ModelBackend.CHATTERBOX and _fallback_mode() == "chatterbox":
            cb = _load_chatterbox()
            if cb.available:
                reason = (f"IndicF5 unavailable ({ind.error}). Used Chatterbox Multilingual for "
                          f"'{lang_code}' instead — still cloned from the original speaker.")
                logger.warning(reason)
                return Resolution(ModelBackend.CHATTERBOX, route.fallback_is_cloning, cb.version, reason)
            raise ModelUnavailableError(
                f"Both IndicF5 and the Chatterbox fallback are unavailable for '{lang_code}'.")

        hint = (" Set ECHORA_INDIC_FALLBACK=chatterbox to fall back to Chatterbox Multilingual."
                if route.fallback_backend else
                " No other installed model can speak this language, so there is no fallback.")
        raise ModelUnavailableError(f"IndicF5 is unavailable for '{lang_code}': {ind.error}.{hint}")

    raise ModelUnavailableError(f"No usable backend for language '{lang_code}'.")


def get_model_status() -> dict:
    """Readiness of all models (does not trigger loading)."""
    cb, ind = _chatterbox_state, _indicf5_state
    return {
        "chatterbox": {"initialized": cb.initialized, "available": cb.available,
                       "version": cb.version, "error": cb.error or None},
        "indicf5": {"initialized": ind.initialized, "available": ind.available,
                    "version": ind.version, "error": ind.error or None},
        "indic_fallback_mode": INDIC_FALLBACK_MODE,
        "low_memory_mode": _low_memory(),
        "routes": {
            code: {"backend": cfg.backend.value, "is_cloning": cfg.is_cloning,
                   "fallback": cfg.fallback_backend.value if cfg.fallback_backend else None,
                   "notes": cfg.notes}
            for code, cfg in LANGUAGE_ROUTES.items()
        },
    }
