"""
services/separate.py — split the original soundtrack into voice + background.

Why
  * Voice cloning copies everything in the reference clip. Background music,
    crowd noise or room echo in the reference leaks into the cloned voice and
    makes it sound less like the speaker.
  * Without separation the dub replaces the *whole* soundtrack, so the
    video's music and ambience disappear.

With Demucs (htdemucs) we get a clean "vocals" stem for the voice reference
and for Whisper, and a "background" stem that is mixed back under the dub.

Environment
  ECHORA_SEPARATE_VOCALS  auto | 1 | 0    (default auto = use it if demucs is installed)
  ECHORA_DEMUCS_MODEL     Demucs model name (default htdemucs)

The model is loaded per job and released afterwards to keep RAM free for the
TTS models (the pipeline targets ~8 GB CPU-only machines).
"""
from __future__ import annotations

import gc
import importlib.util
import logging
import os

import numpy as np

logger = logging.getLogger("echora.separate")

DEMUCS_MODEL = os.environ.get("ECHORA_DEMUCS_MODEL", "htdemucs").strip()


def _mode() -> str:
    return os.environ.get("ECHORA_SEPARATE_VOCALS", "auto").strip().lower()


def is_available() -> bool:
    return importlib.util.find_spec("demucs") is not None


def is_enabled() -> bool:
    mode = _mode()
    if mode in ("0", "false", "off", "no", "none"):
        return False
    if mode in ("1", "true", "on", "yes"):
        return True
    return is_available()


def separate_vocals(audio_path: str, out_dir: str, stem: str) -> dict | None:
    """
    Separate audio_path (any sample rate / channel count) into vocals and background.

    Returns {"vocals": path, "background": path, "model": name, "sr": int}
    or None if separation is disabled/unavailable/failed (the pipeline then
    continues with the unseparated audio).
    """
    if not is_enabled():
        return None
    if not is_available():
        logger.warning("ECHORA_SEPARATE_VOCALS=1 but demucs is not installed — skipping separation.")
        return None

    model = None
    try:
        import soundfile as sf
        import torch
        import torchaudio
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        logger.info("Separating vocals with Demucs (%s)…", DEMUCS_MODEL)
        model = get_model(DEMUCS_MODEL)
        model.eval()

        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)   # (frames, ch)
        wav = torch.from_numpy(data.T.copy())                              # (ch, frames)
        if sr != model.samplerate:
            wav = torchaudio.functional.resample(wav, sr, model.samplerate)
            sr = model.samplerate
        if wav.shape[0] == 1:
            wav = wav.repeat(model.audio_channels, 1)
        elif wav.shape[0] > model.audio_channels:
            wav = wav[: model.audio_channels]

        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        with torch.inference_mode():
            sources = apply_model(
                model, ((wav - mean) / std)[None], device="cpu",
                shifts=0, split=True, overlap=0.25, progress=False,
            )[0]
        sources = sources * std + mean                                     # (n_src, ch, frames)

        names = list(model.sources)
        v_idx = names.index("vocals")
        vocals = sources[v_idx]
        background = sources.sum(0) - vocals

        os.makedirs(out_dir, exist_ok=True)
        vocals_path = os.path.join(out_dir, f"{stem}_vocals.wav")
        bg_path = os.path.join(out_dir, f"{stem}_background.wav")
        sf.write(vocals_path, np.clip(vocals.T.numpy(), -1, 1), sr, subtype="PCM_16")
        sf.write(bg_path, np.clip(background.T.numpy(), -1, 1), sr, subtype="PCM_16")
        logger.info("Separation done → vocals='%s', background='%s'", vocals_path, bg_path)
        return {"vocals": vocals_path, "background": bg_path, "model": f"demucs/{DEMUCS_MODEL}", "sr": sr}

    except Exception as exc:
        logger.warning("Vocal separation failed (continuing without it): %s", exc)
        return None
    finally:
        del model
        gc.collect()
