"""
services/diarize.py — "who spoke when" (speaker diarization). CPU-only, no gated models.

Multi-speaker dubbing needs to know which words belong to which person, so
each person gets their own cloned voice (and their own lip sync).

sherpa-onnx runs the same building blocks as pyannote 3.1:
  * pyannote segmentation-3.0 (MIT) — finds speech and speaker changes,
    including overlapping speech, in sliding 10 s windows
  * WeSpeaker ResNet34-LM speaker embeddings (VoxCeleb) — identity of each piece
  * agglomerative clustering — number of speakers found automatically, or
    fixed when the user says how many people talk
Models are fetched once from Hugging Face mirrors (≈ 32 MB in total).

Like Instagram/YouTube auto-dubbing, overlapping speech is not separated into
two voices: overlap is credited to the speaker who talks longer there.

Environment
  ECHORA_DIARIZATION        auto | 0      (auto = on when sherpa-onnx is installed)
  ECHORA_DIAR_THRESHOLD     clustering threshold (default 0.25 — tuned on Tamil speech: 0.5 merged two
                            different men, 0.2 split one man in two; lower → more speakers)
"""
from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np

logger = logging.getLogger("echora.diarize")

SEGMENTATION = ("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
EMBEDDING = ("csukuangfj/speaker-embedding-models", "wespeaker_en_voxceleb_resnet34_LM.onnx")

MERGE_GAP_S = 0.6          # join same-speaker turns separated by a shorter pause
MIN_SPEAKER_S = 1.0        # a "speaker" with less total speech is treated as a mis-split


def is_available() -> bool:
    return importlib.util.find_spec("sherpa_onnx") is not None


def is_enabled() -> bool:
    return os.environ.get("ECHORA_DIARIZATION", "auto").strip().lower() not in ("0", "off", "false", "none") \
        and is_available()


def clean_turns(turns: list[dict], merge_gap: float = MERGE_GAP_S, min_speaker: float = MIN_SPEAKER_S) -> list[dict]:
    """
    Tidy raw diarization output:
      * speakers re-numbered 0, 1, 2… in order of first appearance
      * a speaker with < min_speaker seconds in total is merged into the
        speaker talking closest in time (usually a false split of one voice)
      * consecutive turns of the same speaker with a short pause are joined
    """
    turns = sorted((dict(t) for t in turns if t["end"] > t["start"]), key=lambda t: t["start"])
    if not turns:
        return []

    totals: dict[int, float] = {}
    for t in turns:
        totals[t["speaker"]] = totals.get(t["speaker"], 0.0) + t["end"] - t["start"]
    keep = {s for s, tot in totals.items() if tot >= min_speaker} or {max(totals, key=totals.get)}
    for t in turns:
        if t["speaker"] not in keep:
            mid = (t["start"] + t["end"]) / 2
            nearest = min((u for u in turns if u["speaker"] in keep),
                          key=lambda u: max(0.0, u["start"] - mid, mid - u["end"]))
            t["speaker"] = nearest["speaker"]

    order: dict[int, int] = {}
    for t in turns:
        order.setdefault(t["speaker"], len(order))
        t["speaker"] = order[t["speaker"]]

    merged: list[dict] = []
    for t in turns:
        if merged and merged[-1]["speaker"] == t["speaker"] and t["start"] - merged[-1]["end"] < merge_gap:
            merged[-1]["end"] = max(merged[-1]["end"], t["end"])
        else:
            merged.append({"start": round(t["start"], 3), "end": round(t["end"], 3), "speaker": t["speaker"]})
    for t in merged:
        t["end"] = round(t["end"], 3)
    return merged


def diarize(audio_path: str, num_speakers: int | None = None) -> list[dict]:
    """
    Return speaker turns [{"start", "end", "speaker"}] (seconds, speaker = 0, 1, …).
    num_speakers fixes the number of speakers (None = automatic).
    """
    import soundfile as sf
    import sherpa_onnx
    from huggingface_hub import hf_hub_download

    samples, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if sr != 16000:
        import librosa
        samples = librosa.resample(samples, orig_sr=sr, target_sr=16000).astype(np.float32)

    threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "4")))
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=hf_hub_download(*SEGMENTATION)),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=hf_hub_download(*EMBEDDING), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=int(num_speakers) if num_speakers else -1,
            threshold=float(os.environ.get("ECHORA_DIAR_THRESHOLD", "0.25")),
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Invalid speaker-diarization configuration.")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)
    result = sd.process(samples).sort_by_start_time()
    raw = [{"start": float(r.start), "end": float(r.end), "speaker": int(r.speaker)} for r in result]
    turns = clean_turns(raw, min_speaker=0.0 if num_speakers else MIN_SPEAKER_S)
    n = len({t["speaker"] for t in turns})
    logger.info("Diarization: %d speaker(s), %d turn(s)", n, len(turns))
    return turns
