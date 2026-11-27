"""
services/lipsync.py — optional lip sync with Wav2Lip (runs on CPU).

Redraws the speaker's mouth so it matches the dubbed speech.

  * Model: Wav2Lip + GAN (Prajwal et al., 2020). The weights are fetched from a
    Hugging Face mirror and verified against a pinned SHA-256 (two independent
    mirrors carry the identical file), then loaded with weights_only=True so
    the checkpoint cannot execute code.
    LICENCE: Wav2Lip is for personal / research / non-commercial use only.
  * Who to sync: short-form videos cut between speakers and other footage
    (film clips, B-roll, listeners) while voices continue. Every face is
    detected (OpenCV YuNet, MIT) and identified (OpenCV SFace, Apache-2.0).
    Each voice (from speaker diarization) is paired with the face whose mouth
    moves while *that* voice is speaking; each paired face is re-rendered with
    its own speaker's dubbed voice, several faces per frame if needed.
    Listeners, B-roll and off-screen voices are left untouched.
    (ECHORA_LIPSYNC_TARGET=largest = just the largest face, single voice.)
  * Shot cuts are detected (colour histograms) so face boxes are never
    smoothed or bridged across a cut.
  * Blending: only the lower (mouth) part of the regenerated 96x96 face is
    pasted back with a feathered mask — the original, sharper eyes and upper
    face are kept.
  * Frames are streamed and encoded straight to H.264 by ffmpeg together with
    the final dubbed audio.

Environment
  WAV2LIP_HF_REPO / WAV2LIP_HF_FILE    weights location (default Nekochu/Wav2Lip, wav2lip_gan.pth)
  WAV2LIP_CHECKPOINT                   local .pth path instead of downloading
  ECHORA_LIPSYNC_TARGET                speaker (default) | largest
  ECHORA_LIPSYNC_MIN_FACE              ignore faces smaller than this fraction of frame height (0.08)
  ECHORA_LIPSYNC_BATCH                 frames per inference batch (16)
"""
from __future__ import annotations

import gc
import hashlib
import logging
import os
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger("echora.lipsync")

WAV2LIP_REPO = os.environ.get("WAV2LIP_HF_REPO", "Nekochu/Wav2Lip")
WAV2LIP_FILE = os.environ.get("WAV2LIP_HF_FILE", "wav2lip_gan.pth")
WAV2LIP_SHA256 = "ca9ab7b7b812c0e80a6e70a5977c545a1e8a365a6c49d5e533023c034d7ac3d8"
YUNET = ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
SFACE = ("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx")
CACHE = Path(os.environ.get("ECHORA_CACHE", Path.home() / ".cache" / "echora"))

IMG_SIZE = 96
MEL_STEP = 16
MIN_FACE = float(os.environ.get("ECHORA_LIPSYNC_MIN_FACE", "0.08"))
BATCH = int(os.environ.get("ECHORA_LIPSYNC_BATCH", "16"))
SAME_PERSON = 0.363        # SFace cosine-similarity threshold for "same identity" (OpenCV reference value)
CUT_DISTANCE = 0.3         # colour-histogram Bhattacharyya distance that marks a shot cut
TALK_MIN = float(os.environ.get("ECHORA_LIPSYNC_TALK_MIN", "4.0"))          # min mouth-activity score
TALK_RATIO_MIN = float(os.environ.get("ECHORA_LIPSYNC_TALK_RATIO", "0.8"))  # min mouth/eye motion ratio


def is_available() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


# ======================================================================
#  WAV2LIP GENERATOR  (architecture of Rudrabha/Wav2Lip models/wav2lip.py)
# ======================================================================

def _build_model():
    import torch
    from torch import nn

    class Conv2d(nn.Module):
        def __init__(self, cin, cout, kernel_size, stride, padding, residual=False):
            super().__init__()
            self.conv_block = nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.BatchNorm2d(cout))
            self.act = nn.ReLU()
            self.residual = residual

        def forward(self, x):
            out = self.conv_block(x)
            if self.residual:
                out = out + x
            return self.act(out)

    class Conv2dTranspose(nn.Module):
        def __init__(self, cin, cout, kernel_size, stride, padding, output_padding=0):
            super().__init__()
            self.conv_block = nn.Sequential(
                nn.ConvTranspose2d(cin, cout, kernel_size, stride, padding, output_padding), nn.BatchNorm2d(cout))
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.conv_block(x))

    def C(*a, **k):
        return Conv2d(*a, **k)

    class Wav2Lip(nn.Module):
        def __init__(self):
            super().__init__()
            self.face_encoder_blocks = nn.ModuleList([
                nn.Sequential(C(6, 16, 7, 1, 3)),
                nn.Sequential(C(16, 32, 3, 2, 1), C(32, 32, 3, 1, 1, residual=True), C(32, 32, 3, 1, 1, residual=True)),
                nn.Sequential(C(32, 64, 3, 2, 1), C(64, 64, 3, 1, 1, residual=True), C(64, 64, 3, 1, 1, residual=True),
                              C(64, 64, 3, 1, 1, residual=True)),
                nn.Sequential(C(64, 128, 3, 2, 1), C(128, 128, 3, 1, 1, residual=True), C(128, 128, 3, 1, 1, residual=True)),
                nn.Sequential(C(128, 256, 3, 2, 1), C(256, 256, 3, 1, 1, residual=True), C(256, 256, 3, 1, 1, residual=True)),
                nn.Sequential(C(256, 512, 3, 2, 1), C(512, 512, 3, 1, 1, residual=True)),
                nn.Sequential(C(512, 512, 3, 1, 0), C(512, 512, 1, 1, 0)),
            ])
            self.audio_encoder = nn.Sequential(
                C(1, 32, 3, 1, 1), C(32, 32, 3, 1, 1, residual=True), C(32, 32, 3, 1, 1, residual=True),
                C(32, 64, 3, (3, 1), 1), C(64, 64, 3, 1, 1, residual=True), C(64, 64, 3, 1, 1, residual=True),
                C(64, 128, 3, 3, 1), C(128, 128, 3, 1, 1, residual=True), C(128, 128, 3, 1, 1, residual=True),
                C(128, 256, 3, (3, 2), 1), C(256, 256, 3, 1, 1, residual=True),
                C(256, 512, 3, 1, 0), C(512, 512, 1, 1, 0),
            )
            self.face_decoder_blocks = nn.ModuleList([
                nn.Sequential(C(512, 512, 1, 1, 0)),
                nn.Sequential(Conv2dTranspose(1024, 512, 3, 1, 0), C(512, 512, 3, 1, 1, residual=True)),
                nn.Sequential(Conv2dTranspose(1024, 512, 3, 2, 1, 1), C(512, 512, 3, 1, 1, residual=True),
                              C(512, 512, 3, 1, 1, residual=True)),
                nn.Sequential(Conv2dTranspose(768, 384, 3, 2, 1, 1), C(384, 384, 3, 1, 1, residual=True),
                              C(384, 384, 3, 1, 1, residual=True)),
                nn.Sequential(Conv2dTranspose(512, 256, 3, 2, 1, 1), C(256, 256, 3, 1, 1, residual=True),
                              C(256, 256, 3, 1, 1, residual=True)),
                nn.Sequential(Conv2dTranspose(320, 128, 3, 2, 1, 1), C(128, 128, 3, 1, 1, residual=True),
                              C(128, 128, 3, 1, 1, residual=True)),
                nn.Sequential(Conv2dTranspose(160, 64, 3, 2, 1, 1), C(64, 64, 3, 1, 1, residual=True),
                              C(64, 64, 3, 1, 1, residual=True)),
            ])
            self.output_block = nn.Sequential(C(80, 32, 3, 1, 1), nn.Conv2d(32, 3, 1, 1, 0), nn.Sigmoid())

        def forward(self, audio, face):
            x = self.audio_encoder(audio)
            feats = []
            f = face
            for block in self.face_encoder_blocks:
                f = block(f)
                feats.append(f)
            for block in self.face_decoder_blocks:
                x = block(x)
                x = torch.cat((x, feats.pop()), dim=1)
            return self.output_block(x)

    return Wav2Lip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_wav2lip():
    import torch

    local = os.environ.get("WAV2LIP_CHECKPOINT", "").strip()
    if local:
        path = Path(local)
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(WAV2LIP_REPO, WAV2LIP_FILE))
        marker = CACHE / "wav2lip_verified.txt"
        stamp = f"{path}|{path.stat().st_size}|{path.stat().st_mtime_ns}"
        if not (marker.exists() and marker.read_text() == stamp):
            digest = _sha256(path)
            if digest != WAV2LIP_SHA256:
                raise RuntimeError(f"Wav2Lip checkpoint hash mismatch ({digest}) — refusing to load it.")
            CACHE.mkdir(parents=True, exist_ok=True)
            marker.write_text(stamp)

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    model = _build_model()
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return model.eval()


def _onnx(repo_file: tuple[str, str]) -> str:
    """Path to an OpenCV-zoo ONNX model (downloaded once from the opencv Hugging Face org)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(*repo_file)


# ======================================================================
#  AUDIO → MEL  (Wav2Lip hparams: 16 kHz, n_fft 800, hop 200, 80 mels 55–7600 Hz)
# ======================================================================

def _melspectrogram(wav: np.ndarray) -> np.ndarray:
    import librosa
    from scipy import signal

    y = signal.lfilter([1, -0.97], [1], wav)
    D = librosa.stft(y=y, n_fft=800, hop_length=200, win_length=800, pad_mode="reflect")
    mel_basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    S = np.dot(mel_basis, np.abs(D))
    S = 20 * np.log10(np.maximum(1e-5, S)) - 20          # amp→dB (min −100 dB), minus ref_level_db
    return np.clip(8 * ((S + 100) / 100) - 4, -4, 4).astype(np.float32)


# ======================================================================
#  FACE TRACKING (who to lip-sync)
# ======================================================================

def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cluster(embeddings: list[np.ndarray]) -> list[int]:
    """Greedy identity clustering of L2-normalised face embeddings -> cluster id per embedding."""
    centroids: list[np.ndarray] = []
    labels = []
    for e in embeddings:
        sims = [float(np.dot(e, c / np.linalg.norm(c))) for c in centroids]
        k = int(np.argmax(sims)) if sims else -1
        if k >= 0 and sims[k] >= SAME_PERSON:
            centroids[k] = centroids[k] + e
        else:
            centroids.append(e.copy())
            k = len(centroids) - 1
        labels.append(k)
    return labels


def _scan(video_path: str, width: int, height: int, identify: bool = True) -> tuple[list[list[dict]], list[bool]]:
    """
    Detect faces in every frame: per frame a list of {"box", and when identify:
    "emb", "mouth", "eyes"} plus per-frame shot-cut flags.
    """
    import cv2

    det = cv2.FaceDetectorYN.create(_onnx(YUNET), "", (width, height), 0.7, 0.3, 50)
    rec = cv2.FaceRecognizerSF.create(_onnx(SFACE), "") if identify else None
    frames: list[list[dict]] = []
    cuts: list[bool] = []
    prev_hist = None
    cap = cv2.VideoCapture(video_path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, max(1, int(160 * height / max(1, width)))))
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        cuts.append(prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > CUT_DISTANCE)
        prev_hist = hist

        _, faces = det.detect(frame)
        dets = []
        for f in (faces if faces is not None else []):
            x, y, w, h = (float(v) for v in f[:4])
            if h < MIN_FACE * height:
                continue
            d = {"box": (x, y, x + w, y + h)}
            if rec is not None:
                aligned = rec.alignCrop(frame, f)                     # 112x112, eyes/mouth at fixed spots
                emb = rec.feature(aligned).flatten().astype(np.float32)
                d["emb"] = emb / (np.linalg.norm(emb) + 1e-9)
                gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
                d["mouth"], d["eyes"] = gray[72:100, 34:78].copy(), gray[30:56, 20:92].copy()
            dets.append(d)
        frames.append(dets)
    cap.release()
    return frames, cuts


def _label_people(frames: list[list[dict]]) -> dict[int, int]:
    """Give every detection a person id (d["person"]); returns {person: frames on screen}."""
    flat = [d for dets in frames for d in dets]
    if not flat:
        return {}
    for d, lab in zip(flat, _cluster([d["emb"] for d in flat])):
        d["person"] = lab
    counts: dict[int, int] = {}
    for dets in frames:
        for p in {d["person"] for d in dets}:
            counts[p] = counts.get(p, 0) + 1
    return counts


def _talk_score(frames: list[list[dict]], person: int, frame_ok=None) -> tuple[float, int]:
    """
    How much this person's mouth moves (relative to the eyes) in consecutive
    frames — high for someone talking, low for someone merely on screen.
    frame_ok(i) restricts the measurement to some frames (e.g. while a given
    voice is speaking). Returns (score, number of frame pairs measured).
    """
    mouth, ratio = [], []
    prev = None
    for i, dets in enumerate(frames):
        cur = next((d for d in dets if d.get("person") == person and "mouth" in d), None)
        if cur is not None and prev is not None and prev[0] == i - 1 and (frame_ok is None or frame_ok(i)):
            m = float(np.abs(cur["mouth"].astype(np.float32) - prev[1]["mouth"]).mean())
            e = float(np.abs(cur["eyes"].astype(np.float32) - prev[1]["eyes"]).mean())
            mouth.append(m)
            ratio.append(m / (e + 1.0))
        prev = (i, cur) if cur is not None else None
    if len(mouth) < 5:
        return 0.0, len(mouth), 0.0
    return float(np.median(mouth) * np.median(ratio)), len(mouth), float(np.median(ratio))


def _match_speakers(frames: list[list[dict]], counts: dict[int, int], speakers: list[dict],
                    fps: float) -> tuple[dict[int, int], list[dict]]:
    """
    Pair each voice with the face that talks while that voice speaks.

    For every (voice, face) pair the face's mouth activity is measured only in
    frames where that voice is speaking in the ORIGINAL audio. A face counts as
    talking when its mouth moves at least about as much as the rest of the
    face (mouth/eye motion ratio >= TALK_RATIO_MIN; measured: talking 0.9–1.0,
    listeners 0.46, film clips 0.72–0.86) with a score >= TALK_MIN, and it must
    clearly beat the other faces (>= 1.4x). A face is given to at most one
    voice. A voice with no matching face (narrator, off-screen interviewer)
    is not lip-synced.
    """
    def inside(intervals):
        return lambda i: any(a <= i / fps <= b for a, b in intervals)

    min_frames = max(5, int(0.10 * max(counts.values()))) if counts else 5
    people = [p for p, c in counts.items() if c >= min_frames]
    cand = []
    table: dict[int, dict[int, float]] = {}
    for sp in speakers:
        measured = {p: _talk_score(frames, p, inside(sp["talk_intervals"])) for p in people}
        scores = {p: m[0] for p, m in measured.items()}
        table[sp["speaker"]] = scores
        for p, sc in scores.items():
            others = [v for q, v in scores.items() if q != p]
            if sc >= TALK_MIN and measured[p][2] >= TALK_RATIO_MIN and (not others or sc >= 1.4 * max(others)):
                cand.append((sc, sp["speaker"], p))
    mapping: dict[int, int] = {}
    for sc, spk, p in sorted(cand, reverse=True):
        if spk not in mapping and p not in mapping.values():
            mapping[spk] = p
    report = []
    for sp in speakers:
        s = sp["speaker"]
        best = max(table[s].values(), default=0.0)
        report.append({"speaker": s + 1, "face_found": s in mapping,
                       "talk_score": round(table[s].get(mapping[s], best), 1) if s in mapping else round(best, 1)})
    return mapping, report


def _person_boxes(frames: list[list[dict]], cuts: list[bool], person, width: int, height: int) -> list:
    """
    Per-frame box (x1, y1, x2, y2) of one person (person=None: largest face,
    followed frame to frame), bridged over short detection gaps, expanded to
    Wav2Lip's crop and smoothed — never across a shot cut.
    """
    boxes = []
    prev = None
    for i, dets in enumerate(frames):
        if cuts[i]:
            prev = None
        if person is None:
            box = None
            if dets:
                if prev is not None:
                    best = max(dets, key=lambda d: _iou(d["box"], prev))
                    box = best["box"] if _iou(best["box"], prev) > 0.2 else None
                if box is None:
                    box = max(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))["box"]
                prev = box
        else:
            mine = [d["box"] for d in dets if d.get("person") == person]
            box = max(mine, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if mine else None
        boxes.append(box)

    last, gap = None, 0
    for i, b in enumerate(boxes):
        if cuts[i]:
            last, gap = None, 0
        if b is None:
            gap += 1
            if last is not None and gap <= 5:
                boxes[i] = last
        else:
            last, gap = b, 0

    expanded = []
    for b in boxes:
        if b is None:
            expanded.append(None)
            continue
        x1, y1, x2, y2 = b
        w, h = x2 - x1, y2 - y1
        expanded.append(np.array([x1 - 0.08 * w, y1 - 0.05 * h, x2 + 0.08 * w, y2 + 0.12 * h]))
    shot_id, sid = [], 0
    for c in cuts:
        sid += int(c)
        shot_id.append(sid)
    out = []
    for i, b in enumerate(expanded):
        if b is None:
            out.append(None)
            continue
        window = [expanded[j] for j in range(max(0, i - 2), min(len(expanded), i + 3))
                  if expanded[j] is not None and shot_id[j] == shot_id[i]]
        x1, y1, x2, y2 = (int(round(v)) for v in np.mean(window, axis=0))
        out.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
    return out


def _choose_target(frames: list[list[dict]], mode: str) -> tuple[list, dict]:
    """
    Single-voice target selection (raw per-frame boxes, no smoothing):
    "speaker" = the person whose mouth moves most; "largest" = biggest face.
    """
    if mode == "largest":
        cuts = [False] * len(frames)
        raw = []
        prev = None
        for dets in frames:
            box = None
            if dets:
                if prev is not None:
                    best = max(dets, key=lambda d: _iou(d["box"], prev))
                    box = best["box"] if _iou(best["box"], prev) > 0.2 else None
                if box is None:
                    box = max(dets, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))["box"]
                prev = box
            raw.append(box)
        return raw, {"mode": "largest", "cuts": int(sum(cuts))}
    counts = _label_people(frames)
    if not counts:
        return [None] * len(frames), {"mode": "speaker", "people": 0}
    min_frames = max(5, int(0.10 * max(counts.values())))
    scores = {p: _talk_score(frames, p)[0] for p, c in counts.items() if c >= min_frames}
    speaker = max(scores, key=lambda p: (round(scores[p], 1), counts[p])) if scores else max(counts, key=counts.get)
    out = []
    for dets in frames:
        mine = [d["box"] for d in dets if d.get("person") == speaker]
        out.append(max(mine, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if mine else None)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:4]
    return out, {"mode": "speaker", "people": len(counts), "speaker_frames": counts[speaker],
                 "talk_scores": [{"frames": counts[p], "score": round(sc, 1)} for p, sc in ranked]}


# ======================================================================
#  BLENDING
# ======================================================================

def _mouth_mask(h: int, w: int) -> np.ndarray:
    import cv2

    # A soft oval around the mouth only. Wav2Lip redraws the lower face at
    # 96x96, so anything outside the lips (cheeks, jaw, stubble) comes back
    # blurred — keep the original pixels there.
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (int(w * 0.5), int(h * 0.72)), (max(1, int(w * 0.27)), max(1, int(h * 0.15))), 0, 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(1.0, w * 0.06), sigmaY=max(1.0, h * 0.05))
    return m[..., None]


def _blend_mouth(region: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """
    Paste the regenerated mouth into the original face crop:
    colour-matched to the surrounding skin (no tinted patch), sharpened
    (the 96x96 output is soft after upscaling), feathered oval mask.
    """
    import cv2

    h, w = region.shape[:2]
    p = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LANCZOS4)
    p = np.clip(p, 0, 255)
    mask = _mouth_mask(h, w)
    orig = region.astype(np.float32)
    # match mean / contrast per channel (LAB) inside the mouth area
    wgt = mask[..., 0] > 0.3
    if wgt.sum() > 20:
        o_lab = cv2.cvtColor(orig.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        p_lab = cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        for c in range(3):
            om, os_ = o_lab[..., c][wgt].mean(), o_lab[..., c][wgt].std() + 1e-3
            pm, ps = p_lab[..., c][wgt].mean(), p_lab[..., c][wgt].std() + 1e-3
            scale = float(np.clip(os_ / ps, 0.7, 1.4))
            p_lab[..., c] = (p_lab[..., c] - pm) * scale + om
        p = cv2.cvtColor(np.clip(p_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    # unsharp mask to restore some crispness lost in upscaling
    blur = cv2.GaussianBlur(p, (0, 0), sigmaX=max(0.8, w / 160))
    p = np.clip(p * 1.6 - blur * 0.6, 0, 255)
    return np.clip(orig * (1 - mask) + p * mask, 0, 255).astype(np.uint8)


# ======================================================================
#  PUBLIC API
# ======================================================================

def lip_sync(video_path: str, output_path: str, speakers: list[dict]) -> dict:
    """
    Re-render the mouths of the people speaking in video_path so they follow
    their dubbed voices. The audio track of video_path (the final dub mix) is
    copied into output_path unchanged.

    speakers: one entry per voice:
      {"speaker": int,
       "voice_wav": 16 kHz mono file with only this person's dubbed speech, on the video timeline,
       "talk_intervals": [(start, end)] when this person speaks in the ORIGINAL audio (to find their face),
       "active_intervals": [(start, end)] when to re-render their mouth (original ∪ dubbed speech)}

    Returns {"frames", "synced_frames", "fps", "model", "people", "speakers": [...]}.
    """
    import cv2
    import librosa
    import torch

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    target_mode = os.environ.get("ECHORA_LIPSYNC_TARGET", "speaker").strip().lower()
    logger.info("Lip sync: finding faces and who is talking (%dx%d @ %.2f fps)...", width, height, fps)
    frames, cuts = _scan(video_path, width, height, identify=target_mode != "largest")
    n_frames = len(frames)

    if target_mode == "largest" and len(speakers) == 1:
        tracks = [(speakers[0], _person_boxes(frames, cuts, None, width, height))]
        people, report = None, [{"speaker": speakers[0]["speaker"] + 1, "face_found": True, "talk_score": None}]
    else:
        counts = _label_people(frames)
        mapping, report = _match_speakers(frames, counts, speakers, fps) if counts else ({}, [])
        people = len(counts)
        tracks = [(sp, _person_boxes(frames, cuts, mapping[sp["speaker"]], width, height))
                  for sp in speakers if sp["speaker"] in mapping]
    logger.info("Lip sync: %s", report)
    if not tracks:
        raise RuntimeError("None of the speaking people is clearly visible, so there is no face to lip-sync.")

    # Per voice: its mel-spectrogram and the frames where its face is re-rendered
    def active_frames(intervals):
        mask = np.zeros(n_frames, bool)
        for a, b in intervals:
            mask[max(0, int((a - 0.12) * fps)): min(n_frames, int(np.ceil((b + 0.12) * fps)))] = True
        return mask

    voices = []
    for sp, boxes in tracks:
        wav, _ = librosa.load(sp["voice_wav"], sr=16000, mono=True)
        voices.append({"mel": _melspectrogram(wav), "boxes": boxes, "active": active_frames(sp["active_intervals"]),
                       "speaker": sp["speaker"], "synced": 0})
    mult = 80.0 / fps

    def mel_chunk(mel: np.ndarray, i: int) -> np.ndarray:
        start = int(i * mult)
        if start + MEL_STEP > mel.shape[1]:
            start = max(0, mel.shape[1] - MEL_STEP)
        c = mel[:, start: start + MEL_STEP]
        if c.shape[1] < MEL_STEP:
            c = np.pad(c, ((0, 0), (0, MEL_STEP - c.shape[1])), constant_values=-4)
        return c

    logger.info("Lip sync: loading Wav2Lip...")
    model = _load_wav2lip()
    torch.set_grad_enabled(False)

    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
         "-i", video_path, "-map", "0:v", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", output_path],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    pending: list = []          # [(frame, [(box, mel)])] in display order

    def flush():
        jobs = [(fr, box, mel) for fr, js in pending for box, mel in js]
        for k in range(0, len(jobs), BATCH):
            part = jobs[k: k + BATCH]
            faces = np.stack([cv2.resize(fr[y1:y2, x1:x2], (IMG_SIZE, IMG_SIZE)) for fr, (x1, y1, x2, y2), _ in part])
            masked = faces.copy()
            masked[:, IMG_SIZE // 2:] = 0
            img = np.concatenate([masked, faces], axis=3).astype(np.float32) / 255.0
            img_t = torch.from_numpy(img).permute(0, 3, 1, 2)
            mel_t = torch.from_numpy(np.stack([m for _, _, m in part]))[:, None]
            pred = model(mel_t, img_t).permute(0, 2, 3, 1).numpy() * 255.0
            for (fr, (x1, y1, x2, y2), _), p in zip(part, pred):
                fr[y1:y2, x1:x2] = _blend_mouth(fr[y1:y2, x1:x2], p)
        for fr, _ in pending:
            enc.stdin.write(fr.tobytes())
        pending.clear()

    synced_frames = 0
    cap = cv2.VideoCapture(video_path)
    try:
        for i in range(n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            jobs = []
            for v in voices:
                box = v["boxes"][i]
                if box is not None and v["active"][i] and box[2] - box[0] >= 16 and box[3] - box[1] >= 16:
                    jobs.append((box, mel_chunk(v["mel"], i)))
                    v["synced"] += 1
            if not jobs:
                flush()                              # keep frame order
                enc.stdin.write(frame.tobytes())
                continue
            synced_frames += 1
            pending.append((frame, jobs))
            if sum(len(js) for _, js in pending) >= BATCH:
                flush()
        flush()
    finally:
        cap.release()
        try:
            enc.stdin.close()
        except Exception:
            pass
        err = enc.stderr.read().decode(errors="replace") if enc.stderr else ""
        enc.wait()
        del model
        gc.collect()
    if enc.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed during lip sync: {err[-500:]}")

    for r in report:
        r["frames_synced"] = next((v["synced"] for v in voices if v["speaker"] + 1 == r["speaker"]), 0)
    logger.info("Lip sync done: %d/%d frames re-rendered -> %s", synced_frames, n_frames, output_path)
    return {"frames": n_frames, "synced_frames": synced_frames, "fps": round(fps, 3),
            "model": f"wav2lip_gan ({WAV2LIP_REPO})", "people": people, "speakers": report}
