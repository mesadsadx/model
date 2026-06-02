import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import librosa

import streamlit as st

try:
    from transformers import (
        pipeline as hf_pipeline,
        Wav2Vec2ForSequenceClassification,
        Wav2Vec2FeatureExtractor,
    )
    import torch
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODEL_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "local_deepfake_model"))
LOCAL_TARGET_SR = 16_000
HF_TARGET_SR = 16_000

LOCAL_MODEL_AVAILABLE = (
    HF_AVAILABLE
    and os.path.isdir(LOCAL_MODEL_DIR)
    and os.path.isfile(os.path.join(LOCAL_MODEL_DIR, "config.json"))
)

HF_MODELS = {
    "mo-thecreator/deepfake-audio-detection (~400 МБ)":
        "mo-thecreator/deepfake-audio-detection",
    "HyperMoon/wav2vec2-base-finetuned-deepfake (~400 МБ)":
        "HyperMoon/wav2vec2-base-960h-finetuned-deepfake",
    "Wiam/wav2vec2-speech-emotion (общая классификация)":
        "Wiam/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
    "facebook/wav2vec2-base (базовая модель)":
        "facebook/wav2vec2-base",
}


@dataclass
class DetectionResult:
    fake_score: float
    real_score: float
    confidence: float
    model: str
    raw_labels: dict
    details: Optional[dict] = None


if HF_AVAILABLE:
    @st.cache_resource(show_spinner=False)
    def _load_local_model():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fe = Wav2Vec2FeatureExtractor.from_pretrained(LOCAL_MODEL_DIR)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(LOCAL_MODEL_DIR)
        model.eval()
        model.to(device)
        return model, fe, device

    @st.cache_resource(show_spinner=False)
    def _load_hf_pipeline(model_id: str):
        device = 0 if torch.cuda.is_available() else -1
        return hf_pipeline("audio-classification", model=model_id, device=device)
else:
    def _load_local_model():
        raise RuntimeError("Установите: pip install transformers torch")

    def _load_hf_pipeline(model_id: str):
        raise RuntimeError("Установите: pip install transformers torch")


def detect_heuristic(y: np.ndarray, sr: int) -> DetectionResult:
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
    jitter = float(np.std(np.diff(rms)) / (np.mean(rms) + 1e-9))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr_var = float(np.var(librosa.feature.zero_crossing_rate(y)[0]))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta_mfcc = librosa.feature.delta(mfcc)
    mfcc_delta_var = float(np.mean(np.var(delta_mfcc, axis=1)))
    silence_ratio = float(np.sum(np.abs(y) < 0.01) / len(y))
    rms_smooth = float(1.0 - np.std(rms) / (np.mean(rms) + 1e-9))
    rms_smooth = max(0.0, min(1.0, rms_smooth))

    def score_low(val, lo, hi):
        return max(0.0, min(1.0, 1.0 - (val - lo) / (hi - lo + 1e-12)))

    def score_high(val, lo, hi):
        return max(0.0, min(1.0, (val - lo) / (hi - lo + 1e-12)))

    s_jitter   = score_low(jitter,         0.0,  0.25)
    s_flatness = score_high(flatness,      0.0,  0.08)
    s_zcr      = score_low(zcr_var,        0.0,  0.005)
    s_mfcc     = score_low(mfcc_delta_var, 0.0,  30.0)
    s_silence  = score_high(silence_ratio, 0.05, 0.35)
    s_rms      = score_high(rms_smooth,    0.3,  0.95)

    weights = [0.25, 0.15, 0.15, 0.20, 0.10, 0.15]
    scores  = [s_jitter, s_flatness, s_zcr, s_mfcc, s_silence, s_rms]
    fake_pct = round(float(sum(w * s for w, s in zip(weights, scores))) * 100, 1)
    real_pct = round(100.0 - fake_pct, 1)

    details = {
        "Дрожание голоса (Jitter)":    (round(s_jitter   * 100, 1), "мало → ИИ"),
        "Равномерность спектра":        (round(s_flatness * 100, 1), "высокая → ИИ"),
        "Стабильность ZCR":             (round(s_zcr      * 100, 1), "высокая → ИИ"),
        "Гладкость MFCC-переходов":     (round(s_mfcc     * 100, 1), "гладко → ИИ"),
        "Структура пауз":               (round(s_silence  * 100, 1), "идеально → ИИ"),
        "Ровность огибающей (RMS)":     (round(s_rms      * 100, 1), "ровная → ИИ"),
    }

    return DetectionResult(
        fake_score=fake_pct,
        real_score=real_pct,
        confidence=round(max(fake_pct, real_pct), 1),
        model="heuristic",
        raw_labels={},
        details=details,
    )


def detect_hf(y: np.ndarray, sr: int, model_id: str) -> DetectionResult:
    detector = _load_hf_pipeline(model_id)
    if sr != HF_TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=HF_TARGET_SR)
    y = y.astype(np.float32)

    result = detector({"array": y, "sampling_rate": HF_TARGET_SR})

    label_map = {}
    for item in result:
        lbl = item["label"].lower().strip()
        if any(k in lbl for k in ("fake", "spoof", "synthetic", "generated", "ai", "deepfake")):
            label_map["fake"] = item["score"]
        elif any(k in lbl for k in ("real", "bonafide", "genuine", "human", "natural", "bona")):
            label_map["real"] = item["score"]

    if not label_map:
        label_map["fake"] = result[0]["score"]
        label_map["real"] = 1.0 - result[0]["score"]
    if "fake" not in label_map:
        label_map["fake"] = 1.0 - label_map.get("real", 0.5)
    if "real" not in label_map:
        label_map["real"] = 1.0 - label_map.get("fake", 0.5)

    fake_pct = round(label_map["fake"] * 100, 1)
    real_pct = round(label_map["real"] * 100, 1)
    raw_labels = {item["label"]: round(item["score"] * 100, 1) for item in result}

    return DetectionResult(
        fake_score=fake_pct,
        real_score=real_pct,
        confidence=round(max(fake_pct, real_pct), 1),
        model=model_id,
        raw_labels=raw_labels,
    )


def detect_local(y: np.ndarray, sr: int) -> DetectionResult:
    model, fe, device = _load_local_model()
    if sr != LOCAL_TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=LOCAL_TARGET_SR)
    y = y.astype(np.float32)

    max_samples = LOCAL_TARGET_SR * 10
    if len(y) > max_samples:
        y = y[:max_samples]

    inputs = fe(
        y,
        sampling_rate=LOCAL_TARGET_SR,
        return_tensors="pt",
        padding=True,
        max_length=max_samples,
        truncation=True,
    )
    input_values = inputs["input_values"].to(device)

    with torch.no_grad():
        logits = model(input_values).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    id2label = model.config.id2label
    real_idx = next((k for k, v in id2label.items() if "real" in v.lower()), 0)
    fake_idx = next((k for k, v in id2label.items() if "fake" in v.lower()), 1)

    fake_pct = round(float(probs[fake_idx]) * 100, 1)
    real_pct = round(float(probs[real_idx]) * 100, 1)

    return DetectionResult(
        fake_score=fake_pct,
        real_score=real_pct,
        confidence=round(max(fake_pct, real_pct), 1),
        model="local_deepfake_model (офлайн)",
        raw_labels={id2label[real_idx]: real_pct, id2label[fake_idx]: fake_pct},
    )
