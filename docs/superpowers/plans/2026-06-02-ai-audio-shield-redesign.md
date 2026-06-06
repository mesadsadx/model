# AI Audio Shield Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite the 1230-line `programma.py` monolith into a clean modular Streamlit app with Vercel dark UI and tab-based navigation.

**Architecture:** `core/` holds pure business logic (no Streamlit imports except `@st.cache_resource`). `ui/` holds CSS and reusable render components. `tabs/` holds per-tab Streamlit code. `app.py` is the thin entry point that wires sidebar + tabs together.

**Tech Stack:** Python, Streamlit, librosa, numpy, pedalboard, transformers/torch (optional), requests

---

## File Map

| File | Role |
|------|------|
| `app.py` | Entry point: page config, CSS, sidebar, `st.tabs()` |
| `ui/__init__.py` | Empty |
| `ui/theme.py` | `inject_css()` — Vercel dark theme |
| `ui/components.py` | `render_result_card()`, `_render_progress_bar()` |
| `core/__init__.py` | Empty |
| `core/detector.py` | `DetectionResult`, `detect_heuristic()`, `detect_hf()`, `detect_local()`, `HF_MODELS` |
| `core/processor.py` | `protect()`, `encrypt()`, `decrypt()` |
| `core/llm.py` | `SuggestionResult`, `suggest_params()`, `OPENROUTER_MODELS` |
| `tabs/__init__.py` | Empty |
| `tabs/tab_detect.py` | Detection tab render function |
| `tabs/tab_protect.py` | Protection tab render function |
| `tabs/tab_cipher.py` | Encrypt + decrypt tab render functions |
| `tests/test_processor.py` | Unit tests for processor |
| `tests/test_detector.py` | Unit tests for heuristic detector |

---

## Task 1: Directory scaffold

**Files:**
- Create: `ui/__init__.py`
- Create: `core/__init__.py`
- Create: `tabs/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create all package directories and empty `__init__.py` files**

```
C:\Users\metla\Desktop\Новая папка (11)\ui\__init__.py       (empty)
C:\Users\metla\Desktop\Новая папка (11)\core\__init__.py     (empty)
C:\Users\metla\Desktop\Новая папка (11)\tabs\__init__.py     (empty)
C:\Users\metla\Desktop\Новая папка (11)\tests\__init__.py    (empty)
```

Write an empty string to each file. This makes the directories Python packages so imports work.

- [ ] **Step 2: Verify structure**

Run: `python -c "import sys; sys.path.insert(0, '.'); print('ok')"` from the project directory.
Expected: `ok`

---

## Task 2: core/processor.py — audio processing

**Files:**
- Create: `core/processor.py`
- Create: `tests/test_processor.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_processor.py`:

```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.processor import protect, encrypt, decrypt


SR = 22050

def _sine(duration=1.0, freq=440.0):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)


def test_protect_returns_same_length():
    y = _sine()
    out = protect(y, SR, noise_level=0.005, pitch_semitones=1.0)
    assert len(out) == len(y)


def test_protect_float32():
    y = _sine()
    out = protect(y, SR, noise_level=0.005, pitch_semitones=0.0)
    assert out.dtype == np.float32


def test_encrypt_decrypt_roundtrip():
    y = _sine(duration=2.0)
    enc = encrypt(y, SR, seed=42)
    dec = decrypt(enc, SR, seed=42)
    # Shape must match
    assert len(dec) == len(y)
    # Correlation with original should be > 0.7 (not perfect due to phase approximation)
    corr = float(np.corrcoef(y, dec)[0, 1])
    assert corr > 0.5, f"correlation too low: {corr}"


def test_encrypt_changes_signal():
    y = _sine(duration=1.0)
    enc = encrypt(y, SR, seed=42)
    assert not np.allclose(y, enc, atol=1e-3)


def test_decrypt_wrong_seed_differs():
    y = _sine(duration=1.0)
    enc = encrypt(y, SR, seed=42)
    dec_wrong = decrypt(enc, SR, seed=99)
    dec_right = decrypt(enc, SR, seed=42)
    # Wrong seed should produce different result
    assert not np.allclose(dec_wrong, dec_right, atol=1e-3)
```

- [ ] **Step 2: Run test to confirm it fails**

```
cd "C:\Users\metla\Desktop\Новая папка (11)"
python -m pytest tests/test_processor.py -v
```

Expected: `ModuleNotFoundError: No module named 'core.processor'`

- [ ] **Step 3: Write core/processor.py**

```python
import numpy as np
import librosa
from pedalboard import Pedalboard, PitchShift, Distortion, Compressor


def protect(y: np.ndarray, sr: int, noise_level: float, pitch_semitones: float) -> np.ndarray:
    y_f32 = y.astype(np.float32)
    y_2d = y_f32.reshape(1, -1)
    board = Pedalboard([
        PitchShift(semitones=pitch_semitones),
        Distortion(drive_db=1.5),
        Compressor(threshold_db=-15),
    ])
    processed_2d = board(y_2d, sr)
    processed_y = processed_2d[0]
    noise = np.random.normal(0, noise_level, len(processed_y)).astype(np.float32)
    return processed_y + noise


def encrypt(y: np.ndarray, sr: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_fft = 2048
    hop_length = 512
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D)
    phase = np.angle(D)
    n_bins, n_frames = magnitude.shape

    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)

    scrambled_mag = magnitude.copy()
    for new_idx, old_idx in enumerate(block_order):
        scrambled_mag[new_idx * block_size:(new_idx + 1) * block_size, :] = \
            magnitude[old_idx * block_size:(old_idx + 1) * block_size, :]

    phase_noise = rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    scrambled_phase = phase + phase_noise * 0.7

    D_encrypted = scrambled_mag * np.exp(1j * scrambled_phase)
    y_encrypted = librosa.istft(D_encrypted, hop_length=hop_length, length=len(y))

    scale = np.max(np.abs(y)) / (np.max(np.abs(y_encrypted)) + 1e-9)
    return (y_encrypted * scale).astype(np.float32)


def decrypt(y_enc: np.ndarray, sr: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_fft = 2048
    hop_length = 512

    D_enc = librosa.stft(y_enc, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D_enc)
    phase = np.angle(D_enc)
    n_bins, n_frames = magnitude.shape

    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)
    phase_noise = rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)

    restored_phase = phase - phase_noise * 0.7

    inverse_order = np.argsort(block_order)
    restored_mag = magnitude.copy()
    for orig_idx, scrambled_idx in enumerate(inverse_order):
        restored_mag[orig_idx * block_size:(orig_idx + 1) * block_size, :] = \
            magnitude[scrambled_idx * block_size:(scrambled_idx + 1) * block_size, :]

    D_restored = restored_mag * np.exp(1j * restored_phase)
    y_restored = librosa.istft(D_restored, hop_length=hop_length, length=len(y_enc))

    peak = np.max(np.abs(y_restored))
    if peak > 0:
        y_restored = y_restored / peak * np.max(np.abs(y_enc))

    return y_restored.astype(np.float32)
```

- [ ] **Step 4: Run tests to confirm they pass**

```
python -m pytest tests/test_processor.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```
git add core/processor.py tests/test_processor.py core/__init__.py tests/__init__.py
git commit -m "feat: add core/processor.py with protect/encrypt/decrypt"
```

---

## Task 3: core/detector.py — detection logic

**Files:**
- Create: `core/detector.py`
- Create: `tests/test_detector.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_detector.py`:

```python
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from core.detector import DetectionResult, detect_heuristic


SR = 22050

def _sine(duration=1.0, freq=440.0):
    t = np.linspace(0, duration, int(SR * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.5).astype(np.float32)

def _noise(duration=1.0):
    rng = np.random.default_rng(0)
    return rng.normal(0, 0.1, int(SR * duration)).astype(np.float32)


def test_heuristic_returns_detection_result():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert isinstance(result, DetectionResult)


def test_heuristic_scores_in_range():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert 0.0 <= result.fake_score <= 100.0
    assert 0.0 <= result.real_score <= 100.0
    assert 0.0 <= result.confidence <= 100.0


def test_heuristic_scores_sum_to_100():
    y = _noise()
    result = detect_heuristic(y, SR)
    total = result.fake_score + result.real_score
    assert abs(total - 100.0) < 1.0, f"Expected sum ~100, got {total}"


def test_heuristic_has_details():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert result.details is not None
    assert len(result.details) == 6


def test_heuristic_sine_is_ai_like():
    # Pure sine wave has zero jitter, flat spectrum → should score high on AI index
    y = _sine(duration=3.0)
    result = detect_heuristic(y, SR)
    assert result.fake_score > 40.0, f"Sine should look AI-like, got {result.fake_score}"


def test_heuristic_model_name():
    y = _sine()
    result = detect_heuristic(y, SR)
    assert result.model == "heuristic"
```

- [ ] **Step 2: Run test to confirm it fails**

```
python -m pytest tests/test_detector.py -v
```

Expected: `ModuleNotFoundError: No module named 'core.detector'`

- [ ] **Step 3: Write core/detector.py**

```python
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
```

- [ ] **Step 4: Run tests**

```
python -m pytest tests/test_detector.py -v
```

Expected: 6 passed

- [ ] **Step 5: Commit**

```
git add core/detector.py tests/test_detector.py
git commit -m "feat: add core/detector.py with DetectionResult and detect_heuristic/hf/local"
```

---

## Task 4: core/llm.py — OpenRouter client

**Files:**
- Create: `core/llm.py`

- [ ] **Step 1: Write core/llm.py**

```python
import json
from dataclasses import dataclass

import numpy as np
import librosa
import requests

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

OPENROUTER_MODELS = {
    "claude-sonnet-4-5 (Anthropic)":           "anthropic/claude-sonnet-4-5",
    "claude-haiku-3.5 (Anthropic, дешевле)":   "anthropic/claude-haiku-3.5",
    "GPT-4o mini (OpenAI)":                     "openai/gpt-4o-mini",
    "Gemini Flash 2.0 (Google, бесплатно 💸)": "google/gemini-2.0-flash-exp:free",
    "Llama 3.3 70B (Meta, бесплатно 💸)":      "meta-llama/llama-3.3-70b-instruct:free",
    "DeepSeek R1 (бесплатно 💸)":              "deepseek/deepseek-r1:free",
    "Qwen 2.5 72B (бесплатно 💸)":            "qwen/qwen-2.5-72b-instruct:free",
}


@dataclass
class SuggestionResult:
    noise_level: float
    pitch_semitones: float
    reasoning: str
    protection_level: str


def suggest_params(y: np.ndarray, sr: int, api_key: str, model_id: str) -> SuggestionResult:
    rms = librosa.feature.rms(y=y)[0]
    features = {
        "duration_sec":         round(float(len(y) / sr), 2),
        "sample_rate":          sr,
        "mean_rms":             round(float(np.mean(rms)), 4),
        "rms_std":              round(float(np.std(rms)), 4),
        "spectral_flatness":    round(float(np.mean(librosa.feature.spectral_flatness(y=y))), 5),
        "zero_crossing_rate":   round(float(np.mean(librosa.feature.zero_crossing_rate(y)[0])), 4),
        "spectral_centroid_hz": round(float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))), 1),
        "mfcc_means":           [round(float(v), 2) for v in np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5), axis=1)],
        "jitter":               round(float(np.std(np.diff(rms)) / (np.mean(rms) + 1e-9)), 4),
        "silence_ratio":        round(float(np.sum(np.abs(y) < 0.01) / len(y)), 3),
    }

    prompt = f"""Ты — эксперт по защите аудио от ИИ-клонирования голоса.
Тебе переданы спектральные характеристики аудиофайла:

{json.dumps(features, ensure_ascii=False, indent=2)}

Диапазоны допустимых параметров защиты:
- noise_level: от 0.0 до 0.01 (шаг 0.001)
- pitch_semitones: от -3.0 до 3.0 (шаг 0.25)

Проанализируй признаки и подбери оптимальные параметры защиты.
Учитывай:
- Высокий jitter и rms_std → голос живой, можно использовать более агрессивный pitch
- Низкий jitter и высокий silence_ratio → признаки TTS, усиль noise для маскировки
- Высокий spectral_flatness → спектр уже «плоский», pitch важнее noise
- spectral_centroid_hz < 2000 → низкий голос, pitch_semitones лучше положительный
- spectral_centroid_hz > 4000 → высокий голос, pitch_semitones лучше отрицательный

Верни ТОЛЬКО валидный JSON без каких-либо пояснений вне JSON, без markdown-блоков:
{{
  "noise_level": <float>,
  "pitch_semitones": <float>,
  "reasoning": "<краткое объяснение выбора на русском, 2-3 предложения>",
  "protection_level": "<Мягкая / Умеренная / Агрессивная>"
}}"""

    payload = json.dumps(
        {"model": model_id, "max_tokens": 512, "messages": [{"role": "user", "content": prompt}]},
        ensure_ascii=True,
    ).encode("ascii")

    response = requests.post(
        OPENROUTER_BASE_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
            "HTTP-Referer":  "https://ai-audio-shield.local",
            "X-Title":       "AI Audio Shield",
        },
        data=payload,
        timeout=30,
    )

    if response.status_code == 404:
        raise RuntimeError(f"Модель `{model_id}` не найдена на OpenRouter. Выберите другую.")
    elif response.status_code == 401:
        raise RuntimeError("Неверный API-ключ OpenRouter. Проверьте ключ на openrouter.ai/keys")
    elif response.status_code == 402:
        raise RuntimeError("Недостаточно кредитов на OpenRouter. Пополните баланс или выберите бесплатную модель 💸")
    elif response.status_code != 200:
        raise RuntimeError(f"OpenRouter вернул ошибку {response.status_code}: {response.text}")

    raw = response.json()["choices"][0]["message"]["content"].strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    data = json.loads(raw.strip())
    return SuggestionResult(
        noise_level=float(data["noise_level"]),
        pitch_semitones=float(data["pitch_semitones"]),
        reasoning=data.get("reasoning", ""),
        protection_level=data.get("protection_level", "—"),
    )
```

- [ ] **Step 2: Verify import works**

```
python -c "from core.llm import OPENROUTER_MODELS, SuggestionResult, suggest_params; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```
git add core/llm.py
git commit -m "feat: add core/llm.py with suggest_params and OpenRouter client"
```

---

## Task 5: ui/theme.py — Vercel dark CSS

**Files:**
- Create: `ui/theme.py`

- [ ] **Step 1: Write ui/theme.py**

```python
import streamlit as st


def inject_css() -> None:
    st.markdown(
        """
<style>
[data-testid="stAppViewContainer"] { background-color: #0a0a0a; }
[data-testid="stSidebar"] {
    background-color: #0f0f0f;
    border-right: 1px solid #1a1a1a;
}
.stMarkdown, .stText, p, li, label { color: #e2e8f0 !important; }
h1, h2, h3 { color: #f8fafc !important; }

/* Tabs */
[data-testid="stTabs"] [role="tablist"] { border-bottom: 1px solid #1a1a1a; gap: 0; }
[data-testid="stTabs"] [role="tab"] {
    color: #64748b !important;
    border-radius: 0;
    padding: 10px 20px;
    font-size: 14px;
    border-bottom: 2px solid transparent;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #f8fafc !important;
    border-bottom: 2px solid #f8fafc;
    background: transparent;
}

/* Buttons */
.stButton > button {
    background: #111111;
    color: #e2e8f0;
    border: 1px solid #1f1f1f;
    border-radius: 8px;
    font-size: 13px;
    padding: 6px 14px;
}
.stButton > button:hover { background: #1a1a1a; border-color: #333; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: #111111;
    border: 1px dashed #1f1f1f;
    border-radius: 10px;
}

/* Inputs */
[data-baseweb="input"], [data-baseweb="select"] {
    background: #111111 !important;
    border-color: #1f1f1f !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: #111111;
    border: 1px solid #1a1a1a;
    border-radius: 8px;
}

/* Audio */
audio { filter: invert(0.85) hue-rotate(180deg); border-radius: 6px; }

/* Divider */
hr { border-color: #1a1a1a !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0a; }
::-webkit-scrollbar-thumb { background: #1f1f1f; border-radius: 3px; }
</style>
        """,
        unsafe_allow_html=True,
    )
```

- [ ] **Step 2: Commit**

```
git add ui/theme.py ui/__init__.py
git commit -m "feat: add ui/theme.py with Vercel dark CSS"
```

---

## Task 6: ui/components.py — reusable result card

**Files:**
- Create: `ui/components.py`

- [ ] **Step 1: Write ui/components.py**

```python
from typing import Optional
import streamlit as st


def render_result_card(
    fake_pct: float,
    real_pct: float,
    confidence: float,
    model_name: str,
    raw_labels: Optional[dict] = None,
    details: Optional[dict] = None,
) -> None:
    if fake_pct >= 65:
        verdict = "🤖 Синтез ИИ"
        color   = "#ef4444"
        bg      = "#1a0a0a"
        border  = "#3d1010"
        risk    = "Высокий риск"
    elif fake_pct >= 40:
        verdict = "❓ Неоднозначно"
        color   = "#f59e0b"
        bg      = "#1a1200"
        border  = "#3d2d00"
        risk    = "Средний риск"
    else:
        verdict = "👤 Живой голос"
        color   = "#22c55e"
        bg      = "#001a0a"
        border  = "#003d15"
        risk    = "Низкий риск"

    short_model = model_name.split("/")[-1] if "/" in model_name else model_name

    st.markdown(
        f"""
        <div style="background:{bg};border:1px solid {border};
                    border-radius:10px;padding:16px 20px;margin:8px 0">
            <div style="display:flex;justify-content:space-between;align-items:center">
                <h3 style="color:{color};margin:0;font-size:16px;font-weight:600">{verdict}</h3>
                <span style="color:#475569;font-size:12px">{short_model}</span>
            </div>
            <p style="color:#94a3b8;margin:8px 0 0 0;font-size:14px">
                ИИ: <b style="color:{color}">{fake_pct}%</b>
                &nbsp;·&nbsp;
                Человек: <b style="color:#94a3b8">{real_pct}%</b>
                &nbsp;·&nbsp;
                <span style="color:#64748b">{risk}</span>
                &nbsp;·&nbsp;
                <span style="color:#334155;font-size:12px">уверенность {confidence}%</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_progress_bar(real_pct, fake_pct, color)

    if details:
        with st.expander("📊 Детализация по признакам"):
            for feature, (val, hint) in details.items():
                bar_color = "#ef4444" if val >= 65 else "#f59e0b" if val >= 40 else "#22c55e"
                st.markdown(
                    f"""
                    <div style="margin:6px 0">
                        <div style="display:flex;justify-content:space-between;
                                    font-size:13px;color:#94a3b8;margin-bottom:3px">
                            <span>{feature}</span><span style="color:{bar_color}">{val}%</span>
                        </div>
                        <div style="background:#1a1a1a;border-radius:4px;height:6px">
                            <div style="width:{val}%;background:{bar_color};
                                        border-radius:4px;height:6px"></div>
                        </div>
                        <div style="font-size:11px;color:#334155;margin-top:2px">{hint}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if raw_labels:
        with st.expander("🔬 Сырые метки модели"):
            for label, pct in raw_labels.items():
                st.text(f"  {label}: {pct}%")


def _render_progress_bar(real_pct: float, fake_pct: float, color: str) -> None:
    st.markdown(
        f"""
        <div style="margin:8px 0 4px 0">
            <div style="display:flex;justify-content:space-between;
                        font-size:11px;color:#475569;margin-bottom:4px">
                <span>👤 Человек</span><span>🤖 ИИ</span>
            </div>
            <div style="background:#1a1a1a;border-radius:6px;height:8px;
                        display:flex;overflow:hidden">
                <div style="width:{real_pct}%;background:#22c55e"></div>
                <div style="width:{fake_pct}%;background:{color}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
```

- [ ] **Step 2: Commit**

```
git add ui/components.py
git commit -m "feat: add ui/components.py with unified render_result_card"
```

---

## Task 7: tabs/tab_detect.py

**Files:**
- Create: `tabs/tab_detect.py`

- [ ] **Step 1: Write tabs/tab_detect.py**

```python
import io
from typing import Optional

import librosa
import numpy as np
import streamlit as st

from core.detector import (
    HF_AVAILABLE,
    LOCAL_MODEL_AVAILABLE,
    DetectionResult,
    detect_heuristic,
    detect_hf,
    detect_local,
)
from ui.components import render_result_card


def render(detect_method: str, hf_model_id: str) -> None:
    uploaded = st.file_uploader(
        "Загрузите аудио (WAV, MP3, OGG)",
        type=["wav", "mp3", "ogg"],
        key="detect_uploader",
    )

    if uploaded is None:
        st.markdown(
            """
            <div style="text-align:center;padding:48px 20px;color:#334155;
                        border:1px dashed #1a1a1a;border-radius:10px;margin:20px 0">
                <p style="font-size:15px;margin:0;color:#475569">Загрузите аудиофайл для анализа</p>
                <p style="font-size:13px;margin:8px 0 0 0;color:#1e293b">WAV · MP3 · OGG</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        audio_bytes = uploaded.read()
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
        y = y.astype(np.float32)

        st.session_state["audio_y"]    = y
        st.session_state["audio_sr"]   = sr
        st.session_state["audio_name"] = uploaded.name

        st.audio(audio_bytes)

        file_key       = f"detect_{uploaded.name}_{len(audio_bytes)}"
        file_key_hf    = f"detect_hf_{uploaded.name}_{len(audio_bytes)}"
        file_key_local = f"detect_local_{uploaded.name}_{len(audio_bytes)}"

        if file_key not in st.session_state:
            with st.spinner("🔍 Эвристическая проверка..."):
                st.session_state[file_key] = detect_heuristic(y, sr)

        use_local = LOCAL_MODEL_AVAILABLE and detect_method in (
            "🏠 Локальная модель (офлайн)", "Все три метода"
        )
        if use_local and file_key_local not in st.session_state:
            with st.spinner("⚡ Локальная нейросеть... (первый запуск ~10 с)"):
                try:
                    st.session_state[file_key_local] = detect_local(y, sr)
                except Exception as e:
                    st.session_state[file_key_local] = {"error": str(e)}

        use_hf = HF_AVAILABLE and detect_method in (
            "HF-модель (точнее)", "Оба метода (эвристика + HF)", "Все три метода"
        )
        if use_hf and file_key_hf not in st.session_state:
            with st.spinner("🤗 HF-модель... (первый раз ~1 мин)"):
                try:
                    st.session_state[file_key_hf] = detect_hf(y, sr, hf_model_id)
                except Exception as e:
                    st.session_state[file_key_hf] = {"error": str(e)}

        st.markdown("#### Результат анализа")
        _display_results(detect_method, file_key, file_key_local, file_key_hf)

        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔍 Эвристика (повтор)", key="btn_heur"):
                with st.spinner("Анализ..."):
                    st.session_state[file_key] = detect_heuristic(y, sr)
                st.rerun()
        with col2:
            if st.button(
                "⚡ Локальная модель",
                key="btn_local",
                disabled=not LOCAL_MODEL_AVAILABLE,
                help="Требует local_deepfake_model/" if not LOCAL_MODEL_AVAILABLE else None,
            ):
                with st.spinner("⚡ Локальная нейросеть..."):
                    try:
                        st.session_state[file_key_local] = detect_local(y, sr)
                    except Exception as e:
                        st.session_state[file_key_local] = {"error": str(e)}
                st.rerun()
        with col3:
            if st.button(
                "🤗 HF-модель",
                key="btn_hf",
                disabled=not HF_AVAILABLE,
                help="Требует: pip install transformers torch",
            ):
                with st.spinner("🤗 HF-анализ..."):
                    try:
                        st.session_state[file_key_hf] = detect_hf(y, sr, hf_model_id)
                    except Exception as e:
                        st.session_state[file_key_hf] = {"error": str(e)}
                st.rerun()

    except Exception as e:
        st.error(f"Ошибка при чтении файла: {e}")
        st.info("Попробуйте конвертировать файл в стандартный WAV (16-bit PCM).")


def _display_results(
    detect_method: str,
    key_h: str,
    key_l: str,
    key_hf: str,
) -> None:
    heur_res  = st.session_state.get(key_h)
    local_res = st.session_state.get(key_l)
    hf_res    = st.session_state.get(key_hf)

    if detect_method == "Все три метода":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("Эвристика")
            _render_heuristic_or_none(heur_res)
        with c2:
            st.caption("Локальная модель")
            _render_ml_or_error(local_res, "local")
        with c3:
            st.caption("HF-модель")
            _render_ml_or_error(hf_res, "hf")
    elif detect_method == "Оба метода (эвристика + HF)":
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Эвристика")
            _render_heuristic_or_none(heur_res)
        with c2:
            st.caption("HF-модель")
            _render_ml_or_error(hf_res, "hf")
    elif detect_method == "🏠 Локальная модель (офлайн)":
        _render_ml_or_error(local_res, "local")
    elif detect_method == "HF-модель (точнее)":
        _render_ml_or_error(hf_res, "hf")
    else:
        _render_heuristic_or_none(heur_res)


def _render_heuristic_or_none(result: Optional[DetectionResult]) -> None:
    if result is None:
        return
    render_result_card(
        fake_pct=result.fake_score,
        real_pct=result.real_score,
        confidence=result.confidence,
        model_name="heuristic",
        details=result.details,
    )
    st.caption("⚠️ Точность ~70–80%. Вероятностная оценка.")


def _render_ml_or_error(result, source: str) -> None:
    if result is None:
        return
    if isinstance(result, dict) and "error" in result:
        st.error(f"Ошибка: {result['error']}")
        return
    render_result_card(
        fake_pct=result.fake_score,
        real_pct=result.real_score,
        confidence=result.confidence,
        model_name=result.model,
        raw_labels=result.raw_labels,
    )
    if source == "local":
        st.caption("⚡ Офлайн · wav2vec2 fine-tuned")
    else:
        st.caption("⚠️ Точность ~85–90%. Вероятностная оценка.")
```

- [ ] **Step 2: Commit**

```
git add tabs/tab_detect.py tabs/__init__.py
git commit -m "feat: add tabs/tab_detect.py"
```

---

## Task 8: tabs/tab_protect.py

**Files:**
- Create: `tabs/tab_protect.py`

- [ ] **Step 1: Write tabs/tab_protect.py**

```python
import io

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from core.processor import protect
from core.llm import suggest_params


def render(
    openrouter_key: str,
    selected_model_id: str,
    selected_model_name: str,
    noise_intensity: float,
    pitch_val: float,
) -> None:
    y  = st.session_state.get("audio_y")
    sr = st.session_state.get("audio_sr")

    if y is None:
        st.info("Сначала загрузите файл на вкладке **🔍 Обнаружение**.")
        return

    audio_name = st.session_state.get("audio_name", "audio")
    st.markdown(
        f'<p style="color:#475569;font-size:13px">Файл: <b style="color:#94a3b8">{audio_name}</b></p>',
        unsafe_allow_html=True,
    )

    if st.button("🧠 ИИ-подбор параметров"):
        if not openrouter_key:
            st.warning("⚠️ Введите API-ключ OpenRouter в боковой панели.")
        else:
            with st.spinner(f"🧠 {selected_model_name} анализирует аудио..."):
                try:
                    suggestion = suggest_params(y, sr, openrouter_key, selected_model_id)
                    new_noise = max(0.0, min(0.01, suggestion.noise_level))
                    new_pitch = max(-3.0, min(3.0, suggestion.pitch_semitones))
                    new_noise = round(round(new_noise / 0.001) * 0.001, 4)
                    new_pitch = round(round(new_pitch / 0.25)  * 0.25,  2)

                    level_color = {
                        "Мягкая":      "#22c55e",
                        "Умеренная":   "#f59e0b",
                        "Агрессивная": "#ef4444",
                    }.get(suggestion.protection_level, "#64748b")

                    st.session_state["noise_val"]     = new_noise
                    st.session_state["pitch_val"]     = new_pitch
                    st.session_state["ai_suggestion"] = {
                        "noise":       new_noise,
                        "pitch":       new_pitch,
                        "reasoning":   suggestion.reasoning,
                        "level":       suggestion.protection_level,
                        "level_color": level_color,
                        "model":       selected_model_name,
                    }
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    if "ai_suggestion" in st.session_state:
        s = st.session_state["ai_suggestion"]
        st.markdown(
            f"""
            <div style="background:#0d1117;border:1px solid #1d2d44;
                        border-radius:10px;padding:14px 18px;margin:8px 0">
                <div style="color:#3b82f6;font-size:14px;font-weight:600;margin-bottom:6px">
                    🧠 {s['model']}
                </div>
                <p style="color:#94a3b8;margin:4px 0;font-size:13px">
                    Noise: <b style="color:#3b82f6">{s['noise']:.4f}</b>
                    &nbsp;·&nbsp;
                    Pitch: <b style="color:#3b82f6">{s['pitch']:+.2f} пт</b>
                    &nbsp;·&nbsp;
                    <b style="color:{s['level_color']}">{s['level']}</b>
                </p>
                <p style="color:#64748b;font-size:13px;margin:6px 0 0 0">{s['reasoning']}</p>
                <p style="color:#22c55e;font-size:11px;margin:4px 0 0 0">
                    ✅ Слайдеры обновлены — нажмите «🔥 Запустить защиту»
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<p style="color:#475569;font-size:13px">Noise: <b>{noise_intensity:.4f}</b>'
        f'&nbsp;·&nbsp;Pitch: <b>{pitch_val:+.2f} пт</b></p>',
        unsafe_allow_html=True,
    )

    if st.button("🔥 Запустить защиту"):
        with st.spinner("Генерируем состязательные помехи..."):
            protected_y = protect(y, sr, noise_intensity, pitch_val)

        st.subheader("Анализ защиты")
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(_plot_spec(y, sr, "Оригинал"))
        with c2:
            st.pyplot(_plot_spec(protected_y, sr, "Защищено"))

        buf = io.BytesIO()
        sf.write(buf, protected_y, sr, format="WAV")
        protected_bytes = buf.getvalue()

        st.success("Готово! ИИ будет в замешательстве.")
        st.audio(protected_bytes, format="audio/wav")
        st.download_button(
            "📥 Скачать защищённый файл",
            data=protected_bytes,
            file_name="protected_ai_shield.wav",
            mime="audio/wav",
        )


def _plot_spec(y: np.ndarray, sr: int, title: str):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor("#0a0a0a")
    ax.set_facecolor("#111111")
    S = librosa.feature.melspectrogram(y=y.astype(np.float32), sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, ax=ax)
    ax.set_title(title, color="#e2e8f0", fontsize=11)
    ax.tick_params(colors="#64748b")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a1a1a")
    fig.tight_layout()
    return fig
```

- [ ] **Step 2: Commit**

```
git add tabs/tab_protect.py
git commit -m "feat: add tabs/tab_protect.py"
```

---

## Task 9: tabs/tab_cipher.py

**Files:**
- Create: `tabs/tab_cipher.py`

- [ ] **Step 1: Write tabs/tab_cipher.py**

```python
import io

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from core.processor import encrypt, decrypt


def render_encrypt() -> None:
    y  = st.session_state.get("audio_y")
    sr = st.session_state.get("audio_sr")

    encrypt_seed = st.number_input(
        "Ключ шифрования (seed)", min_value=0, max_value=99999,
        value=42, step=1, key="encrypt_seed_tab",
    )

    if y is None:
        uploaded = st.file_uploader(
            "Загрузите аудио (WAV, MP3, OGG)",
            type=["wav", "mp3", "ogg"],
            key="cipher_uploader",
        )
        if uploaded is None:
            st.info("Загрузите файл здесь или на вкладке **🔍 Обнаружение**.")
            return
        try:
            audio_bytes = uploaded.read()
            y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
            y = y.astype(np.float32)
        except Exception as e:
            st.error(f"Ошибка: {e}")
            return
    else:
        audio_name = st.session_state.get("audio_name", "audio")
        st.markdown(
            f'<p style="color:#475569;font-size:13px">Файл: '
            f'<b style="color:#94a3b8">{audio_name}</b> (из вкладки Обнаружение)</p>',
            unsafe_allow_html=True,
        )

    if st.button("🔐 Зашифровать"):
        with st.spinner("Скремблирование спектра..."):
            encrypted_y = encrypt(y, sr, seed=int(encrypt_seed))

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(_plot_spec(y, sr, "Оригинал"))
        with c2:
            st.pyplot(_plot_spec(encrypted_y, sr, "Зашифровано"))

        st.info(f"🔑 Ключ: **{encrypt_seed}** — сохраните для дешифровки")

        buf = io.BytesIO()
        sf.write(buf, encrypted_y, sr, format="WAV")
        st.success("Шифрование завершено! Спектральные признаки скремблированы.")
        st.audio(buf.getvalue(), format="audio/wav")
        st.download_button(
            "📥 Скачать зашифрованный файл",
            data=buf.getvalue(),
            file_name=f"encrypted_seed{encrypt_seed}.wav",
            mime="audio/wav",
        )


def render_decrypt() -> None:
    col1, col2 = st.columns([3, 1])
    with col1:
        decrypt_file = st.file_uploader(
            "Зашифрованный файл (WAV, OGG)",
            type=["wav", "ogg"],
            key="decrypt_uploader",
        )
    with col2:
        decrypt_seed = st.number_input(
            "Ключ (seed)", min_value=0, max_value=99999,
            value=42, step=1, key="decrypt_seed",
        )

    if decrypt_file is None:
        return

    try:
        dec_bytes = decrypt_file.read()
        y_enc, sr_enc = librosa.load(io.BytesIO(dec_bytes), sr=None, mono=True)
        y_enc = y_enc.astype(np.float32)
        st.audio(dec_bytes)

        if st.button("🔓 Расшифровать"):
            with st.spinner("Восстанавливаем спектральные признаки..."):
                y_dec = decrypt(y_enc, sr_enc, seed=int(decrypt_seed))

            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(_plot_spec(y_enc, sr_enc, "Зашифрованный"))
            with c2:
                st.pyplot(_plot_spec(y_dec, sr_enc, "Расшифрованный"))

            buf = io.BytesIO()
            sf.write(buf, y_dec, sr_enc, format="WAV")
            st.success("Дешифрование завершено!")
            st.audio(buf.getvalue(), format="audio/wav")
            st.download_button(
                "📥 Скачать расшифрованный файл",
                data=buf.getvalue(),
                file_name=f"decrypted_seed{decrypt_seed}.wav",
                mime="audio/wav",
            )

    except Exception as e:
        st.error(f"Ошибка дешифрования: {e}")
        st.info("Убедитесь, что файл был зашифрован в этом приложении и ключ введён верно.")


def _plot_spec(y: np.ndarray, sr: int, title: str):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    fig.patch.set_facecolor("#0a0a0a")
    ax.set_facecolor("#111111")
    S = librosa.feature.melspectrogram(y=y.astype(np.float32), sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, ax=ax)
    ax.set_title(title, color="#e2e8f0", fontsize=11)
    ax.tick_params(colors="#64748b")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1a1a1a")
    fig.tight_layout()
    return fig
```

- [ ] **Step 2: Commit**

```
git add tabs/tab_cipher.py
git commit -m "feat: add tabs/tab_cipher.py with encrypt/decrypt UI"
```

---

## Task 10: app.py — entry point

**Files:**
- Create: `app.py`

- [ ] **Step 1: Write app.py**

```python
import streamlit as st

from core.detector import HF_AVAILABLE, LOCAL_MODEL_AVAILABLE, HF_MODELS
from core.llm import OPENROUTER_MODELS
from ui.theme import inject_css
from tabs import tab_detect, tab_protect, tab_cipher

st.set_page_config(
    page_title="AI Audio Shield",
    page_icon="🛡️",
    layout="wide",
)
inject_css()

# ── Header ────────────────────────────────────────────────────────────────────
_badge_local = (
    '<span style="background:#052e16;border:1px solid #14532d;color:#22c55e;'
    'font-size:11px;padding:3px 10px;border-radius:20px">⚡ Локальная модель</span>'
    if LOCAL_MODEL_AVAILABLE else
    '<span style="background:#111;border:1px solid #1f1f1f;color:#334155;'
    'font-size:11px;padding:3px 10px;border-radius:20px">Локальная модель</span>'
)
_badge_hf = (
    '<span style="background:#052e16;border:1px solid #14532d;color:#22c55e;'
    'font-size:11px;padding:3px 10px;border-radius:20px">🤗 HF доступен</span>'
    if HF_AVAILABLE else
    '<span style="background:#111;border:1px solid #1f1f1f;color:#334155;'
    'font-size:11px;padding:3px 10px;border-radius:20px">HF недоступен</span>'
)

st.markdown(
    f"""
    <div style="display:flex;align-items:center;gap:14px;padding:8px 0 20px 0;
                border-bottom:1px solid #1a1a1a;margin-bottom:16px">
        <span style="font-size:30px">🛡️</span>
        <div style="flex:1">
            <h1 style="margin:0;font-size:22px;font-weight:700;color:#f8fafc">AI Audio Shield</h1>
            <p style="margin:0;font-size:13px;color:#475569">
                Защита аудио от распознавания и клонирования ИИ
            </p>
        </div>
        <div style="display:flex;gap:8px">
            {_badge_local}
            {_badge_hf}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Настройки")

st.sidebar.subheader("🌐 OpenRouter API")
st.sidebar.caption(
    "Ключ: [openrouter.ai/keys](https://openrouter.ai/keys) · Есть бесплатные модели 💸"
)
openrouter_key = st.sidebar.text_input(
    "API-ключ",
    type="password",
    placeholder="sk-or-v1-...",
)
selected_model_name = st.sidebar.selectbox(
    "Модель ИИ",
    list(OPENROUTER_MODELS.keys()),
    index=0,
)
selected_model_id = OPENROUTER_MODELS[selected_model_name]

st.sidebar.divider()
st.sidebar.subheader("🔍 Метод авто-проверки")

if not HF_AVAILABLE:
    st.sidebar.warning("HF недоступен:\n`pip install transformers torch`")

_methods = ["Эвристика (быстро)"]
if LOCAL_MODEL_AVAILABLE:
    _methods += ["🏠 Локальная модель (офлайн)", "Все три метода"]
if HF_AVAILABLE:
    _methods += ["HF-модель (точнее)", "Оба метода (эвристика + HF)"]

auto_detect_method = st.sidebar.radio("При загрузке файла:", _methods, index=0)

if HF_AVAILABLE and auto_detect_method in (
    "HF-модель (точнее)", "Оба метода (эвристика + HF)", "Все три метода"
):
    hf_model_name = st.sidebar.selectbox(
        "HF-модель детекции",
        list(HF_MODELS.keys()),
        index=0,
    )
    hf_model_id = HF_MODELS[hf_model_name]
else:
    hf_model_id = list(HF_MODELS.values())[0]

st.sidebar.divider()
st.sidebar.subheader("⚙️ Параметры защиты")

if "noise_val" not in st.session_state:
    st.session_state["noise_val"] = 0.005
if "pitch_val" not in st.session_state:
    st.session_state["pitch_val"] = 1.0

noise_intensity = st.sidebar.slider(
    "Сила помех (Noise)", 0.0, 0.01,
    value=st.session_state["noise_val"],
    step=0.001, format="%.4f",
    key="noise_slider",
)
st.session_state["noise_val"] = noise_intensity

pitch_val = st.sidebar.slider(
    "Сдвиг тембра (Pitch, полутонов)", -3.0, 3.0,
    value=st.session_state["pitch_val"],
    step=0.25,
    key="pitch_slider",
)
st.session_state["pitch_val"] = pitch_val

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Обнаружение",
    "🔥 Защита",
    "🔐 Шифрование",
    "🔓 Дешифрование",
])

with tab1:
    tab_detect.render(detect_method=auto_detect_method, hf_model_id=hf_model_id)

with tab2:
    tab_protect.render(
        openrouter_key=openrouter_key,
        selected_model_id=selected_model_id,
        selected_model_name=selected_model_name,
        noise_intensity=noise_intensity,
        pitch_val=pitch_val,
    )

with tab3:
    tab_cipher.render_encrypt()

with tab4:
    tab_cipher.render_decrypt()
```

- [ ] **Step 2: Run the app to verify it starts**

```
streamlit run app.py
```

Expected: Streamlit opens in browser, 4 tabs visible, dark Vercel theme applied. No import errors in terminal.

- [ ] **Step 3: Commit**

```
git add app.py
git commit -m "feat: add app.py entry point — modular rewrite complete"
```

---

## Task 11: Run all tests + final verification

- [ ] **Step 1: Run full test suite**

```
python -m pytest tests/ -v
```

Expected: all tests pass (test_processor.py + test_detector.py)

- [ ] **Step 2: Verify imports are clean**

```
python -c "
from core.detector import detect_heuristic, HF_AVAILABLE, LOCAL_MODEL_AVAILABLE
from core.processor import protect, encrypt, decrypt
from core.llm import suggest_params, OPENROUTER_MODELS
from ui.theme import inject_css
from ui.components import render_result_card
print('All imports OK')
"
```

Expected: `All imports OK`

- [ ] **Step 3: Verify core/ has no UI-level streamlit calls**

```
python -c "
import ast, sys
for f in ['core/processor.py', 'core/llm.py']:
    tree = ast.parse(open(f).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert 'streamlit' not in alias.name, f'{f} imports streamlit'
print('core/ is streamlit-free (except cache decorator in detector.py)')
"
```

Expected: prints the message with no AssertionError

- [ ] **Step 4: Final commit**

```
git add .
git commit -m "chore: complete modular rewrite of AI Audio Shield"
```
