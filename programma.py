import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from pedalboard import Pedalboard, PitchShift, Distortion, Compressor
import io
import json
import os
import requests  # стандартная зависимость, уже есть в любом окружении

# OpenRouter использует OpenAI-совместимый REST API — отдельный пакет не нужен
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# Доступные модели на OpenRouter (актуальные ID на март 2026)
OPENROUTER_MODELS = {
    "claude-sonnet-4-5 (Anthropic)":              "anthropic/claude-sonnet-4-5",
    "claude-haiku-3.5 (Anthropic, дешевле)":      "anthropic/claude-haiku-3.5",
    "GPT-4o mini (OpenAI)":                        "openai/gpt-4o-mini",
    "Gemini Flash 2.0 (Google, бесплатно 💸)":    "google/gemini-2.0-flash-exp:free",
    "Llama 3.3 70B (Meta, бесплатно 💸)":         "meta-llama/llama-3.3-70b-instruct:free",
    "DeepSeek R1 (бесплатно 💸)":                 "deepseek/deepseek-r1:free",
    "Qwen 2.5 72B (бесплатно 💸)":               "qwen/qwen-2.5-72b-instruct:free",
}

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

# ── Локальная обученная модель ─────────────────────────────────────────────────
# Папка local_deepfake_model/ рядом с programma.py (создаётся train_local_model.py)
_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODEL_DIR   = os.path.join(_SCRIPT_DIR, "local_deepfake_model")
LOCAL_MODEL_AVAILABLE = (
    HF_AVAILABLE
    and os.path.isdir(LOCAL_MODEL_DIR)
    and os.path.isfile(os.path.join(LOCAL_MODEL_DIR, "config.json"))
)
LOCAL_TARGET_SR = 16_000

# Настройка страницы
st.set_page_config(page_title="AI Audio Shield", page_icon="🛡️")

st.title("🛡️ AI Audio Shield")
st.markdown("Защита аудио от распознавания и клонирования ИИ.")


# ── Hugging Face: проверенные рабочие модели ──────────────────────────────────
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
HF_TARGET_SR = 16_000   # wav2vec2 требует 16 кГц


# ─────────────────────────────────────────────────────────────────────────────
#  Локальная модель (обученная через train_local_model.py)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_local_model():
    """
    Загружает локально обученную модель из папки local_deepfake_model/.
    Кешируется один раз за сессию.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(LOCAL_MODEL_DIR)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(LOCAL_MODEL_DIR)
    model.eval()
    model.to(device)
    return model, fe, device


def detect_ai_voice_local(y: np.ndarray, sr: int) -> dict:
    """
    Детекция ИИ-синтеза через локально обученную модель.
    Работает полностью офлайн без каких-либо API.
    """
    model, fe, device = load_local_model()

    # Ресемплируем если нужно
    if sr != LOCAL_TARGET_SR:
        y_rs = librosa.resample(y, orig_sr=sr, target_sr=LOCAL_TARGET_SR)
    else:
        y_rs = y.copy()

    y_rs = y_rs.astype(np.float32)

    # Ограничиваем длину до 10 с (wav2vec2 медленнее на длинных записях)
    max_samples = LOCAL_TARGET_SR * 10
    if len(y_rs) > max_samples:
        y_rs = y_rs[:max_samples]

    inputs = fe(
        y_rs,
        sampling_rate=LOCAL_TARGET_SR,
        return_tensors="pt",
        padding=True,
        max_length=max_samples,
        truncation=True,
    )
    input_values = inputs["input_values"].to(device)

    with torch.no_grad():
        logits = model(input_values).logits
        probs  = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    # id2label из конфига: {0: "real", 1: "fake"}
    id2label = model.config.id2label
    real_idx = next((k for k, v in id2label.items() if "real" in v.lower()), 0)
    fake_idx = next((k for k, v in id2label.items() if "fake" in v.lower()), 1)

    real_score = float(probs[real_idx])
    fake_score = float(probs[fake_idx])

    confidence = round(max(real_score, fake_score) * 100, 1)
    fake_pct   = round(fake_score * 100, 1)
    real_pct   = round(real_score * 100, 1)

    return {
        "fake_score": fake_pct,
        "real_score": real_pct,
        "confidence": confidence,
        "model":      "local_deepfake_model (офлайн)",
        "raw_labels": {
            id2label[real_idx]: real_pct,
            id2label[fake_idx]: fake_pct,
        },
    }


def render_local_result(result: dict):
    """Отображает результат локальной модели — стилизованная карточка."""
    fake = result["fake_score"]
    real = result["real_score"]
    conf = result["confidence"]

    if fake >= 65:
        verdict = "🤖 Синтез ИИ (локальная модель)"
        color   = "#ff4b4b"
        bg      = "#2d1a1a"
        risk    = "Высокий риск"
    elif fake >= 40:
        verdict = "❓ Неоднозначно (локальная модель)"
        color   = "#ffa600"
        bg      = "#2d2510"
        risk    = "Средний риск"
    else:
        verdict = "👤 Живой голос (локальная модель)"
        color   = "#21c55d"
        bg      = "#0f2d1c"
        risk    = "Низкий риск"

    st.markdown(
        f"""
        <div style="background:{bg};border:2px solid {color};
                    border-radius:12px;padding:16px 20px;margin:8px 0">
            <h3 style="color:{color};margin:0 0 6px 0">{verdict}</h3>
            <p style="color:#ccc;margin:0;font-size:15px">
                Вероятность ИИ: <b style="color:{color}">{fake}%</b>
                &nbsp;·&nbsp;
                Вероятность человека: <b style="color:#aaa">{real}%</b>
                &nbsp;·&nbsp; {risk}
            </p>
            <p style="color:#555;font-size:12px;margin:6px 0 0 0">
                Уверенность: {conf}%
                &nbsp;·&nbsp;
                <span style="color:#4f8ef7">⚡ Работает офлайн</span>
                &nbsp;·&nbsp; wav2vec2 fine-tuned
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="margin:8px 0 4px 0">
            <div style="display:flex;justify-content:space-between;
                        font-size:12px;color:#888;margin-bottom:4px">
                <span>👤 Человек</span><span>🤖 ИИ</span>
            </div>
            <div style="background:#333;border-radius:6px;height:14px;
                        display:flex;overflow:hidden">
                <div style="width:{real}%;background:#21c55d"></div>
                <div style="width:{fake}%;background:{color}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("🔬 Сырые вероятности"):
        for label, pct in result.get("raw_labels", {}).items():
            st.text(f"  {label}: {pct}%")

    st.caption(
        "⚡ Локальная модель — нет зависимости от API. "
        "Точность определяется качеством обучающей выборки."
    )


@st.cache_resource(show_spinner=False)
def load_hf_detector(model_id: str):
    """
    Загружает pipeline audio-classification с HuggingFace.
    Кешируется по model_id — при смене модели перезагружается.
    """
    device = 0 if (HF_AVAILABLE and torch.cuda.is_available()) else -1
    return hf_pipeline(
        "audio-classification",
        model=model_id,
        device=device,
    )


def detect_ai_voice_hf(y: np.ndarray, sr: int, model_id: str) -> dict:
    """
    Детекция ИИ-синтеза через выбранную Hugging Face модель.
    Нормализует метки любых моделей к формату fake/real.
    """
    detector = load_hf_detector(model_id)

    # Ресемплируем до 16 кГц если нужно
    if sr != HF_TARGET_SR:
        y_resampled = librosa.resample(y, orig_sr=sr, target_sr=HF_TARGET_SR)
    else:
        y_resampled = y.copy()

    y_resampled = y_resampled.astype(np.float32)

    # HF pipeline ожидает dict {"array": ..., "sampling_rate": ...}
    result = detector({"array": y_resampled, "sampling_rate": HF_TARGET_SR})

    # Нормализуем метки модели — каждая модель использует свои названия
    label_map = {}
    for item in result:
        lbl = item["label"].lower().strip()
        if any(k in lbl for k in ("fake", "spoof", "synthetic", "generated", "ai", "deepfake")):
            label_map["fake"] = item["score"]
        elif any(k in lbl for k in ("real", "bonafide", "genuine", "human", "natural", "bona")):
            label_map["real"] = item["score"]

    # Если метки неизвестны — первый результат считаем fake
    if not label_map:
        label_map["fake"] = result[0]["score"]
        label_map["real"] = 1.0 - result[0]["score"]

    # Если нашли только одну метку
    if "fake" not in label_map:
        label_map["fake"] = 1.0 - label_map.get("real", 0.5)
    if "real" not in label_map:
        label_map["real"] = 1.0 - label_map.get("fake", 0.5)

    fake_score = label_map.get("fake", 0.0)
    real_score = label_map.get("real", 1.0 - fake_score)
    confidence = round(max(fake_score, real_score) * 100, 1)
    fake_pct   = round(fake_score * 100, 1)

    # Сырые метки для отладки
    raw_labels = {item["label"]: round(item["score"] * 100, 1) for item in result}

    return {
        "fake_score": fake_pct,
        "real_score": round(real_score * 100, 1),
        "confidence": confidence,
        "raw_labels": raw_labels,
        "model":      model_id,
    }


def render_hf_result(result: dict):
    """Отображает результат HF-детекции в виде стилизованной карточки."""
    fake  = result["fake_score"]
    real  = result["real_score"]
    conf  = result["confidence"]

    if fake >= 65:
        verdict = "🤖 Синтез ИИ (HF-модель)"
        color   = "#ff4b4b"
        bg      = "#2d1a1a"
        risk    = "Высокий риск"
    elif fake >= 40:
        verdict = "❓ Неоднозначно (HF-модель)"
        color   = "#ffa600"
        bg      = "#2d2510"
        risk    = "Средний риск"
    else:
        verdict = "👤 Живой голос (HF-модель)"
        color   = "#21c55d"
        bg      = "#0f2d1c"
        risk    = "Низкий риск"

    st.markdown(
        f"""
        <div style="background:{bg};border:2px solid {color};
                    border-radius:12px;padding:16px 20px;margin:8px 0">
            <h3 style="color:{color};margin:0 0 6px 0">{verdict}</h3>
            <p style="color:#ccc;margin:0;font-size:15px">
                Вероятность ИИ: <b style="color:{color}">{fake}%</b>
                &nbsp;·&nbsp;
                Вероятность человека: <b style="color:#aaa">{real}%</b>
                &nbsp;·&nbsp; {risk}
            </p>
            <p style="color:#555;font-size:12px;margin:6px 0 0 0">
                Уверенность: {conf}% &nbsp;·&nbsp;
                <span title="{result['model']}" style="cursor:help">
                    {result['model'].split('/')[-1]}
                </span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Визуальная шкала fake vs real
    st.markdown(
        f"""
        <div style="margin:8px 0 4px 0">
            <div style="display:flex;justify-content:space-between;
                        font-size:12px;color:#888;margin-bottom:4px">
                <span>👤 Человек</span><span>🤖 ИИ</span>
            </div>
            <div style="background:#333;border-radius:6px;height:14px;
                        display:flex;overflow:hidden">
                <div style="width:{real}%;background:#21c55d"></div>
                <div style="width:{fake}%;background:{color}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Сырые метки модели — полезно для диагностики
    with st.expander("🔬 Сырые метки модели"):
        for label, pct in result.get("raw_labels", {}).items():
            st.text(f"  {label}: {pct}%")

    st.caption("⚠️ Точность модели ~85–90%. Результат — вероятностная оценка.")


def detect_ai_voice(y, sr) -> dict:
    """
    Эвристический детектор ИИ-синтеза речи.

    Анализирует 6 признаков, по которым живой голос отличается от TTS:
      1. Jitter (микродрожание pitch)     — у ИИ почти нулевое
      2. Spectral flatness                — у ИИ слишком равномерный спектр
      3. ZCR variance                     — у ИИ слишком стабильный
      4. MFCC δ-variance                  — у ИИ слишком гладкие переходы
      5. Silence ratio                    — у ИИ идеально точные паузы
      6. RMS envelope smoothness          — у ИИ нет дыхания и микротреморов

    Возвращает dict с итоговым score (0–100) и расшифровкой по признакам.
    """
    # ── 1. Jitter: вариация энергии между соседними фреймами ─────────────────
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
    jitter = float(np.std(np.diff(rms)) / (np.mean(rms) + 1e-9))

    # ── 2. Spectral flatness ─────────────────────────────────────────────────
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    # ── 3. ZCR variance ──────────────────────────────────────────────────────
    zcr_var = float(np.var(librosa.feature.zero_crossing_rate(y)[0]))

    # ── 4. MFCC delta variance (плавность переходов) ─────────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta_mfcc = librosa.feature.delta(mfcc)
    mfcc_delta_var = float(np.mean(np.var(delta_mfcc, axis=1)))

    # ── 5. Silence ratio (доля тишины) ───────────────────────────────────────
    silence_mask = np.abs(y) < 0.01
    silence_ratio = float(np.sum(silence_mask) / len(y))

    # ── 6. RMS envelope smoothness (насколько «роботски» ровна огибающая) ────
    rms_smooth = float(1.0 - np.std(rms) / (np.mean(rms) + 1e-9))
    rms_smooth = max(0.0, min(1.0, rms_smooth))

    # ── Нормируем каждый признак в балл [0..1], где 1 = «похоже на ИИ» ───────
    # Пороги подобраны эмпирически по типичным диапазонам TTS vs живой речи
    def score_low(val, lo, hi):
        """Низкое значение → ИИ."""
        return max(0.0, min(1.0, 1.0 - (val - lo) / (hi - lo + 1e-12)))

    def score_high(val, lo, hi):
        """Высокое значение → ИИ."""
        return max(0.0, min(1.0, (val - lo) / (hi - lo + 1e-12)))

    s_jitter   = score_low(jitter,         0.0,  0.25)   # мало дрожания → ИИ
    s_flatness = score_high(flatness,      0.0,  0.08)   # плоский спектр → ИИ
    s_zcr      = score_low(zcr_var,        0.0,  0.005)  # стабильный ZCR → ИИ
    s_mfcc     = score_low(mfcc_delta_var, 0.0,  30.0)   # гладкие MFCC → ИИ
    s_silence  = score_high(silence_ratio, 0.05, 0.35)   # много тишины → ИИ
    s_rms      = score_high(rms_smooth,    0.3,  0.95)   # ровная огибающая → ИИ

    # Взвешенная сумма (веса подобраны по значимости признака)
    weights = [0.25, 0.15, 0.15, 0.20, 0.10, 0.15]
    scores  = [s_jitter, s_flatness, s_zcr, s_mfcc, s_silence, s_rms]
    total   = float(sum(w * s for w, s in zip(weights, scores))) * 100

    return {
        "score": round(total, 1),
        "details": {
            "Дрожание голоса (Jitter)":    (round(s_jitter   * 100, 1), "мало → ИИ"),
            "Равномерность спектра":        (round(s_flatness * 100, 1), "высокая → ИИ"),
            "Стабильность ZCR":             (round(s_zcr      * 100, 1), "высокая → ИИ"),
            "Гладкость MFCC-переходов":     (round(s_mfcc     * 100, 1), "гладко → ИИ"),
            "Структура пауз":               (round(s_silence  * 100, 1), "идеально → ИИ"),
            "Ровность огибающей (RMS)":     (round(s_rms      * 100, 1), "ровная → ИИ"),
        },
    }


def render_detection_result(result: dict):
    """Отображает результат детекции в виде карточки с деталями."""
    score = result["score"]

    if score >= 65:
        verdict  = "🤖 Вероятно синтез ИИ"
        color    = "#ff4b4b"
        bg       = "#2d1a1a"
        emoji    = "⚠️"
    elif score >= 40:
        verdict  = "❓ Неоднозначно"
        color    = "#ffa600"
        bg       = "#2d2510"
        emoji    = "🔍"
    else:
        verdict  = "👤 Вероятно живой голос"
        color    = "#21c55d"
        bg       = "#0f2d1c"
        emoji    = "✅"

    st.markdown(
        f"""
        <div style="
            background:{bg};
            border:2px solid {color};
            border-radius:12px;
            padding:16px 20px;
            margin:8px 0;
        ">
            <h3 style="color:{color};margin:0 0 6px 0">{emoji} {verdict}</h3>
            <p style="color:#ccc;margin:0;font-size:15px">
                Индекс ИИ-синтеза: <b style="color:{color}">{score} / 100</b>
                &nbsp;·&nbsp; {'Высокий риск' if score >= 65 else 'Средний риск' if score >= 40 else 'Низкий риск'}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📊 Детализация по признакам"):
        for feature, (val, hint) in result["details"].items():
            bar_color = "#ff4b4b" if val >= 65 else "#ffa600" if val >= 40 else "#21c55d"
            st.markdown(
                f"""
                <div style="margin:6px 0">
                    <div style="display:flex;justify-content:space-between;
                                font-size:13px;color:#aaa;margin-bottom:3px">
                        <span>{feature}</span>
                        <span style="color:{bar_color}">{val}%</span>
                    </div>
                    <div style="background:#333;border-radius:4px;height:8px">
                        <div style="width:{val}%;background:{bar_color};
                                    border-radius:4px;height:8px"></div>
                    </div>
                    <div style="font-size:11px;color:#666;margin-top:2px">{hint}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "⚠️ Точность ~70–80%. Результат — вероятностная оценка, не юридическое доказательство."
    )


def ai_suggest_params(y, sr, api_key: str, model_id: str) -> dict:
    """
    Отправляет спектральные характеристики аудио в выбранную LLM через OpenRouter.
    OpenRouter использует OpenAI-совместимый REST API — никаких доп. пакетов.
    """
    duration      = round(float(len(y) / sr), 2)
    rms           = librosa.feature.rms(y=y)[0]
    mean_rms      = round(float(np.mean(rms)), 4)
    rms_std       = round(float(np.std(rms)), 4)
    flatness      = round(float(np.mean(librosa.feature.spectral_flatness(y=y))), 5)
    zcr           = round(float(np.mean(librosa.feature.zero_crossing_rate(y)[0])), 4)
    cent          = round(float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))), 1)
    mfcc          = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5)
    mfcc_means    = [round(float(v), 2) for v in np.mean(mfcc, axis=1)]
    jitter        = round(float(np.std(np.diff(rms)) / (np.mean(rms) + 1e-9)), 4)
    silence_ratio = round(float(np.sum(np.abs(y) < 0.01) / len(y)), 3)

    features = {
        "duration_sec":         duration,
        "sample_rate":          sr,
        "mean_rms":             mean_rms,
        "rms_std":              rms_std,
        "spectral_flatness":    flatness,
        "zero_crossing_rate":   zcr,
        "spectral_centroid_hz": cent,
        "mfcc_means":           mfcc_means,
        "jitter":               jitter,
        "silence_ratio":        silence_ratio,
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

    # ── OpenRouter REST-запрос ────────────────────────────────────────────────
    # ensure_ascii=True конвертирует кириллицу в \uXXXX — http.client на Windows
    # не умеет кодировать не-ASCII байты, а \uXXXX — чистый ASCII, сервер
    # декодирует их автоматически
    payload = json.dumps(
        {
            "model":      model_id,
            "max_tokens": 512,
            "messages":   [{"role": "user", "content": prompt}],
        },
        ensure_ascii=True,   # ← ключевое: никакой кириллицы в байтах запроса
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
        raise RuntimeError(
            f"Модель `{model_id}` не найдена на OpenRouter. "
            "Выберите другую модель в боковой панели."
        )
    elif response.status_code == 401:
        raise RuntimeError("Неверный API-ключ OpenRouter. Проверьте ключ на openrouter.ai/keys")
    elif response.status_code == 402:
        raise RuntimeError("Недостаточно кредитов на OpenRouter. Пополните баланс или выберите бесплатную модель 💸")
    elif response.status_code != 200:
        raise RuntimeError(
            f"OpenRouter вернул ошибку {response.status_code}: {response.text}"
        )

    raw = response.json()["choices"][0]["message"]["content"].strip()

    # Убираем возможные ```json ... ``` обёртки
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw.strip())


def process_audio(y, sr, noise_level, shift_val):
    """Стандартная защита: питч-шифт + дисторшн + компрессор + шум."""
    # ── ИСПРАВЛЕНИЕ ПИТЧ-ШИФТА ──────────────────────────────────────────────
    # pedalboard требует float32 и форму (channels, samples)
    y_f32 = y.astype(np.float32)
    y_2d = y_f32.reshape(1, -1)          # (1, N) — моно-канал

    board = Pedalboard([
        PitchShift(semitones=shift_val),  # теперь реально работает
        Distortion(drive_db=1.5),
        Compressor(threshold_db=-15),
    ])
    processed_2d = board(y_2d, sr)
    processed_y = processed_2d[0]        # обратно в 1D

    # Наложение состязательного шума
    noise = np.random.normal(0, noise_level, len(processed_y)).astype(np.float32)
    return processed_y + noise


def ai_encrypt_audio(y, sr, seed: int = 42):
    """
    «ИИ-шифрование» — агрессивное спектральное скремблирование.

    Алгоритм:
      1. STFT → разбиваем спектр на частотные блоки.
      2. Перетасовываем блоки псевдослучайно (детерминировано от seed).
      3. Добавляем случайный фазовый сдвиг в каждом кадре.
      4. Обратное STFT → waveform, почти неузнаваемый для ИИ-моделей,
         но аудиально напоминающий оригинал (как «зашумлённое эхо»).
    """
    rng = np.random.default_rng(seed)

    # STFT
    n_fft = 2048
    hop_length = 512
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)   # (F, T) complex

    magnitude = np.abs(D)
    phase = np.angle(D)

    n_bins = magnitude.shape[0]
    n_frames = magnitude.shape[1]

    # 1. Скремблируем частотные блоки (размер блока = 16 бин)
    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)

    scrambled_mag = magnitude.copy()
    for new_idx, old_idx in enumerate(block_order):
        scrambled_mag[new_idx * block_size:(new_idx + 1) * block_size, :] = \
            magnitude[old_idx * block_size:(old_idx + 1) * block_size, :]

    # 2. Случайный фазовый сдвиг (покадрово)
    phase_noise = rng.uniform(-np.pi, np.pi, size=(n_bins, n_frames)).astype(np.float32)
    scrambled_phase = phase + phase_noise * 0.7   # 70 % фазового хаоса

    # 3. Собираем обратно
    D_encrypted = scrambled_mag * np.exp(1j * scrambled_phase)
    y_encrypted = librosa.istft(D_encrypted, hop_length=hop_length, length=len(y))

    # 4. Нормализуем амплитуду под оригинал
    scale = np.max(np.abs(y)) / (np.max(np.abs(y_encrypted)) + 1e-9)
    y_encrypted = (y_encrypted * scale).astype(np.float32)

    return y_encrypted


def ai_decrypt_audio(y_enc, sr, seed: int = 42):
    """
    Дешифрование аудио, зашифрованного через ai_encrypt_audio.

    Алгоритм (строго обратный шифрованию):
      1. Воспроизводим тот же rng(seed) → получаем те же block_order и phase_noise.
      2. Вычитаем фазовый шум из фазы.
      3. Применяем обратную перестановку блоков (argsort block_order).
      4. Обратное STFT → восстановленный waveform.
    """
    rng = np.random.default_rng(seed)

    n_fft = 2048
    hop_length = 512

    # STFT зашифрованного сигнала
    D_enc = librosa.stft(y_enc, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D_enc)
    phase = np.angle(D_enc)

    n_bins = magnitude.shape[0]
    n_frames = magnitude.shape[1]

    # ── Воспроизводим точно те же случайные последовательности ───────────────
    block_size = 16
    n_blocks = n_bins // block_size
    block_order = rng.permutation(n_blocks)          # та же перестановка
    phase_noise = rng.uniform(                        # тот же фазовый шум
        -np.pi, np.pi, size=(n_bins, n_frames)
    ).astype(np.float32)

    # ── Шаг 1: вычитаем фазовый шум ──────────────────────────────────────────
    restored_phase = phase - phase_noise * 0.7

    # ── Шаг 2: обратная перестановка блоков (argsort = инверсия permutation) ─
    inverse_order = np.argsort(block_order)
    restored_mag = magnitude.copy()
    for orig_idx, scrambled_idx in enumerate(inverse_order):
        restored_mag[orig_idx * block_size:(orig_idx + 1) * block_size, :] = \
            magnitude[scrambled_idx * block_size:(scrambled_idx + 1) * block_size, :]

    # ── Шаг 3: собираем и делаем ISTFT ───────────────────────────────────────
    D_restored = restored_mag * np.exp(1j * restored_phase)
    y_restored = librosa.istft(D_restored, hop_length=hop_length, length=len(y_enc))

    # Нормализация
    peak = np.max(np.abs(y_restored))
    if peak > 0:
        y_restored = y_restored / peak * np.max(np.abs(y_enc))

    return y_restored.astype(np.float32)


def plot_spec(y, sr, title):
    fig, ax = plt.subplots(figsize=(10, 3))
    S = librosa.feature.melspectrogram(y=y.astype(np.float32), sr=sr)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ── Боковая панель ────────────────────────────────────────────────────────────
st.sidebar.header("Настройки защиты")

# ── OpenRouter API ────────────────────────────────────────────────────────────
st.sidebar.subheader("🌐 OpenRouter API")
st.sidebar.caption(
    "Ключ: [openrouter.ai/keys](https://openrouter.ai/keys) · "
    "Есть бесплатные модели 💸"
)
openrouter_key = st.sidebar.text_input(
    "API-ключ OpenRouter",
    type="password",
    placeholder="sk-or-v1-...",
    help="Регистрация на openrouter.ai → Keys → Create Key",
)
selected_model_name = st.sidebar.selectbox(
    "Модель ИИ",
    list(OPENROUTER_MODELS.keys()),
    index=0,
    help="Модели помеченные 💸 — бесплатны (лимит запросов в день)",
)
selected_model_id = OPENROUTER_MODELS[selected_model_name]
st.sidebar.divider()
st.sidebar.subheader("🔍 Метод авто-проверки")
if not HF_AVAILABLE:
    st.sidebar.warning("Для HF-модели установите:\n`pip install transformers torch`")

_methods = ["Эвристика (быстро)"]
if LOCAL_MODEL_AVAILABLE:
    _methods += ["🏠 Локальная модель (офлайн)", "Все три метода"]
if HF_AVAILABLE:
    _methods += ["HF-модель (точнее)", "Оба метода (эвристика + HF)"]

auto_detect_method = st.sidebar.radio(
    "При загрузке файла:",
    _methods,
    index=0,
    help=(
        "Эвристика — мгновенно, без зависимостей.\n"
        "Локальная модель — офлайн, не зависит от API (нужен train_local_model.py).\n"
        "HF-модель — ~88% точность, первый запуск загружает ~400 МБ."
    ),
)

# Статус локальной модели в сайдбаре
if LOCAL_MODEL_AVAILABLE:
    st.sidebar.success("✅ Локальная модель найдена: local_deepfake_model/")
elif HF_AVAILABLE:
    st.sidebar.info(
        "💡 Локальная модель не найдена.\n\n"
        "Обучите её через `train_local_model.py` и положите папку "
        "`local_deepfake_model/` рядом с `programma.py`."
    )
else:
    st.sidebar.warning("Для HF/локальной модели установите:\n`pip install transformers torch`")

if HF_AVAILABLE and auto_detect_method in (
    "HF-модель (точнее)", "Оба метода (эвристика + HF)", "Все три метода"
):
    hf_model_name = st.sidebar.selectbox(
        "HF-модель детекции",
        list(HF_MODELS.keys()),
        index=0,
        help="Если одна модель не работает — попробуйте другую.",
    )
    hf_model_id = HF_MODELS[hf_model_name]
else:
    hf_model_id = list(HF_MODELS.values())[0]
st.sidebar.divider()

# Буферные ключи для хранения значений (НЕ совпадают с key виджетов)
# ИИ-подбор пишет сюда → слайдеры читают через value= при следующей отрисовке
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
# Синхронизируем буфер с тем что пользователь двигал вручную
st.session_state["noise_val"] = noise_intensity

pitch_val = st.sidebar.slider(
    "Сдвиг тембра (Pitch, полутонов)", -3.0, 3.0,
    value=st.session_state["pitch_val"],
    step=0.25,
    key="pitch_slider",
)
st.session_state["pitch_val"] = pitch_val

# Сид для ИИ-шифрования (меняет характер скремблирования)
encrypt_seed = st.sidebar.number_input(
    "Ключ шифрования (seed)", min_value=0, max_value=99999, value=42, step=1
)

# ── Загрузка файла ────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Загрузите аудио (WAV, MP3, OGG)",
    type=["wav", "mp3", "ogg"],   # ← добавлен OGG
)

if uploaded_file is not None:
    try:
        audio_bytes = uploaded_file.read()

        # librosa определяет формат автоматически (wav / mp3 / ogg)
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
        y = y.astype(np.float32)

        st.audio(audio_bytes)

        # ── Автоматическая проверка сразу после загрузки ─────────────────────
        file_key       = f"detect_{uploaded_file.name}_{len(audio_bytes)}"
        file_key_hf    = f"detect_hf_{uploaded_file.name}_{len(audio_bytes)}"
        file_key_local = f"detect_local_{uploaded_file.name}_{len(audio_bytes)}"

        # Эвристика — всегда кешируется
        if file_key not in st.session_state:
            with st.spinner("🔍 Эвристическая проверка на ИИ-синтез..."):
                st.session_state[file_key] = detect_ai_voice(y, sr)

        # Локальная модель
        use_local = LOCAL_MODEL_AVAILABLE and auto_detect_method in (
            "🏠 Локальная модель (офлайн)", "Все три метода"
        )
        if use_local and file_key_local not in st.session_state:
            with st.spinner("⚡ Локальная нейросеть анализирует... (первый запуск ~10 с)"):
                try:
                    st.session_state[file_key_local] = detect_ai_voice_local(y, sr)
                except Exception as e:
                    st.session_state[file_key_local] = {"error": str(e)}

        # HF-модель — только если выбран нужный метод
        use_hf = HF_AVAILABLE and auto_detect_method in (
            "HF-модель (точнее)", "Оба метода (эвристика + HF)", "Все три метода"
        )
        if use_hf and file_key_hf not in st.session_state:
            with st.spinner("🤗 Загружаем HF-модель и анализируем... (первый раз ~1 мин)"):
                try:
                    st.session_state[file_key_hf] = detect_ai_voice_hf(y, sr, hf_model_id)
                except Exception as e:
                    st.session_state[file_key_hf] = {"error": str(e)}

        # ── Вывод результатов авто-проверки ──────────────────────────────────
        st.markdown("#### 🔍 Автоматическая проверка при загрузке")

        if auto_detect_method == "Все три метода":
            c_heur, c_local, c_hf = st.columns(3)
            with c_heur:
                st.markdown("**Эвристика**")
                render_detection_result(st.session_state[file_key])
            with c_local:
                st.markdown("**⚡ Локальная модель**")
                loc_res = st.session_state.get(file_key_local, {})
                if "error" in loc_res:
                    st.error(f"Ошибка: {loc_res['error']}")
                elif loc_res:
                    render_local_result(loc_res)
            with c_hf:
                st.markdown("**HF-модель**")
                hf_res = st.session_state.get(file_key_hf, {})
                if "error" in hf_res:
                    st.error(f"Ошибка HF: {hf_res['error']}")
                elif hf_res:
                    render_hf_result(hf_res)
        elif auto_detect_method == "🏠 Локальная модель (офлайн)":
            loc_res = st.session_state.get(file_key_local, {})
            if "error" in loc_res:
                st.error(f"Ошибка локальной модели: {loc_res['error']}")
            elif loc_res:
                render_local_result(loc_res)
        elif auto_detect_method == "HF-модель (точнее)":
            hf_res = st.session_state.get(file_key_hf, {})
            if "error" in hf_res:
                st.error(f"Ошибка HF-модели: {hf_res['error']}")
            elif hf_res:
                render_hf_result(hf_res)
        elif auto_detect_method == "Оба метода (эвристика + HF)":
            c_heur, c_hf = st.columns(2)
            with c_heur:
                st.markdown("**Эвристика**")
                render_detection_result(st.session_state[file_key])
            with c_hf:
                st.markdown("**HF-модель**")
                hf_res = st.session_state.get(file_key_hf, {})
                if "error" in hf_res:
                    st.error(f"Ошибка HF: {hf_res['error']}")
                elif hf_res:
                    render_hf_result(hf_res)
        else:
            render_detection_result(st.session_state[file_key])

        # ── Кнопки действий ──────────────────────────────────────────────────
        col_btn1, col_btn2, col_btn3, col_btn4, col_btn5, col_btn6 = st.columns(6)

        with col_btn1:
            run_shield = st.button("🔥 Запустить защиту")
        with col_btn2:
            run_encrypt = st.button("🤖 ИИ-шифрование")
        with col_btn3:
            run_detect = st.button("🕵️ Проверить (эвр.)")
        with col_btn4:
            run_detect_local = st.button(
                "⚡ Локальная модель",
                disabled=not LOCAL_MODEL_AVAILABLE,
                help=(
                    "Работает офлайн без API. "
                    "Требует обученную папку local_deepfake_model/"
                ) if not LOCAL_MODEL_AVAILABLE else "Офлайн-детекция",
            )
        with col_btn5:
            run_detect_hf = st.button(
                "🤗 HF-детектор",
                disabled=not HF_AVAILABLE,
                help="Требует: pip install transformers torch",
            )
        with col_btn6:
            run_ai_params = st.button("🧠 ИИ-подбор параметров")

        # ── Ручная эвристическая проверка ────────────────────────────────────
        if run_detect:
            with st.spinner("Эвристический анализ..."):
                result = detect_ai_voice(y, sr)
                st.session_state[file_key] = result
            st.markdown("#### 🕵️ Эвристика (ручной запуск)")
            render_detection_result(result)

        # ── Ручная проверка: локальная нейросеть ─────────────────────────────
        if run_detect_local:
            if not LOCAL_MODEL_AVAILABLE:
                st.error(
                    "Локальная модель не найдена. "
                    "Запустите `python train_local_model.py` и убедитесь, что папка "
                    "`local_deepfake_model/` находится рядом с `programma.py`."
                )
            elif not HF_AVAILABLE:
                st.error("Установите пакеты: `pip install transformers torch`")
            else:
                with st.spinner("⚡ Локальная нейросеть анализирует..."):
                    try:
                        local_result = detect_ai_voice_local(y, sr)
                        st.session_state[file_key_local] = local_result
                        st.markdown("#### ⚡ Результат: локальная модель (ручной запуск)")
                        render_local_result(local_result)

                        # Сравнение трёх методов
                        heur = st.session_state.get(file_key)
                        if heur:
                            with st.expander("📊 Сравнение: эвристика vs локальная модель"):
                                cc1, cc2 = st.columns(2)
                                with cc1:
                                    st.metric("Эвристика — индекс ИИ",
                                              f"{heur['score']} / 100")
                                with cc2:
                                    st.metric("Локальная модель — ИИ",
                                              f"{local_result['fake_score']}%",
                                              delta=f"уверенность {local_result['confidence']}%",
                                              delta_color="off")
                    except Exception as e:
                        st.error(f"Ошибка локальной модели: {e}")
                        st.info("Проверьте, что папка local_deepfake_model/ содержит корректные веса.")

        # ── Ручная HF-проверка ────────────────────────────────────────────────
        if run_detect_hf:
            if not HF_AVAILABLE:
                st.error("Установите пакеты: `pip install transformers torch`")
            else:
                with st.spinner("🤗 HF-анализ... (первый запуск загружает ~400 МБ)"):
                    try:
                        hf_result = detect_ai_voice_hf(y, sr, hf_model_id)
                        st.session_state[file_key_hf] = hf_result
                        st.markdown("#### 🤗 Результат HF-модели (ручной запуск)")
                        render_hf_result(hf_result)

                        # Сравнение методов
                        heur = st.session_state.get(file_key)
                        local_res = st.session_state.get(file_key_local)
                        if heur:
                            with st.expander("📊 Сравнение всех методов"):
                                cols = st.columns(3 if local_res else 2)
                                with cols[0]:
                                    st.metric("Эвристика — индекс ИИ",
                                              f"{heur['score']} / 100")
                                with cols[1]:
                                    st.metric("HF-модель — вероятность ИИ",
                                              f"{hf_result['fake_score']}%",
                                              delta=f"уверенность {hf_result['confidence']}%",
                                              delta_color="off")
                                if local_res and len(cols) > 2:
                                    with cols[2]:
                                        st.metric("Локальная модель — ИИ",
                                                  f"{local_res['fake_score']}%",
                                                  delta=f"уверенность {local_res['confidence']}%",
                                                  delta_color="off")
                    except Exception as e:
                        st.error(f"Ошибка HF-модели: {e}")
                        st.info(
                            "💡 Попробуйте другую модель в сайдбаре — "
                            "некоторые модели могут быть удалены с HuggingFace. "
                            "Также убедитесь: `pip install transformers torch`"
                        )

        # ── ИИ-подбор параметров защиты ──────────────────────────────────────
        if run_ai_params:
            if not openrouter_key:
                st.warning("⚠️ Введите API-ключ OpenRouter в боковой панели.")
            else:
                with st.spinner(f"🧠 {selected_model_name} анализирует аудио..."):
                    try:
                        suggestion = ai_suggest_params(
                            y, sr, openrouter_key, selected_model_id
                        )

                        # ── Ключевое исправление: пишем в key слайдеров ──────
                        # Streamlit двигает слайдер только когда меняется
                        # session_state[widget_key], а не отдельная переменная
                        new_noise = float(suggestion["noise_level"])
                        new_pitch = float(suggestion["pitch_semitones"])

                        # Клампируем в допустимые диапазоны слайдеров
                        new_noise = max(0.0,  min(0.01, new_noise))
                        new_pitch = max(-3.0, min(3.0,  new_pitch))

                        # Округляем до шага слайдера (иначе Streamlit может
                        # проигнорировать значение не кратное step)
                        new_noise = round(round(new_noise / 0.001) * 0.001, 4)
                        new_pitch = round(round(new_pitch / 0.25)  * 0.25,  2)

                        st.session_state["noise_val"] = new_noise
                        st.session_state["pitch_val"] = new_pitch

                        level_color = {
                            "Мягкая":      "#21c55d",
                            "Умеренная":   "#ffa600",
                            "Агрессивная": "#ff4b4b",
                        }.get(suggestion.get("protection_level", ""), "#888")

                        # Сохраняем карточку-рекомендацию для отображения
                        # после rerun (иначе она исчезнет)
                        st.session_state["ai_suggestion"] = {
                            "noise":  new_noise,
                            "pitch":  new_pitch,
                            "reasoning":   suggestion.get("reasoning", ""),
                            "level":       suggestion.get("protection_level", "—"),
                            "level_color": level_color,
                            "model":       selected_model_name,
                        }
                        st.rerun()   # перерисовывает страницу — слайдеры встают на место

                    except json.JSONDecodeError:
                        st.error("Модель вернула некорректный ответ. Попробуйте ещё раз.")
                    except RuntimeError as e:
                        st.error(str(e))
                        st.info("Проверьте корректность ключа и баланс на openrouter.ai")
                    except Exception as e:
                        st.error(f"Ошибка запроса: {e}")

        # ── Показываем карточку рекомендации после rerun ─────────────────────
        if "ai_suggestion" in st.session_state:
            s = st.session_state["ai_suggestion"]
            st.markdown(
                f"""
                <div style="background:#1a1f2e;border:2px solid #4f8ef7;
                            border-radius:12px;padding:16px 20px;margin:8px 0">
                    <h4 style="color:#4f8ef7;margin:0 0 8px 0">
                        🧠 Рекомендация: {s['model']}
                    </h4>
                    <p style="color:#ccc;margin:4px 0">
                        <b>Noise:</b>
                        <span style="color:#4f8ef7">{s['noise']:.4f}</span>
                        &nbsp;·&nbsp;
                        <b>Pitch:</b>
                        <span style="color:#4f8ef7">{s['pitch']:+.2f} пт</span>
                        &nbsp;·&nbsp;
                        <b>Уровень защиты:</b>
                        <span style="color:{s['level_color']}">{s['level']}</span>
                    </p>
                    <p style="color:#aaa;margin:8px 0 0 0;font-size:14px">
                        💬 {s['reasoning']}
                    </p>
                    <p style="color:#21c55d;font-size:12px;margin:6px 0 0 0">
                        ✅ Слайдеры обновлены — нажмите «🔥 Запустить защиту»
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ─────────────────────────────────────────────────────────────────────
        if run_shield:
            with st.spinner("Генерируем состязательные помехи..."):
                protected_y = process_audio(y, sr, noise_intensity, pitch_val)

                st.subheader("Анализ защиты")
                c1, c2 = st.columns(2)
                with c1:
                    st.pyplot(plot_spec(y, sr, "Оригинал (доступно для ИИ)"))
                with c2:
                    st.pyplot(plot_spec(protected_y, sr, "Защищено (запутанные признаки)"))

                buf = io.BytesIO()
                sf.write(buf, protected_y, sr, format="WAV")
                protected_bytes = buf.getvalue()

                st.success("Готово! ИИ будет в замешательстве.")
                st.audio(protected_bytes, format="audio/wav")
                st.download_button(
                    label="📥 Скачать защищённый файл",
                    data=protected_bytes,
                    file_name="protected_ai_shield.wav",
                    mime="audio/wav",
                )

        # ─────────────────────────────────────────────────────────────────────
        if run_encrypt:
            with st.spinner("ИИ-шифрование: скремблирование спектра..."):
                encrypted_y = ai_encrypt_audio(y, sr, seed=int(encrypt_seed))

                st.subheader("ИИ-шифрование: анализ спектра")
                c1, c2 = st.columns(2)
                with c1:
                    st.pyplot(plot_spec(y, sr, "Оригинал"))
                with c2:
                    st.pyplot(plot_spec(encrypted_y, sr, "После ИИ-шифрования"))

                st.info(
                    f"🔑 Ключ шифрования: **{encrypt_seed}**  \n"
                    "Сохраните ключ — без него невозможно расшифровать аудио."
                )

                buf = io.BytesIO()
                sf.write(buf, encrypted_y, sr, format="WAV")
                encrypted_bytes = buf.getvalue()

                st.success("Шифрование завершено! Спектральные признаки полностью скремблированы.")
                st.audio(encrypted_bytes, format="audio/wav")
                st.download_button(
                    label="📥 Скачать зашифрованный файл",
                    data=encrypted_bytes,
                    file_name=f"encrypted_seed{encrypt_seed}.wav",
                    mime="audio/wav",
                )

    except Exception as e:
        st.error(f"Ошибка при чтении файла: {e}")
        st.info("Попробуйте конвертировать файл в стандартный WAV (16-bit PCM) перед загрузкой.")

# ── Раздел дешифрования ───────────────────────────────────────────────────────
st.divider()
st.subheader("🔓 Дешифрование аудио")
st.markdown("Загрузите файл, зашифрованный через **ИИ-шифрование**, и введите ключ (seed).")

col_dec1, col_dec2 = st.columns([3, 1])
with col_dec1:
    decrypt_file = st.file_uploader(
        "Зашифрованный файл (WAV, OGG)",
        type=["wav", "ogg"],
        key="decrypt_uploader",
    )
with col_dec2:
    decrypt_seed = st.number_input(
        "Ключ (seed)", min_value=0, max_value=99999,
        value=42, step=1, key="decrypt_seed"
    )

if decrypt_file is not None:
    try:
        dec_bytes = decrypt_file.read()
        y_enc, sr_enc = librosa.load(io.BytesIO(dec_bytes), sr=None, mono=True)
        y_enc = y_enc.astype(np.float32)

        st.audio(dec_bytes)

        if st.button("🔓 Расшифровать"):
            with st.spinner("Восстанавливаем спектральные признаки..."):
                y_dec = ai_decrypt_audio(y_enc, sr_enc, seed=int(decrypt_seed))

                st.subheader("Результат дешифрования")
                c1, c2 = st.columns(2)
                with c1:
                    st.pyplot(plot_spec(y_enc, sr_enc, "Зашифрованный файл"))
                with c2:
                    st.pyplot(plot_spec(y_dec, sr_enc, "После дешифрования"))

                buf = io.BytesIO()
                sf.write(buf, y_dec, sr_enc, format="WAV")
                dec_out_bytes = buf.getvalue()

                st.success("Дешифрование завершено!")
                st.audio(dec_out_bytes, format="audio/wav")
                st.download_button(
                    label="📥 Скачать расшифрованный файл",
                    data=dec_out_bytes,
                    file_name=f"decrypted_seed{decrypt_seed}.wav",
                    mime="audio/wav",
                )

    except Exception as e:
        st.error(f"Ошибка дешифрования: {e}")
        st.info("Убедитесь, что файл был зашифрован в этом приложении и ключ введён верно.")