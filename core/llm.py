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
