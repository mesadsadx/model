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
