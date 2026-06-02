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
