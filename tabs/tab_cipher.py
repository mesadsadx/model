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
