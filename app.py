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
