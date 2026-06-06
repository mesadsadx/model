# AI Audio Shield — Redesign Spec
**Date:** 2026-06-02  
**Scope:** Full rewrite — code architecture + UI/UX

---

## 1. Goal

Rewrite `programma.py` (1230-line monolith) into a modular Streamlit app with:
- Clean separation between business logic and UI
- Vercel/Linear dark UI style
- Tab-based navigation
- Eliminate ~200 lines of duplicated HTML rendering

---

## 2. File Structure

```
AI-Audio-Shield/
├── app.py                  # Entry point: page config, CSS injection, st.tabs()
├── ui/
│   ├── __init__.py
│   ├── theme.py            # inject_css() — Vercel dark theme
│   └── components.py       # render_result_card(), render_progress_bar()
├── core/
│   ├── __init__.py
│   ├── detector.py         # Heuristic + HF + local model detection (no streamlit imports)
│   ├── processor.py        # process_audio(), ai_encrypt_audio(), ai_decrypt_audio()
│   └── llm.py              # OpenRouter client + ai_suggest_params()
└── tabs/
    ├── tab_detect.py       # "Обнаружение" tab
    ├── tab_protect.py      # "Защита" tab
    └── tab_cipher.py       # "Шифрование / Дешифрование" tab
```

**Dependency rule:** `core/` must not import `streamlit`. `tabs/` imports from `core/` and `ui/`. `app.py` imports from `tabs/`.

---

## 3. UI/UX Design

### Theme (ui/theme.py)
- Background: `#0a0a0a` (near-black, like Vercel)
- Surface: `#111111` cards with `#1a1a1a` borders
- Accent: `#e2e8f0` (primary text), `#64748b` (muted)
- Status colors: success `#22c55e`, warning `#f59e0b`, danger `#ef4444`
- Font: system-ui stack
- Inject via `st.markdown("<style>...</style>", unsafe_allow_html=True)`

### Layout
- **Header:** `🛡️ AI Audio Shield` h1 + subtitle + status badges (local model, HF availability) inline
- **Sidebar:** OpenRouter API section → Detection method radio → Protection sliders (noise, pitch) → Encrypt seed
- **Main area:** 4 tabs via `st.tabs()`

### Tabs
| Tab | Content |
|-----|---------|
| `🔍 Обнаружение` | File uploader → auto-run detection on upload → results |
| `🔥 Защита` | Requires file loaded in Detect tab → AI param suggestion button → Run shield → download |
| `🔐 Шифрование` | File uploader (or reuse from Detect) → encrypt → spectrogram diff → download |
| `🔓 Дешифрование` | File uploader + seed input → decrypt → download |

### Result Card (ui/components.py)
Single `render_result_card()` function replaces three duplicate `render_*_result()` functions:

```python
def render_result_card(
    fake_pct: float,
    real_pct: float,
    confidence: float,
    model_name: str,
    raw_labels: dict | None = None,
)
```

Verdict thresholds: fake >= 65 → AI (red), 40-64 → ambiguous (amber), < 40 → human (green).

Progress bar: single `render_progress_bar(real_pct, fake_pct, color)` component.

---

## 4. Core Modules

### core/detector.py
Three public functions, no Streamlit:
- `detect_heuristic(y: np.ndarray, sr: int) -> DetectionResult` — 6-feature heuristic
- `detect_hf(y: np.ndarray, sr: int, model_id: str) -> DetectionResult` — HF pipeline
- `detect_local(y: np.ndarray, sr: int) -> DetectionResult` — local wav2vec2

`DetectionResult` is a dataclass:
```python
@dataclass
class DetectionResult:
    fake_score: float
    real_score: float
    confidence: float
    model: str
    raw_labels: dict
    details: dict | None = None  # heuristic only
```

`@st.cache_resource` decorators stay on model loaders but move into `detector.py` (streamlit cache is allowed in core since it's a decorator, not UI).

### core/processor.py
Three public functions:
- `protect(y, sr, noise_level, pitch_semitones) -> np.ndarray`
- `encrypt(y, sr, seed) -> np.ndarray`
- `decrypt(y, sr, seed) -> np.ndarray`

### core/llm.py
- `suggest_params(y, sr, api_key, model_id) -> SuggestionResult` — OpenRouter REST call
- `SuggestionResult` dataclass: noise_level, pitch_semitones, reasoning, protection_level

---

## 5. Session State

Shared audio (loaded in Detect tab, reusable in Protect/Cipher):
- `st.session_state["audio_y"]` — np.ndarray float32
- `st.session_state["audio_sr"]` — int
- `st.session_state["audio_name"]` — str

Detection cache keys remain file-based (`detect_{name}_{size}`).

AI suggestion stored as `st.session_state["ai_suggestion"]` dict — unchanged from current.

Slider sync: `noise_val` and `pitch_val` buffer keys — unchanged.

---

## 6. Error Handling

No changes to error handling logic — all existing try/except blocks preserved as-is.

---

## 7. What Does NOT Change

- All detection algorithms (heuristic coefficients, HF label normalization, local model inference)
- All audio processing algorithms (pedalboard chain, STFT scrambling, decrypt inverse)
- OpenRouter REST request logic
- `train_local_model.py` — not touched
- Supported formats: WAV, MP3, OGG

---

## 8. Out of Scope

- Adding new features
- Changing detection accuracy
- Multi-language support
- Authentication
