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
