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
