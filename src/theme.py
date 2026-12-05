"""Dynamic CSS theme generator supporting Light/Dark modes and lightweight micro-animations."""

import streamlit as st
from src.config import THEME_PALETTES


def inject_custom_theme(theme_mode: str) -> None:
    """Inject theme-aware CSS variables, widget contrast rules, and smooth micro-animations."""
    palette = THEME_PALETTES.get(theme_mode, THEME_PALETTES["light"])
    is_dark = theme_mode == "dark"

    input_bg = "#1E293B" if is_dark else "#FFFFFF"
    input_border = "#334155" if is_dark else "#CBD5E1"
    header_bg = "#0B0F19" if is_dark else "#F8FAFC"
    code_bg = "#1E293B" if is_dark else "#F1F5F9"
    alert_bg = "#1E293B" if is_dark else "#F1F5F9"
    placeholder_color = "#94A3B8" if is_dark else "#64748B"

    css = f"""
    <style>
        /* Keyframe micro-animations */
        @keyframes fadeInUp {{
            from {{
                opacity: 0;
                transform: translateY(12px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            .ps-animate, .ps-kpi-card, .ps-profile-card {{
                animation: none !important;
                transition: none !important;
            }}
        }}

        /* Main application, top header bar, and sidebar surfaces */
        .stApp {{
            background-color: {palette["page_bg"]};
            color: {palette["text_primary"]};
            transition: background-color 0.25s ease, color 0.25s ease;
        }}

        header[data-testid="stHeader"] {{
            background-color: {header_bg} !important;
            color: {palette["text_primary"]} !important;
        }}

        section[data-testid="stSidebar"] {{
            background-color: {palette["sidebar_bg"]} !important;
            border-right: 1px solid {palette["card_border"]};
        }}

        /* Enforce legible typography across all native Streamlit widgets */
        .stApp p,
        .stApp span,
        .stApp label,
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stCaptionContainer"] p,
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricValue"] div {{
            color: {palette["text_primary"]} !important;
        }}

        /* Style text inputs, number inputs, date inputs, text areas, and select boxes */
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        [data-testid="stDateInput"] input,
        [data-testid="stDateInput"] > div > div,
        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            color: {palette["text_primary"]} !important;
            border-color: {input_border} !important;
        }}

        input::placeholder,
        textarea::placeholder {{
            color: {placeholder_color} !important;
            opacity: 1 !important;
        }}

        .stNumberInput button {{
            background-color: {input_bg} !important;
            color: {palette["text_primary"]} !important;
            border-color: {input_border} !important;
        }}

        /* Alert Banners (st.success, st.error, st.warning, st.info) */
        [data-testid="stAlert"] {{
            background-color: {alert_bg} !important;
            border: 1px solid {input_border} !important;
            border-left: 5px solid {palette["accent_primary"]} !important;
            border-radius: 10px !important;
        }}

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] strong,
        [data-testid="stAlert"] div {{
            color: {palette["text_primary"]} !important;
        }}

        /* Primary Action Buttons */
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {{
            background-color: {palette["accent_primary"]} !important;
            color: #FFFFFF !important;
            border: none !important;
        }}

        .stButton > button[kind="primary"] p,
        .stButton > button[data-testid="stBaseButton-primary"] p {{
            color: #FFFFFF !important;
        }}

        /* Download & Secondary Buttons */
        .stDownloadButton > button,
        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"] {{
            background-color: {input_bg} !important;
            color: {palette["text_primary"]} !important;
            border: 1px solid {input_border} !important;
        }}

        .stDownloadButton > button p,
        .stDownloadButton > button span,
        .stButton > button[kind="secondary"] p,
        .stButton > button[data-testid="stBaseButton-secondary"] p {{
            color: {palette["text_primary"]} !important;
        }}

        .stDownloadButton > button:hover {{
            border-color: {palette["accent_primary"]} !important;
        }}

        /* Navigation Tabs */
        button[data-baseweb="tab"] p {{
            color: {palette["text_secondary"]} !important;
            font-weight: 600;
        }}

        button[data-baseweb="tab"][aria-selected="true"] p {{
            color: {palette["accent_primary"]} !important;
        }}

        /* Inline code badges */
        code {{
            background-color: {code_bg} !important;
            color: {palette["text_primary"]} !important;
            padding: 0.15rem 0.4rem;
            border-radius: 6px;
        }}

        /* Header Hero Banner */
        .ps-hero {{
            background: {palette["card_bg"]};
            border: 1px solid {palette["card_border"]};
            border-left: 5px solid {palette["accent_primary"]};
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            animation: fadeInUp 0.35s ease-out both;
        }}

        .ps-hero-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {palette["text_primary"]} !important;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }}

        .ps-hero-subtitle {{
            font-size: 0.92rem;
            color: {palette["text_secondary"]} !important;
            margin: 0;
        }}

        /* Application Profile Card */
        .ps-profile-card {{
            background: {palette["card_bg"]};
            border: 1px solid {palette["card_border"]};
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.1rem;
            display: flex;
            align-items: center;
            gap: 1.15rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            animation: fadeInUp 0.4s ease-out both;
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }}

        .ps-profile-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        }}

        .ps-app-icon {{
            width: 72px;
            height: 72px;
            border-radius: 16px;
            object-fit: cover;
            border: 1px solid {palette["card_border"]};
            flex-shrink: 0;
        }}

        .ps-app-title {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {palette["text_primary"]} !important;
            margin: 0 0 0.2rem 0;
        }}

        .ps-app-meta {{
            font-size: 0.86rem;
            color: {palette["text_secondary"]} !important;
            margin: 0 0 0.45rem 0;
        }}

        .ps-badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}

        .ps-badge {{
            background: {palette["page_bg"]};
            border: 1px solid {palette["card_border"]};
            color: {palette["text_primary"]} !important;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }}

        /* KPI Summary Cards */
        .ps-kpi-card {{
            background: {palette["card_bg"]};
            border: 1px solid {palette["card_border"]};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            animation: fadeInUp 0.45s ease-out both;
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            height: 100%;
        }}

        .ps-kpi-card:hover {{
            transform: translateY(-3px);
            border-color: {palette["accent_primary"]};
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.09);
        }}

        .ps-kpi-label {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {palette["text_secondary"]} !important;
            margin-bottom: 0.35rem;
        }}

        .ps-kpi-value {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {palette["text_primary"]};
            line-height: 1.2;
            margin-bottom: 0.2rem;
        }}

        .ps-kpi-sub {{
            font-size: 0.8rem;
            color: {palette["text_secondary"]} !important;
        }}

        /* Welcome Guide Cards */
        .ps-guide-card {{
            background: {palette["card_bg"]};
            border: 1px solid {palette["card_border"]};
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            animation: fadeInUp 0.4s ease-out both;
            transition: transform 0.25s ease;
        }}

        .ps-guide-card:hover {{
            transform: translateY(-2px);
        }}

        /* Smooth button transitions */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            transform: translateY(-1px);
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)