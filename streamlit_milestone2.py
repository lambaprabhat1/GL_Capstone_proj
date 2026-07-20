"""Streamlit dashboard for the Investor Interest Classification model.

Run from the folder that contains this file and investor_interest_model.joblib:
    streamlit run streamlit_milestone2.py

Note: this revision only restyles the dashboard (theme, layout, typography).
All preprocessing, model loading, and prediction logic is unchanged.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Investor Interest Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).with_name("investor_interest_model.joblib")


# ---------------------------------------------------------------------------
# Visual theme — CSS and small HTML helpers only. No model logic lives here.
# Palette: institutional navy + emerald (growth) + muted gold accents.
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy-900: #081C33;
    --navy-800: #0A2540;
    --navy-700: #10375C;
    --teal-500: #0E9F6E;
    --teal-600: #0B7A56;
    --gold-400: #E8B349;
    --ink-900: #17233B;
    --ink-600: #47566F;
    --ink-400: #7A879E;
    --line: #E2E9F3;
    --card: #FFFFFF;
}

/* ---- App canvas ---- */
.stApp {
    background:
        radial-gradient(1100px 420px at 88% -12%, rgba(14, 159, 110, 0.10), transparent 60%),
        linear-gradient(180deg, #F5F8FC 0%, #EEF3F9 100%);
}
[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* ---- Typography ---- */
html, body, p, label, input, textarea, button {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', 'Inter', 'Segoe UI', sans-serif;
    color: var(--ink-900);
    letter-spacing: -0.01em;
}
hr { border-color: var(--line); }

/* ---- Sidebar: dark navy panel ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(185deg, var(--navy-900) 0%, var(--navy-700) 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] *:not(input) {
    color: #E8EFF9 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #9DB3CF !important;
}
/* Streamlit's default red accent -> shift toward the emerald palette */
[data-testid="stSidebar"] .stSlider,
[data-testid="stSidebar"] .stRadio {
    filter: hue-rotate(155deg) saturate(0.85);
}

/* Sidebar brand chip */
.ip-side-brand {
    display: flex; align-items: center; gap: 0.65rem;
    padding: 0.85rem 0.95rem; margin: 0.1rem 0 0.5rem;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 14px;
}
.ip-side-brand .ip-logo {
    width: 38px; height: 38px; flex: 0 0 38px; border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, var(--teal-600), #1FC08E);
    font-size: 1.1rem;
}
.ip-side-brand .ip-brand-name { font-weight: 700; font-size: 0.95rem; }
.ip-side-brand .ip-brand-sub {
    font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: #9DB3CF !important;
}

/* ---- Hero banner ---- */
.ip-hero {
    position: relative; overflow: hidden;
    border-radius: 20px;
    padding: 2rem 2.2rem 1.9rem;
    margin-bottom: 1.1rem;
    background:
        radial-gradient(600px 240px at 12% -30%, rgba(232, 179, 73, 0.20), transparent 60%),
        radial-gradient(700px 300px at 96% 135%, rgba(14, 159, 110, 0.35), transparent 60%),
        linear-gradient(120deg, var(--navy-900) 0%, var(--navy-800) 55%, #0D3B57 100%);
    box-shadow: 0 18px 40px rgba(8, 28, 51, 0.28);
}
.ip-hero-badge {
    display: inline-block;
    padding: 0.32rem 0.75rem;
    border-radius: 999px;
    border: 1px solid rgba(232, 179, 73, 0.45);
    background: rgba(232, 179, 73, 0.12);
    color: #F3CF87;
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 0.16em; text-transform: uppercase;
    margin-bottom: 0.85rem;
}
.ip-hero h1 { color: #FFFFFF; margin: 0 0 0.35rem 0; font-size: 2.05rem; }
.ip-hero p { color: #BCD0E5; margin: 0; font-size: 1.02rem; max-width: 62ch; }

/* ---- Project description ---- */
.ip-about {
    margin: 1.05rem 0;
    padding: 1.1rem 1.25rem;
    border: 1px solid var(--line);
    border-left: 4px solid var(--teal-500);
    border-radius: 14px;
    background: var(--card);
    box-shadow: 0 8px 20px rgba(8, 28, 51, 0.05);
}
.ip-about-title {
    color: var(--ink-900);
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}
.ip-about p {
    color: var(--ink-600);
    font-size: 0.94rem;
    line-height: 1.55;
    margin: 0;
}

/* ---- Section headers ---- */
.ip-section { display: flex; gap: 0.75rem; align-items: flex-start; margin: 1.05rem 0 0.45rem; }
.ip-section .ip-ico {
    width: 40px; height: 40px; flex: 0 0 40px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center; font-size: 1.05rem;
    background: linear-gradient(135deg, rgba(14, 159, 110, 0.14), rgba(10, 37, 64, 0.08));
    border: 1px solid var(--line);
}
.ip-section .ip-sec-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-weight: 700; font-size: 1.08rem; color: var(--ink-900);
}
.ip-section .ip-sec-sub { font-size: 0.85rem; color: var(--ink-600); margin-top: 0.1rem; }

/* ---- Form columns as cards ---- */
[data-testid="stColumn"], [data-testid="column"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 0.9rem 1.15rem 1.25rem;
    box-shadow: 0 8px 24px rgba(8, 28, 51, 0.06);
}

/* ---- Idle / result panel (signature element) ---- */
.ip-idle {
    border: 1px dashed #B9C8DC;
    background: rgba(255, 255, 255, 0.75);
    border-radius: 16px;
    padding: 1.05rem 1.25rem;
    color: var(--ink-600);
    font-size: 0.95rem;
}
.ip-result {
    display: flex; gap: 2rem; align-items: center; flex-wrap: wrap;
    border-radius: 18px;
    border: 1px solid;
    padding: 1.3rem 1.5rem;
    background: var(--card);
    box-shadow: 0 14px 34px rgba(8, 28, 51, 0.10);
}
.ip-result-yes { border-color: #BBE7D3; background: linear-gradient(135deg, #F2FBF7, #FFFFFF 55%); }
.ip-result-no  { border-color: #F3D9A9; background: linear-gradient(135deg, #FEF8EC, #FFFFFF 55%); }
.ip-result-main { min-width: 240px; }
.ip-result-bar { flex: 1 1 320px; min-width: 280px; }
.ip-pill {
    display: inline-flex; align-items: center; gap: 0.4rem;
    color: #FFFFFF; font-size: 0.76rem; font-weight: 700;
    letter-spacing: 0.06em; text-transform: uppercase;
    padding: 0.38rem 0.8rem; border-radius: 999px; margin-bottom: 0.7rem;
}
.ip-pill-yes { background: var(--teal-500); }
.ip-pill-no  { background: #B7791F; }
.ip-prob-value {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 2.6rem; font-weight: 700; line-height: 1; color: var(--ink-900);
}
.ip-prob-cap { font-size: 0.8rem; color: var(--ink-600); margin-top: 0.35rem; }
.ip-bar-head {
    display: flex; justify-content: space-between;
    font-size: 0.72rem; color: var(--ink-400); margin-bottom: 0.35rem;
}
.ip-track {
    position: relative; height: 12px; border-radius: 999px; background: #E6EDF6;
}
.ip-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--teal-600), #22C08D); }
.ip-fill-no { background: linear-gradient(90deg, #C4881F, var(--gold-400)); }
.ip-thresh {
    position: absolute; top: -5px; bottom: -5px; width: 2px;
    background: #93A6C0; border-radius: 2px;
}
.ip-bar-note { font-size: 0.8rem; color: var(--ink-600); margin-top: 0.6rem; }

/* ---- Primary button ---- */
.stButton > button {
    width: 100%;
    border: none;
    border-radius: 13px;
    padding: 0.85rem 1.2rem;
    font-weight: 700; font-size: 1rem; letter-spacing: 0.01em;
    color: #FFFFFF !important;
    background: linear-gradient(92deg, var(--teal-600) 0%, var(--teal-500) 60%, #17B583 100%);
    box-shadow: 0 10px 24px rgba(14, 159, 110, 0.28);
    transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    filter: brightness(1.04);
    box-shadow: 0 14px 30px rgba(14, 159, 110, 0.34);
}
.stButton > button:active { transform: translateY(0); }
.stButton > button:focus:not(:active) {
    box-shadow: 0 0 0 3px rgba(14, 159, 110, 0.30);
    color: #FFFFFF !important;
}

/* ---- Inputs and expanders ---- */
div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: #D5DFED !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--teal-500) !important;
    box-shadow: 0 0 0 2px rgba(14, 159, 110, 0.18) !important;
}
[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(8, 28, 51, 0.05);
    overflow: hidden;
}
[data-testid="stExpander"] details { border: none; }
[data-testid="stExpander"] summary { font-weight: 600; color: var(--ink-900); }
[data-testid="stExpander"] summary:hover { color: var(--teal-600) !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }

/* ---- Footer ---- */
.ip-footer {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.4rem;
    margin-top: 2.2rem; padding-top: 1rem;
    border-top: 1px solid var(--line);
    color: var(--ink-400); font-size: 0.8rem;
}

/* ---- Dark-mode safety ----
   This dashboard is a fixed light theme (the app canvas and cards are forced
   light). Streamlit's own widgets, however, follow the user's light/dark
   setting, so in dark mode the rank/select values and labels render in light
   text on the white cards and disappear. Pin them to readable colours here so
   they look identical regardless of the user's Streamlit theme. */

/* Widget labels in the main content area (sidebar labels stay light). */
[data-testid="stMainBlockContainer"] label,
[data-testid="stMainBlockContainer"] [data-testid="stWidgetLabel"] p,
[data-testid="stMainBlockContainer"] [data-testid="stWidgetLabel"] {
    color: var(--ink-900) !important;
}

/* Select field: white control with dark value text (ranks + every dropdown). */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: var(--ink-900) !important;
}
div[data-baseweb="select"] > div * {
    color: var(--ink-900) !important;
    -webkit-text-fill-color: var(--ink-900) !important;
}
div[data-baseweb="select"] svg {
    fill: var(--ink-600) !important;
    -webkit-text-fill-color: var(--ink-600) !important;
}

/* Dropdown menu (rendered in a body-level portal, so it needs global rules). */
ul[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}
ul[data-baseweb="menu"] li,
li[role="option"] {
    background-color: #FFFFFF !important;
    color: var(--ink-900) !important;
    -webkit-text-fill-color: var(--ink-900) !important;
}
ul[data-baseweb="menu"] li:hover,
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: rgba(14, 159, 110, 0.12) !important;
    color: var(--ink-900) !important;
    -webkit-text-fill-color: var(--ink-900) !important;
}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {
    .stButton > button { transition: none; }
    .stButton > button:hover { transform: none; }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    st.sidebar.markdown(
"""<div class="ip-side-brand">
<div class="ip-logo">💼</div>
<div>
<div class="ip-brand-name">Grow-Up Hedge Funding</div>
<div class="ip-brand-sub">Investor Analytics</div>
</div>
</div>""",
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
"""<div class="ip-hero">
<div class="ip-hero-badge">Grow-Up Hedge Funding · ML Decision Support</div>
<h1>📈 Investor Interest Predictor</h1>
<p>Estimate whether a survey respondent is likely to invest in the stock market,
based on their demographics, investment preferences, and investing behaviour.</p>
</div>""",
        unsafe_allow_html=True,
    )


def section_header(icon: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="ip-sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
f"""<div class="ip-section">
<div class="ip-ico">{icon}</div>
<div><div class="ip-sec-title">{title}</div>{sub_html}</div>
</div>""",
        unsafe_allow_html=True,
    )


def render_idle_state(slot) -> None:
    with slot.container():
        st.markdown(
"""<div class="ip-idle">🧭 <b>Awaiting inputs.</b> Set the respondent profile in the
sidebar, adjust the survey answers below, then select <b>Predict investor interest</b>.</div>""",
            unsafe_allow_html=True,
        )


def render_prediction(slot, prediction: int, probability: float, threshold: float) -> None:
    likely = prediction == 1
    card_class = "ip-result-yes" if likely else "ip-result-no"
    pill_class = "ip-pill-yes" if likely else "ip-pill-no"
    fill_class = "ip-fill" if likely else "ip-fill ip-fill-no"
    verdict = "Likely stock-market investor" if likely else "Less likely stock-market investor"
    icon = "✅" if likely else "⚠️"

    with slot.container():
        st.markdown(
f"""<div class="ip-result {card_class}">
<div class="ip-result-main">
<span class="ip-pill {pill_class}">{icon} {verdict}</span>
<div class="ip-prob-value">{probability:.1%}</div>
<div class="ip-prob-cap">Estimated probability of “Invests in Stock Market&nbsp;=&nbsp;Yes”</div>
</div>
<div class="ip-result-bar">
<div class="ip-bar-head"><span>0%</span><span>Decision threshold: {threshold:.0%}</span><span>100%</span></div>
<div class="ip-track">
<div class="{fill_class}" style="width:{probability:.1%};"></div>
<div class="ip-thresh" style="left:{threshold:.0%};"></div>
</div>
<div class="ip-bar-note">Scores at or above the threshold are flagged as “likely to invest”.
Use the estimate to support outreach decisions alongside human judgement.</div>
</div>
</div>""",
            unsafe_allow_html=True,
        )


def render_footer() -> None:
    st.markdown(
"""<div class="ip-footer">
<span>Milestone 2 · Investor Interest Classification dashboard</span>
<span>Decision-support estimate — not financial advice</span>
</div>""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Model loading and preprocessing — unchanged from the original notebook logic.
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model_bundle(path: Path):
    """Load the exact fitted model and training-column order."""
    return joblib.load(path)


def build_features(form: dict, feature_columns: list[str]) -> pd.DataFrame:
    """Recreate the notebook's preprocessing for one survey respondent."""
    ranks = {
        "Rank_MutualFunds": form["rank_mutual_funds"],
        "Rank_EquityMarket": form["rank_equity"],
        "Rank_Debentures": form["rank_debentures"],
        "Rank_GovtBonds": form["rank_govt_bonds"],
        "Rank_FixedDeposits": form["rank_fixed_deposits"],
        "Rank_PPF": form["rank_ppf"],
        "Rank_Gold": form["rank_gold"],
    }

    duration_map = {
        "Less than 1 year": 1,
        "1-3 years": 2,
        "3-5 years": 3,
        "More than 5 years": 4,
    }
    frequency_map = {"Monthly": 1, "Weekly": 2, "Daily": 3}
    return_map = {"10%-20%": 1, "20%-30%": 2, "30%-40%": 3}

    risky_mean = np.mean([ranks["Rank_EquityMarket"], ranks["Rank_MutualFunds"]])
    safe_mean = np.mean([
        ranks["Rank_FixedDeposits"], ranks["Rank_PPF"], ranks["Rank_GovtBonds"]
    ])

    row = {
        "Gender": 1 if form["gender"] == "Male" else 0,
        "Age": form["age"],
        "Invests_Avenues": 1 if form["invests_avenues"] == "Yes" else 0,
        **ranks,
        "Investment_Duration": duration_map[form["investment_duration"]],
        "Monitor_Frequency": frequency_map[form["monitor_frequency"]],
        "Expected_Return": return_map[form["expected_return"]],
        "High_Return_Seeker": int(return_map[form["expected_return"]] >= 2),
        "Risk_Appetite_Score": round(safe_mean - risky_mean, 2),
        "Prefers_Equity": int(ranks["Rank_EquityMarket"] <= 2),
        "Investment_Factor": form["investment_factor"],
        "Investment_Objective": form["investment_objective"],
        "Investment_Purpose": form["investment_purpose"],
        "Primary_Avenue": form["primary_avenue"],
        "Savings_Objective": form["savings_objective"],
        "Reason_Equity": form["reason_equity"],
        "Reason_MutualFunds": form["reason_mutual_funds"],
        "Reason_GovtBonds": form["reason_govt_bonds"],
        "Reason_FD": form["reason_fd"],
        "Info_Source": form["info_source"],
    }

    # Create the selected category's dummy column, then retain only columns the
    # notebook used for training. The omitted reference category naturally becomes
    # all zeroes, matching the notebook's `drop_first=True` encoding.
    encoded = pd.get_dummies(pd.DataFrame([row]), dtype=int)
    return encoded.reindex(columns=feature_columns, fill_value=0)


def select(label, options, key: str, help_text: str | None = None, index: int = 0):
    return st.selectbox(label, options, key=key, help=help_text, index=index)


RANK_DEFAULTS = {
    "rank_mutual_funds": 2,
    "rank_equity": 4,
    "rank_debentures": 6,
    "rank_govt_bonds": 5,
    "rank_fixed_deposits": 1,
    "rank_ppf": 3,
    "rank_gold": 7,
}


def initialise_rank_state():
    """Set a valid initial ranking and remember it for future swaps."""
    for key, value in RANK_DEFAULTS.items():
        st.session_state.setdefault(key, value)
        st.session_state.setdefault(f"{key}_previous", st.session_state[key])


def swap_duplicate_rank(changed_key: str):
    """Keep ranks unique by swapping the selected rank with its current owner."""
    old_rank = st.session_state[f"{changed_key}_previous"]
    new_rank = st.session_state[changed_key]

    if new_rank != old_rank:
        for other_key in RANK_DEFAULTS:
            if other_key != changed_key and st.session_state[other_key] == new_rank:
                st.session_state[other_key] = old_rank
                break

    # Store the resulting values so the next user change swaps from the right rank.
    for key in RANK_DEFAULTS:
        st.session_state[f"{key}_previous"] = st.session_state[key]


def rank_selector(label: str, key: str):
    return st.selectbox(
        label,
        options=list(range(1, 8)),
        key=key,
        on_change=swap_duplicate_rank,
        args=(key,),
    )


def main():
    inject_theme()
    render_sidebar_brand()
    render_hero()

    if not MODEL_PATH.exists():
        st.error(
            "Model file not found. Place `investor_interest_model.joblib` in the same "
            "folder as this dashboard before running it."
        )
        st.stop()

    bundle = load_model_bundle(MODEL_PATH)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    initialise_rank_state()

    st.markdown(
        """<section class="ip-about">
        <div class="ip-about-title">About this project</div>
        <p><strong>Problem statement.</strong> Grow-Up Hedge Funding wants to identify survey
        respondents who are likely to invest in the stock market. The model was trained on
        investment preferences, objectives, investing behaviour, and demographics.</p>
        <p style="margin-top:0.55rem;">Adjust the survey-style inputs below, then select
        <strong>Predict investor interest</strong>. This is a decision-support estimate, not
        financial advice.</p>
        </section>""",
        unsafe_allow_html=True,
    )

    # This placeholder keeps both the prediction action and its result directly
    # below the project description.
    prediction_slot = st.empty()
    render_idle_state(prediction_slot)

    predict_clicked = st.button(
        "Predict investor interest",
        type="primary",
        use_container_width=True,
    )

    section_header(
        "🧮",
        "Change variables for prediction",
        "Adjust the survey answers below; the respondent profile sits in the sidebar.",
    )

    st.sidebar.header("Respondent profile")
    st.sidebar.caption("All inputs match variables used during model training.")

    with st.sidebar:
        form = {
            "gender": st.radio("Gender", ["Male", "Female"], key="gender", horizontal=True),
            "age": st.slider("Age", min_value=21, max_value=35, value=28),
            "invests_avenues": st.radio(
                "Currently invests in any avenue?",
                ["Yes", "No"],
                key="invests_avenues",
                horizontal=True,
                help="For example: mutual funds, deposits, bonds, or equities.",
            ),
        }

    left, right = st.columns([1, 1], gap="large")
    with left:
        section_header(
            "🏦",
            "Investment preferences",
            "Rank each avenue from 1 (most preferred) to 7 (least preferred). "
            "Changing a rank automatically swaps the other affected rank.",
        )
        form["rank_mutual_funds"] = rank_selector("Mutual Funds rank", "rank_mutual_funds")
        form["rank_equity"] = rank_selector("Equity Market rank", "rank_equity")
        form["rank_debentures"] = rank_selector("Debentures rank", "rank_debentures")
        form["rank_govt_bonds"] = rank_selector("Government Bonds rank", "rank_govt_bonds")
        form["rank_fixed_deposits"] = rank_selector("Fixed Deposits rank", "rank_fixed_deposits")
        form["rank_ppf"] = rank_selector("Public Provident Fund rank", "rank_ppf")
        form["rank_gold"] = rank_selector("Gold rank", "rank_gold")

        section_header("📊", "Investment behaviour")
        form["investment_duration"] = select(
            "Preferred investment duration",
            ["Less than 1 year", "1-3 years", "3-5 years", "More than 5 years"],
            "investment_duration",
        )
        form["monitor_frequency"] = select(
            "How often do they monitor investments?", ["Monthly", "Weekly", "Daily"], "monitor_frequency"
        )
        form["expected_return"] = select(
            "Expected return", ["10%-20%", "20%-30%", "30%-40%"], "expected_return"
        )

    with right:
        section_header("🎯", "Goals and decision factors")
        form["investment_factor"] = select(
            "Main factor considered", ["Returns", "Risk", "Locking Period"], "investment_factor"
        )
        form["investment_objective"] = select(
            "Investment objective", ["Capital Appreciation", "Growth", "Income"], "investment_objective"
        )
        form["investment_purpose"] = select(
            "Purpose of investment", ["Wealth Creation", "Savings for Future", "Returns"], "investment_purpose"
        )
        form["primary_avenue"] = select(
            "Mostly invested avenue",
            ["Equity", "Mutual Fund", "Fixed Deposits", "Public Provident Fund"],
            "primary_avenue",
        )
        form["savings_objective"] = select(
            "Savings objective", ["Education", "Retirement Plan", "Health Care"], "savings_objective"
        )

        section_header("📰", "Reasons and information")
        form["reason_equity"] = select(
            "Reason for Equity Market", ["Capital Appreciation", "Dividend", "Liquidity"], "reason_equity"
        )
        form["reason_mutual_funds"] = select(
            "Reason for Mutual Funds", ["Fund Diversification", "Better Returns", "Tax Benefits"], "reason_mutual_funds"
        )
        form["reason_govt_bonds"] = select(
            "Reason for Government Bonds", ["Assured Returns", "Safe Investment", "Tax Incentives"], "reason_govt_bonds"
        )
        form["reason_fd"] = select(
            "Reason for Fixed Deposits", ["Fixed Returns", "High Interest Rates", "Risk Free"], "reason_fd"
        )
        form["info_source"] = select(
            "Primary investment information source",
            ["Financial Consultants", "Newspapers and Magazines", "Television", "Internet"],
            "info_source",
        )

    if predict_clicked:
        features = build_features(form, feature_columns)

        # Locate the probability belonging specifically to class 1 ("Yes")
        # rather than assuming a fixed probability-column position.
        yes_class_index = list(model.classes_).index(1)
        probability = float(model.predict_proba(features)[0, yes_class_index])

        # Business decision rule: 50% or higher means "likely to invest".
        threshold = 0.50
        prediction = int(probability >= threshold)

        render_prediction(prediction_slot, prediction, probability, threshold)

        with st.expander("Derived values used by the model"):
            st.dataframe(features, use_container_width=True, hide_index=True)

    render_footer()


if __name__ == "__main__":
    main()
