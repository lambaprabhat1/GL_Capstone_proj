"""Streamlit dashboard for the Investor Interest Classification model.

Run from the folder that contains this file and investor_interest_model.joblib:
    streamlit run investor_interest_dashboard.py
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
    st.title("📈 Investor Interest Predictor")
    st.caption("Estimate whether a survey respondent is likely to invest in the stock market.")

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

    with st.expander("About this project", expanded=False):
        st.markdown(
            """
            **Problem statement.** Grow-Up Hedge Funding wants to identify survey respondents
            who are likely to invest in the stock market. The model was trained on investment
            preferences, objectives, investing behaviour, and demographics.

            Complete the survey-style inputs below, then select **Predict investor interest**.
            This is a decision-support estimate, not financial advice.
            """
        )

    # This placeholder keeps both the prediction action and its result directly
    # below the project description.
    prediction_slot = st.empty()
    with prediction_slot.container():
        st.info("Choose the respondent details below, then select **Predict investor interest**.")

    predict_clicked = st.button(
        "Predict investor interest",
        type="primary",
        use_container_width=True,
    )

    st.header("Change variables for prediction")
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

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Investment preferences")
        st.caption("Rank each avenue from 1 (most preferred) to 7 (least preferred). Changing a rank automatically swaps the other affected rank.")
        form["rank_mutual_funds"] = rank_selector("Mutual Funds rank", "rank_mutual_funds")
        form["rank_equity"] = rank_selector("Equity Market rank", "rank_equity")
        form["rank_debentures"] = rank_selector("Debentures rank", "rank_debentures")
        form["rank_govt_bonds"] = rank_selector("Government Bonds rank", "rank_govt_bonds")
        form["rank_fixed_deposits"] = rank_selector("Fixed Deposits rank", "rank_fixed_deposits")
        form["rank_ppf"] = rank_selector("Public Provident Fund rank", "rank_ppf")
        form["rank_gold"] = rank_selector("Gold rank", "rank_gold")

        st.subheader("Investment behaviour")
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
        st.subheader("Goals and decision factors")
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

        st.subheader("Reasons and information")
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

        with prediction_slot.container():
            st.subheader("Prediction")
            result, metric = st.columns([1, 2])
            with result:
                if prediction == 1:
                    st.success("Likely stock-market investor")
                else:
                    st.warning("Less likely stock-market investor")
                st.metric("Estimated probability", f"{probability:.1%}")
                st.caption(f"Decision threshold: {threshold:.0%}")
            with metric:
                st.progress(probability)
                st.caption(
                    "Probability is the model’s estimate for the class “Invests in Stock Market = Yes”. "
                    "Use it to support outreach decisions alongside human judgement."
                )

        with st.expander("Derived values used by the model"):
            st.dataframe(features, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
