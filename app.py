import json
import os

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import data_processing as dp
import assistant
from assistant import ask, EXAMPLE_QUESTIONS


def clean_answer_text(value):
    """Normalize whitespace so generated answers render cleanly in Streamlit."""
    if value is None:
        return ""
    text = str(value)
    # Convert non-breaking and narrow no-break spaces to ordinary spaces.
    for char in ("\u00a0", "\u202f", "\u2009", "\u200a", "\u2007"):
        text = text.replace(char, " ")
    # Collapse accidental runs of spaces while preserving intentional lines.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n\n".join(line for line in lines if line)

st.set_page_config(page_title="Bank Analytics", layout="wide")
st.title("🏦 Banking Analytics")
st.caption(f"Berka Czech banking records with operational dates shifted forward by 27 years (2020-2025). "
           f"Amounts and original records are unchanged; this is date-shifted historical data, not new 2020-2025 bank activity. "
           f"Amounts are shown in US dollars at a fixed approximate rate of {dp.KC_PER_USD} koruna = 1 USD.")

# on Streamlit Cloud the passwords come from st.secrets, so copy them to environment variables
try:
    for key in ["DB_HOST", "DB_NAME", "DB_USER", "DB_PASSWORD", "DB_PORT", "DB_SSLMODE", "GEMINI_API_KEY", "GEMINI_MODEL"]:
        if key in st.secrets and key not in os.environ:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

# =====================================================
# NAVIGATION
# =====================================================
selected_tab = st.radio(
    "Navigation",
    ["Dashboard", "Forecasting", "AI Assistant", "Loan Risk Prediction"],
    horizontal=True,
)

# -----------------------------------------------------
# TAB 1: DASHBOARD
# -----------------------------------------------------
if selected_tab == "Dashboard":
    # load data (cached so the page doesn't re-query on every click)
    kpis = st.cache_data(ttl=300)(dp.get_kpis)()
    monthly = st.cache_data(ttl=300)(dp.get_monthly_volume)()
    status = st.cache_data(ttl=300)(dp.get_loans_by_status)()
    region = st.cache_data(ttl=300)(dp.get_loans_by_region)()
    band = st.cache_data(ttl=300)(dp.get_default_by_salary_band)()
    spending = st.cache_data(ttl=300)(dp.get_spending_by_category)()
    age = st.cache_data(ttl=300)(dp.get_clients_by_age_gender)()
    cards = st.cache_data(ttl=300)(dp.get_card_types)()
    top_districts = st.cache_data(ttl=300)(dp.get_top_districts_by_balance)()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accounts", f"{kpis['accounts']:,}")
    c2.metric("Clients", f"{kpis['clients']:,}")
    c3.metric("Loans", f"{kpis['loans']:,}")
    c4.metric("Total loan amount", dp.format_usd(kpis["total_loan_amount"]))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Bad loans", f"{kpis['bad_loans']:,}")
    c6.metric("Bad-loan rate", f"{kpis['bad_loan_rate_pct']}%")
    c7.metric("Transactions", f"{kpis['transactions']:,}")
    c8.metric("Transaction volume", dp.format_usd(kpis["transaction_volume"]))

    st.divider()
    st.subheader("Monthly Transaction Volume")
    monthly["Credits (USD million)"] = monthly["credits"] / dp.KC_PER_USD / 1e6
    monthly["Withdrawals (USD million)"] = monthly["withdrawals"] / dp.KC_PER_USD / 1e6
    st.plotly_chart(px.line(monthly, x="month", y=["Credits (USD million)", "Withdrawals (USD million)"]),
                    use_container_width=True)

    st.divider()
    st.subheader("Loans by Status")
    st.plotly_chart(px.bar(status, x="status_label", y="loans", text="loans"),
                    use_container_width=True)

    st.divider()
    st.subheader("Bad-Loan Rate by Region (%)")
    st.plotly_chart(px.bar(region, x="region", y="bad_rate_pct", text="bad_rate_pct"),
                    use_container_width=True)

    st.divider()
    st.subheader("Bad-Loan Rate by District Salary (%)")
    band["salary group"] = band["band"].map({1: "1 (lowest salaries)", 2: "2", 3: "3", 4: "4 (highest salaries)"})
    st.plotly_chart(px.bar(band, x="salary group", y="bad_rate_pct", text="bad_rate_pct"),
                    use_container_width=True)
    st.caption("Loans are split into 4 equal groups by the average salary of the district.")

    st.divider()
    st.subheader("Where the Money Goes (USD million)")
    spending["USD million"] = spending["total_amount"] / dp.KC_PER_USD / 1e6
    st.plotly_chart(px.bar(spending, x="USD million", y="category", orientation="h"),
                    use_container_width=True)

    st.divider()
    st.subheader("Clients by Age Group and Gender")
    age["age_group"] = age["age_group"].str.split(": ").str[1]
    st.plotly_chart(px.bar(age, x="age_group", y="clients", color="gender", barmode="group"),
                    use_container_width=True)

    st.divider()
    st.subheader("Card Types")
    st.plotly_chart(px.pie(cards, names="type", values="cards", hole=0.4),
                    use_container_width=True)

    st.divider()
    st.subheader("Top 10 Districts by Total Balance (USD million)")
    top_districts["USD million"] = top_districts["total_balance"] / dp.KC_PER_USD / 1e6
    st.plotly_chart(px.bar(top_districts, x="district", y="USD million"),
                    use_container_width=True)

# -----------------------------------------------------
# TAB 2: FORECASTING
# -----------------------------------------------------
if selected_tab == "Forecasting":
    st.subheader("Next Month Transaction Volume Forecast")

    if not os.path.exists("models/forecast_result.json"):
        st.warning("Run export_monthly.py and forecast.py first.")
        st.stop()

    monthly = pd.read_csv("monthly_data.csv", parse_dates=["month"])
    backtest = pd.read_csv("models/forecast_backtest.csv", parse_dates=["month"])
    with open("models/forecast_result.json") as f:
        result = json.load(f)
    next_month = pd.to_datetime(result["forecast_month"])

    f1, f2, f3 = st.columns(3)
    f1.metric(f"Forecast for {next_month:%b %Y}", dp.format_usd(result["forecast"]))
    f2.metric("Likely range", dp.format_usd(result["low"]) + " to " + dp.format_usd(result["high"]).lstrip("$"))
    f3.metric(f"Test error in {result.get('backtest_year', next_month.year - 1)} (MAPE)", f"{result['backtest_mape_pct']}%")

    # put actual, backtest and forecast in one table for the chart
    actual = pd.DataFrame({"month": monthly["month"], "USD million": monthly["volume"] / dp.KC_PER_USD / 1e6, "type": "Actual"})
    test = pd.DataFrame({"month": backtest["month"], "USD million": backtest["predicted"] / dp.KC_PER_USD / 1e6, "type": f"Backtest {result.get('backtest_year', next_month.year - 1)}"})
    future = pd.DataFrame({"month": [next_month], "USD million": [result["forecast"] / dp.KC_PER_USD / 1e6], "type": "Forecast"})
    st.plotly_chart(px.line(pd.concat([actual, test, future]), x="month", y="USD million",
                            color="type", markers=True), use_container_width=True)

    st.caption("Linear Regression on transaction volume per open account, multiplied by the number of accounts. "
               f"Backtest: trained on earlier months and tested on the 12 months of {result.get('backtest_year', next_month.year - 1)}. "
               "The original Berka records have had their operational dates shifted by 27 years; this does not make them real modern banking observations.")

# -----------------------------------------------------
# TAB 3: AI ASSISTANT
# -----------------------------------------------------
if selected_tab == "AI Assistant":
    st.subheader("AI Assistant")
    st.caption(
        "Ask a question in plain English. The assistant generates a read-only SQL query, "
        "runs it against your banking database, and explains the result. "
        "The SQL query and returned data remain visible below each answer."
    )

    # Keep the chat history only for the current Streamlit session.
    if "bank_ai_messages" not in st.session_state:
        st.session_state.bank_ai_messages = []

    header_col, clear_col = st.columns([5, 1])
    with header_col:
        st.write("**Example questions:**")
        for q in EXAMPLE_QUESTIONS:
            st.write(f"- {q}")
    with clear_col:
        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.bank_ai_messages = []
            st.rerun()

    # Process the new question before rendering the transcript so the
    # latest answer, SQL query, and result table appear immediately.
    question = st.chat_input("Ask about loans, accounts, clients, cards or transactions...")

    if question:
        st.session_state.bank_ai_messages.append({
            "role": "user",
            "content": question,
        })

        with st.spinner("Generating SQL and analysing the database result..."):
            result = assistant.ask(question)

        answer_text = result.get("answer") or result.get("error") or "No answer was returned."
        st.session_state.bank_ai_messages.append({
            "role": "assistant",
            "content": answer_text,
            "sql": result.get("sql"),
            "data": result.get("data"),
            "error": result.get("error"),
        })

    # Render all previous messages, including the SQL and query result
    # attached to each assistant response.
    for message in st.session_state.bank_ai_messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.markdown(clean_answer_text(message["content"]))
            else:
                st.markdown(message["content"])

            if message["role"] == "assistant":
                if message.get("sql"):
                    st.markdown("**SQL query generated and executed:**")
                    st.code(message["sql"], language="sql")

                data = message.get("data")
                if data is not None and not data.empty:
                    st.markdown("**Query result:**")

                    # Display monetary values with an explicit USD symbol.
                    # Keep the underlying dataframe numeric so sorting and
                    # any later calculations continue to work correctly.
                    money_keywords = (
                        "usd", "amount", "volume", "balance", "revenue",
                        "payment", "credit", "withdrawal", "salary", "income"
                    )
                    money_columns = [
                        col for col in data.columns
                        if any(word in str(col).lower() for word in money_keywords)
                    ]

                    if money_columns:
                        money_format = {col: "${:,.2f}" for col in money_columns}
                        st.dataframe(
                            data.style.format(money_format, na_rep="—"),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.dataframe(data, hide_index=True, use_container_width=True)

# -----------------------------------------------------
# TAB 4: LOAN RISK PREDICTION
# -----------------------------------------------------
if selected_tab == "Loan Risk Prediction":
    st.subheader("Loan Risk Prediction")

    if not os.path.exists("models/loan_model.pkl"):
        st.warning("Run build_loan_features.py and train_loan_model.py first.")
        st.stop()

    # load the trained model and its settings
    saved = joblib.load("models/loan_model.pkl")
    model = saved["model"]
    columns = saved["columns"]
    medians = saved["medians"]
    with open("models/loan_metrics.json") as f:
        metrics = json.load(f)
    districts = st.cache_data(ttl=300)(dp.get_districts)()
    rate = dp.KC_PER_USD   # the model was trained in koruna, so we convert the dollar inputs back

    st.write("Enter the details of a loan to see how risky it looks. "
             "Only information known before the loan is used.")
    st.warning(f"Only {metrics['test_bad_loans']} bad loans were in the test data "
               f"(ROC-AUC {metrics['roc_auc']}), so the result is uncertain. This is a demo, not a lending tool.")

    # =================================================
    # INPUT FORM
    # =================================================
    with st.form("loan_form"):
        st.subheader("1. Loan")
        c1, c2 = st.columns(2)
        amount = c1.number_input("Loan amount ($)", min_value=100, max_value=20000,
                                 value=int(round(medians["amount"] / rate, -2)), step=100)
        duration = c2.selectbox("Duration (months)", [12, 24, 36, 48, 60], index=1)

        st.subheader("2. Client and account")
        c1, c2, c3 = st.columns(3)
        client_age = c1.number_input("Client age", min_value=18, max_value=90, value=int(round(medians["client_age"])))
        gender = c2.selectbox("Gender", ["F", "M"])
        district_name = c3.selectbox("District", districts["name"].tolist())
        c1, c2, c3 = st.columns(3)
        account_months = c1.number_input("Account age (months)", min_value=0, max_value=72, value=24)
        frequency = c2.selectbox("Statement frequency", ["Monthly", "Weekly", "After transaction"])
        has_card = c3.checkbox("Client already has a card")

        st.subheader("3. Account in the 6 months before the loan (US dollars)")
        c1, c2, c3 = st.columns(3)
        avg_balance = c1.number_input("Average balance", min_value=-7000, max_value=17000,
                                      value=int(round(medians["avg_balance_6m"] / rate, -2)), step=100)
        min_balance = c2.number_input("Lowest balance", min_value=-7000, max_value=17000,
                                      value=int(round(medians["min_balance_6m"] / rate, -2)), step=100)
        last_balance = c3.number_input("Balance just before the loan", min_value=-7000, max_value=17000,
                                      value=int(round(medians["balance_before_loan"] / rate, -2)), step=100)
        c1, c2, c3 = st.columns(3)
        credits = c1.number_input("Total money in", min_value=0, max_value=170000,
                                      value=int(round(medians["credits_6m"] / rate, -2)), step=500)
        withdrawals = c2.number_input("Total money out", min_value=0, max_value=170000,
                                      value=int(round(medians["withdrawals_6m"] / rate, -2)), step=500)
        n_negative = c3.number_input("Transactions with a negative balance", min_value=0, max_value=500, value=0)

        predict_button = st.form_submit_button("🔮 Check Risk", use_container_width=True)

    # =================================================
    # PREDICTION
    # =================================================
    if predict_button:
        district = districts[districts["name"] == district_name].iloc[0]

        # the model works in koruna, so convert the dollar inputs
        amount_kc = amount * rate
        avg_balance_kc = avg_balance * rate
        min_balance_kc = min_balance * rate
        last_balance_kc = last_balance * rate
        credits_kc = credits * rate
        withdrawals_kc = withdrawals * rate

        # same calculations as in build_loan_features.py
        payments = amount_kc / duration
        months = min(max(account_months * 30.44 / 30.4, 1), 6)
        monthly_credits = credits_kc / months

        input_data = pd.DataFrame([{
            "amount": amount_kc,
            "duration": duration,
            "payments": payments,
            "account_age_days": account_months * 30.44,
            "has_card": int(has_card),
            "client_age": client_age,
            "avg_salary": district["avg_salary"],
            "unemployment_95": district["unemployment_95"],
            "population": district["population"],
            "urban_ratio": district["urban_ratio"],
            "entrepreneurs_per_1000": district["entrepreneurs_per_1000"],
            "crime_rate_95": district["crime_rate_95"],
            "n_trans_6m": medians["n_trans_6m"],
            "avg_balance_6m": avg_balance_kc,
            "min_balance_6m": min_balance_kc,
            "credits_6m": credits_kc,
            "withdrawals_6m": withdrawals_kc,
            "n_negative_balance_6m": n_negative,
            "balance_before_loan": last_balance_kc,
            "monthly_credits": monthly_credits,
            "monthly_withdrawals": withdrawals_kc / months,
            "payment_to_income": payments / monthly_credits if monthly_credits > 0 else None,
            "payment_to_salary": payments / district["avg_salary"],
            "frequency": frequency,
            "gender": gender,
        }])

        # text columns -> 0/1 columns, in the same order as when the model was trained
        input_data = pd.get_dummies(input_data, columns=["frequency", "gender"], dtype=int)
        input_data = input_data.reindex(columns=columns, fill_value=0).astype(float).fillna(medians)

        try:
            score = float(model.predict_proba(input_data)[0, 1])
            st.session_state["loan_score"] = score
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    # =================================================
    # SHOW RESULT
    # =================================================
    if "loan_score" in st.session_state:
        score = st.session_state["loan_score"]

        if score < metrics["low_limit"]:
            level = "Low"
        elif score < metrics["high_limit"]:
            level = "Medium"
        else:
            level = "High"

        st.divider()
        st.subheader("📊 Result")
        c1, c2 = st.columns(2)
        c1.metric("Risk score", f"{score:.2f}")
        c2.metric("Risk level", level)

        tier = metrics["tiers"][level]
        text = (f"{level} risk. Among {tier['loans']} test loans with this level, "
                f"{tier['bad_rate']:.0%} went bad (all loans: {metrics['bad_loan_rate']:.0%}).")
        if level == "Low":
            st.success(text)
        elif level == "Medium":
            st.warning(text)
        else:
            st.error(text)

        st.write("What the model looks at most:")
        top = pd.DataFrame({"feature": list(metrics["top_features"].keys())[:5],
                            "importance": list(metrics["top_features"].values())[:5]})
        st.dataframe(top, hide_index=True)
        st.caption("The risk score is a ranking number, not an exact probability of default.")

# -----------------------------------------------------
# FOOTER
# -----------------------------------------------------
st.divider()
st.caption("Data: Berka (PKDD'99) dataset by Petr Berka and Marta Sochorova, from the CTU Prague "
           "Relational Learning Repository.")
