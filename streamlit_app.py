import os
import urllib.error
import urllib.request
import json
import streamlit as st

# Set this to your deployed FastAPI URL when hosting on Render.
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Loan Approval Predictor")
st.write("Enter applicant details below to estimate the loan approval status.")
st.info("This application provides an ML-based estimate, not a bank's final lending decision.")

with st.form("loan_prediction_form"):
    st.subheader("Applicant Information")

    cibil_score = st.number_input(
        "CIBIL Score",
        min_value=300,
        max_value=900,
        value=700,
        step=1,
        help="Allowed range: 300 to 900.",
    )
    income_annum = st.number_input(
        "Annual Income (₹)",
        min_value=0,
        max_value=100_000_000,
        value=5_000_000,
        step=100_000,
    )
    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=0,
        max_value=100_000_000,
        value=15_000_000,
        step=100_000,
    )
    loan_term = st.number_input(
        "Loan Term (years)",
        min_value=1,
        max_value=20,
        value=10,
        step=1,
    )

    education = st.selectbox(
        "Education",
        options=[" Graduate", " Not Graduate"],
        format_func=lambda value: value.strip(),
    )
    self_employed = st.selectbox(
        "Self Employed",
        options=[" No", " Yes"],
        format_func=lambda value: value.strip(),
    )

    submitted = st.form_submit_button(
        "Predict Loan Status",
        type="primary",
        use_container_width=True,
    )

if submitted:
    payload = {
        "cibil_score": int(cibil_score),
        "income_annum": int(income_annum),
        "loan_amount": int(loan_amount),
        "loan_term": int(loan_term),
        "education": education.strip(),
        "self_employed": self_employed.strip(),
    }

    request = urllib.request.Request(
        url=f"{API_URL}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with st.spinner("Predicting loan status..."):
            with urllib.request.urlopen(request, timeout=20) as response:
                result = json.loads(response.read().decode("utf-8"))

        st.subheader("Prediction Result")
        if result["approved"]:
            st.success(f"✅ Loan Status: {result['prediction']}")
        else:
            st.error(f"❌ Loan Status: {result['prediction']}")

        st.write("**Model confidence by class**")
        for label, probability in result["probabilities"].items():
            st.write(f"{label}: {probability * 100:.2f}%")
            st.progress(float(probability))

    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        st.error(f"API returned HTTP {exc.code}: {details}")
    except urllib.error.URLError as exc:
        st.error(
            f"Cannot connect to the FastAPI backend at {API_URL}. "
            "Start main.py with Uvicorn and check the API_URL setting. "
            f"Details: {exc.reason}"
        )
    except (ValueError, KeyError, TimeoutError) as exc:
        st.error(f"Could not process the prediction response: {exc}")

st.caption("Model trained using the supplied loan approval dataset.")
