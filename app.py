import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Config ---
st.set_page_config(
    page_title="Loanwise Credit System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Modern Fintech UI ---
st.markdown(
    """
    <style>
        /* Main container padding */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        /* Hero Banner */
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
            padding: 2rem 2.2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.25);
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            color: #e2e8f0;
            margin-top: 0.45rem;
            margin-bottom: 0;
        }

        /* Result Cards */
        .result-approved {
            background: linear-gradient(135deg, #064e3b 0%, #059669 100%);
            color: white;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            box-shadow: 0 8px 20px rgba(5, 150, 105, 0.22);
            margin-bottom: 1.2rem;
        }
        .result-rejected {
            background: linear-gradient(135deg, #7f1d1d 0%, #dc2626 100%);
            color: white;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            box-shadow: 0 8px 20px rgba(220, 38, 38, 0.22);
            margin-bottom: 1.2rem;
        }
        .result-title {
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0;
        }
        .result-desc {
            font-size: 0.95rem;
            opacity: 0.92;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }

        /* Submit Button Styling */
        div.stFormSubmitButton > button {
            background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 100%);
            color: white;
            font-weight: 700;
            font-size: 1.05rem;
            padding: 0.7rem 1.2rem;
            border: none;
            border-radius: 10px;
            transition: all 0.2s ease-in-out;
        }
        div.stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Load Model Artifacts (Unchanged Logic) ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("loanwise_nb_pipeline.pkl")
    scaler = joblib.load("scaler.pkl")
    ohe = joblib.load("ohe.pkl")
    return model, scaler, ohe


model, scaler, ohe = load_artifacts()

OHE_COLS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]

# --- Sidebar ---
with st.sidebar:
    st.markdown("## 💳 Fintrust AI")
    st.caption("Intelligent Credit Risk & Loan Eligibility Engine")
    st.divider()

    st.markdown("### 📊 Model Overview")
    st.info(
        "**Algorithm:** Gaussian Naive Bayes\n\n"
        "**Pipeline:** One-Hot Encoding + Feature Engineering + Standard Scaling"
    )

    st.markdown("### 💡 Quick Tips")
    st.markdown(
        "- **Credit Score:** Higher scores (700+) strongly improve approval odds.\n"
        "- **DTI Ratio:** Debt-to-Income below `0.35` indicates healthier repayment capacity.\n"
        "- **Collateral & Savings:** Higher buffers reduce lending risk."
    )

    st.divider()
    st.caption("Loanwise Credit System • Built with Streamlit & scikit-learn")

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">AI-POWERED CREDIT ASSESSMENT</div>
        <p class="hero-title">💳 Loanwise Credit System</p>
        <p class="hero-subtitle">
            Complete the applicant profile below to run an instant loan eligibility and confidence evaluation.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Input Form ---
with st.form("loanwise_form"):
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown("#### 💰 Financial Profile")
            st.caption("Income, assets, and current debt load")
            applicant_income = st.number_input(
                "Applicant Income",
                min_value=0.0,
                value=10000.0,
                step=500.0,
                help="Primary applicant's income.",
            )
            coapplicant_income = st.number_input(
                "Coapplicant Income",
                min_value=0.0,
                value=5000.0,
                step=500.0,
                help="Secondary applicant's income (0 if none).",
            )
            savings = st.number_input(
                "Savings",
                min_value=0.0,
                value=10000.0,
                step=500.0,
            )
            collateral_value = st.number_input(
                "Collateral Value",
                min_value=0.0,
                value=25000.0,
                step=1000.0,
            )
            dti_ratio = st.slider(
                "DTI Ratio (Debt-to-Income)",
                min_value=0.0,
                max_value=1.0,
                value=0.35,
                step=0.01,
                help="Ratio of monthly debt payments to gross income.",
            )
            existing_loans = st.number_input(
                "Existing Loans",
                min_value=0,
                max_value=10,
                value=1,
                step=1,
            )

    with col2:
        with st.container(border=True):
            st.markdown("#### 🏦 Loan Request")
            st.caption("Requested amount, tenure, and credit standing")
            loan_amount = st.number_input(
                "Loan Amount",
                min_value=0.0,
                value=20000.0,
                step=500.0,
            )
            loan_term = st.selectbox(
                "Loan Term (Months)",
                [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0],
                index=3,
            )
            credit_score = st.slider(
                "Credit Score",
                min_value=300,
                max_value=850,
                value=680,
                help="Applicant's credit bureau score (300–850).",
            )
            loan_purpose = st.selectbox("Loan Purpose", list(ohe.categories_[2]))
            property_area = st.selectbox("Property Area", list(ohe.categories_[3]))

    with col3:
        with st.container(border=True):
            st.markdown("#### 👤 Personal & Employment")
            st.caption("Demographics and employment background")
            age = st.number_input("Age", min_value=18, max_value=80, value=35, step=1)
            dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1, step=1)
            gender = st.selectbox("Gender", list(ohe.categories_[4]))
            marital_status = st.selectbox("Marital Status", list(ohe.categories_[1]))
            education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
            employment_status = st.selectbox("Employment Status", list(ohe.categories_[0]))
            employer_category = st.selectbox("Employer Category", list(ohe.categories_[5]))

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🔍 Evaluate Loan Eligibility", use_container_width=True)

# --- Prediction Logic (Unchanged) & Upgraded Results Display ---
if submitted:
    # 1. Numerical + Engineered features + LabelEncoded Education_Level
    num_df = pd.DataFrame([{
        "Applicant_Income": float(applicant_income),
        "Coapplicant_Income": float(coapplicant_income),
        "Age": float(age),
        "Dependents": float(dependents),
        "Existing_Loans": float(existing_loans),
        "Savings": float(savings),
        "Collateral_Value": float(collateral_value),
        "Loan_Amount": float(loan_amount),
        "Loan_Term": float(loan_term),
        "Education_Level": 0 if education_level == "Graduate" else 1,
        "Credit_Score_sq": float(credit_score) ** 2,
        "DTI_Ratio_sq": float(dti_ratio) ** 2,
        "Applicant_Income_log": np.log1p(float(applicant_income)),
    }])

    # 2. OneHotEncode the 6 categorical columns
    cat_df = pd.DataFrame([{
        "Employment_Status": employment_status,
        "Marital_Status": marital_status,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Gender": gender,
        "Employer_Category": employer_category,
    }])

    encoded = ohe.transform(cat_df[OHE_COLS])
    encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(OHE_COLS))

    # 3. Combine and force the exact column order used during scaler.fit()
    final_df = pd.concat([num_df, encoded_df], axis=1)
    final_df = final_df[scaler.feature_names_in_]

    # 4. Scale and predict
    scaled_input = scaler.transform(final_df)
    prediction = model.predict(scaled_input)[0]
    probabilities = model.predict_proba(scaled_input)[0]
    confidence = max(probabilities) * 100
    approval_prob = probabilities[1] * 100
    rejection_prob = probabilities[0] * 100

    st.divider()
    st.markdown("### 📋 Assessment Result")

    # Styled Result Banner
    if prediction == 1:
        st.markdown(
            f"""
            <div class="result-approved">
                <p class="result-title">✅ Loan Approved</p>
                <p class="result-desc">
                    The applicant meets the credit criteria with a model confidence of <strong>{confidence:.1f}%</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-rejected">
                <p class="result-title">❌ Loan Rejected</p>
                <p class="result-desc">
                    The applicant does not meet the approval threshold. Model confidence: <strong>{confidence:.1f}%</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KPI Summary Row
    total_income = applicant_income + coapplicant_income
    credit_tier = (
        "Excellent" if credit_score >= 750
        else "Good" if credit_score >= 680
        else "Fair" if credit_score >= 600
        else "Poor"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Approval Probability", f"{approval_prob:.1f}%")
    m2.metric("Rejection Probability", f"{rejection_prob:.1f}%")
    m3.metric("Combined Income", f"{total_income:,.0f}")
    m4.metric("Credit Score Tier", credit_tier, f"{credit_score} / 850")

    # Visual Probability Meter
    st.markdown("**Approval Likelihood Meter**")
    st.progress(int(round(approval_prob)))

    # Clean Summary Expander
    with st.expander("View Submitted Applicant Summary"):
        summary_df = pd.DataFrame({
            "Field": [
                "Applicant Income", "Coapplicant Income", "Loan Amount", "Loan Term (Months)",
                "Credit Score", "DTI Ratio", "Savings", "Collateral Value",
                "Existing Loans", "Employment Status", "Employer Category", "Education Level",
                "Loan Purpose", "Property Area", "Age", "Marital Status", "Dependents", "Gender",
            ],
            "Value": [
                f"{applicant_income:,.0f}", f"{coapplicant_income:,.0f}", f"{loan_amount:,.0f}",
                f"{int(loan_term)}", f"{credit_score}", f"{dti_ratio:.2f}", f"{savings:,.0f}",
                f"{collateral_value:,.0f}", f"{existing_loans}", employment_status,
                employer_category, education_level, loan_purpose, property_area,
                f"{age}", marital_status, f"{dependents}", gender,
            ],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)