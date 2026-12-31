# 💳 FinTrust AI — Loanwise Credit System

An end-to-end Machine Learning web application that evaluates an applicant's financial, loan, and personal profile to predict loan eligibility in real time. Built with **scikit-learn** and deployed with a modern fintech **Streamlit** interface.

🔗 **Live Demo:** [fintrust-ai.streamlit.app](https://fintrust-ai.streamlit.app)  
💻 **Repository:** [github.com/sih3110/Loanwise_Credit_System](https://github.com/sih3110/Loanwise_Credit_System)

---

## ✨ Features

- **Instant Credit Assessment:** Predicts **Loan Approved** or **Loan Rejected** with model confidence scores.
- **Probability Breakdown:** Displays both approval and rejection probabilities along with a visual **Approval Likelihood Meter**.
- **Applicant KPI Dashboard:** Summarizes combined income, credit score tier (`Excellent`, `Good`, `Fair`, `Poor`), and submitted profile details.
- **End-to-End ML Pipeline:** Replicates exact training preprocessing—encoding, feature engineering, and standard scaling—in production.

---

## 🧠 Machine Learning Pipeline

### 1. Data Preprocessing & Feature Engineering
- **Missing Value Imputation:** Mean imputation for numerical features and most-frequent imputation for categorical features.
- **Encoding:**
  - `LabelEncoder` for `Education_Level` (`Graduate = 0`, `Not Graduate = 1`).
  - `OneHotEncoder` (`drop='first'`) for `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, and `Employer_Category`.
- **Feature Engineering:**
  - `Credit_Score_sq` = `Credit_Score²`
  - `DTI_Ratio_sq` = `DTI_Ratio²`
  - `Applicant_Income_log` = `log(1 + Applicant_Income)`
- **Feature Scaling:** `StandardScaler` applied to all model inputs.

### 2. Model Comparison

| Model | Precision | Recall | F1 Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Gaussian Naive Bayes (Deployed)** | **81.1%** | 70.5% | 75.4% | 86.0% |
| Logistic Regression | 78.5% | 83.6% | 81.0% | 88.0% |
| K-Nearest Neighbors (KNN) | 67.3% | 57.4% | 61.9% | 78.5% |

> **Why Gaussian Naive Bayes?** Selected for deployment due to its highest **Precision (81.1%)**, minimizing false approvals and reducing credit default risk.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Machine Learning:** scikit-learn, Pandas, NumPy, Joblib
- **Frontend / UI:** Streamlit (with custom CSS & theme configuration)
- **Deployment:** Streamlit Community Cloud & GitHub

---

## 📁 Project Structure

```text
Loanwise_Credit_System/
├── app.py                     # Main Streamlit web application
├── loanwise_nb_model.pkl      # Trained Gaussian Naive Bayes model
├── scaler.pkl                 # Fitted StandardScaler
├── ohe.pkl                    # Fitted OneHotEncoder
├── requirements.txt           # Project dependencies
├── .gitignore                 # Ignored files and virtual environments
├── .streamlit/
│   └── config.toml            # Custom dark fintech theme
└── Credit_wise.ipynb          # EDA, training, and evaluation notebook
```

---

## 🚀 Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/sih3110/Loanwise_Credit_System.git
   cd Loanwise_Credit_System
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## 📝 License

This project is open-source and available for educational and portfolio purposes.