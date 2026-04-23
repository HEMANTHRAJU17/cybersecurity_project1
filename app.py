import streamlit as st
import numpy as np
import joblib
import json

# ---------------- LOGIN ----------------
def login():
    st.sidebar.title("🔐 Login")
    user = st.sidebar.text_input("Username")
    pwd = st.sidebar.text_input("Password", type="password")

    if user == "admin" and pwd == "1234":
        return True
    elif user and pwd:
        st.sidebar.error("Invalid Credentials")
    return False

if not login():
    st.stop()

# ---------------- UI ----------------
st.set_page_config(page_title="Cyber AI", layout="wide")

st.title("🛡️ Cyber Threat Intelligence System")
st.markdown("### AI-based Prediction of Cyber Attacks & Financial Loss")

# ---------------- LOAD FILES ----------------
reg_model = joblib.load("model/reg_financial_loss.pkl")
clf_model = joblib.load("model/clf_attack_type.pkl")
encoders = joblib.load("model/label_encoders.pkl")

with open("model/metadata.json") as f:
    meta = json.load(f)

scaler = joblib.load("model/scaler.pkl")
scaler_clf = joblib.load("model/scaler_clf.pkl")

# ---------------- INPUT ----------------
col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("Country", meta["countries"])
    industry = st.selectbox("Industry", meta["industries"])
    year = st.slider("Year", 2015, 2025)
    users = st.number_input("Users Affected", 100, 1000000)

with col2:
    source = st.selectbox("Attack Source", meta["attack_sources"])
    severity = st.selectbox("Severity", meta["severities"])

# ---------------- ENCODE ----------------
country_enc = encoders["Country"].transform([country])[0]
industry_enc = encoders["Industry"].transform([industry])[0]
source_enc = encoders["Attack_Source"].transform([source])[0]
severity_enc = encoders["Severity"].transform([severity])[0]

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Threat"):

    # ---- STEP 1: Predict Attack Type ----
    X_clf = np.array([[country_enc, industry_enc, year, users, source_enc, 0, severity_enc]])
    X_clf = scaler_clf.transform(X_clf)

    attack_pred = clf_model.predict(X_clf)[0]
    attack_label = encoders["Attack_Type"].inverse_transform([attack_pred])[0]

    # ---- STEP 2: Predict Financial Loss ----
    attack_enc = encoders["Attack_Type"].transform([attack_label])[0]

    X_reg = np.array([[country_enc, industry_enc, year, users, source_enc, attack_enc, severity_enc]])
    X_reg = scaler.transform(X_reg)

    loss = reg_model.predict(X_reg)[0]

    # ---------------- OUTPUT (PROFESSIONAL CARD) ----------------
    st.success(f"""
💰 Estimated Loss: ${round(loss,2)} Million  

👥 Users Affected: {users}  

⚠️ Attack Type: {attack_label}
""")

    # ---------------- RISK SCORE ----------------
    risk = 0

    if loss > 10:
        risk += 50
    elif loss > 5:
        risk += 30
    else:
        risk += 10

    if users > 500000:
        risk += 40
    elif users > 100000:
        risk += 25
    else:
        risk += 10

    st.warning(f"🚨 Risk Score: {risk}/100")

    if risk > 70:
        st.error("🔥 HIGH RISK")
    elif risk > 40:
        st.warning("⚠️ MEDIUM RISK")
    else:
        st.success("✅ LOW RISK")

    # ---------------- AI INSIGHTS ----------------
    st.subheader("🧠 AI Insights")

    if attack_label == "Phishing":
        st.info("Use email filtering & awareness training.")
    elif attack_label == "Ransomware":
        st.info("Maintain backups & endpoint security.")
    elif attack_label == "APT":
        st.info("Monitor advanced persistent threats.")
    else:
        st.info("Follow standard cybersecurity best practices.")

# ---------------- DASHBOARD ----------------
st.subheader("📊 Model Info")
st.write(f"Model Accuracy: {meta['metrics']['classification']['accuracy']}%")