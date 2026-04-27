import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix
import numpy as np

# Page config
st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")

# Load model & data
model = joblib.load("model.pkl")
accuracy = joblib.load("accuracy.pkl")

X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").values.ravel()

# Title + Subtitle
st.title("💳 Credit Risk Prediction Dashboard")
st.markdown("### Predict whether a loan applicant is likely to default on a loan.")

# Sidebar
st.sidebar.header("Enter Applicant Data")

income = st.sidebar.number_input("Income", 0)
credit = st.sidebar.number_input("Credit Amount", 0)
annuity = st.sidebar.number_input("Annuity", 0)

# Input data
input_data = pd.DataFrame([[income, credit, annuity]],
                          columns=['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY'])

# Show inputs
col1, col2, col3 = st.columns(3)
col1.metric("Income", income)
col2.metric("Credit", credit)
col3.metric("Annuity", annuity)

st.divider()

# Predict
if st.button("Predict"):

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]

    st.subheader("📊 Prediction Result")

    confidence = max(prob) * 100

    # Result message
    if prediction == 1:
        st.error(
            f"⚠️ High Risk: This applicant is likely to default on the loan.\n\n"
            f"📊 Model Confidence: {prob[1]*100:.2f}%"
        )
    else:
        st.success(
            f"✅ Low Risk: This applicant is unlikely to default on the loan.\n\n"
            f"📊 Model Confidence: {prob[0]*100:.2f}%"
        )

    # Confidence level
    if confidence > 85:
        level = "Very High"
    elif confidence > 70:
        level = "High"
    elif confidence > 50:
        level = "Moderate"
    else:
        level = "Low"

    st.write(f"🔎 Confidence Level: **{level}**")

    # Explanation
    st.info(
        "💡 **What does confidence mean?**\n"
        "This percentage shows how sure the model is about its prediction. "
        "Higher values mean stronger confidence in the result."
    )

    # Progress bar
    st.progress(int(confidence))

    st.divider()

    # 📉 Probability Chart
    st.subheader("Prediction Probability")

    fig1, ax1 = plt.subplots()
    ax1.bar(["High Risk", "Low Risk"], prob)
    ax1.set_ylim(0, 1)
    st.pyplot(fig1)

    st.divider()

    # =============================
    # 📈 MODEL INSIGHTS
    # =============================
    st.subheader("📈 Model Insights")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    colA, colB = st.columns(2)

    # ROC Curve
    with colA:
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        fig2, ax2 = plt.subplots()
        ax2.plot(fpr, tpr)
        ax2.plot([0, 1], [0, 1], linestyle='--')
        ax2.set_title("ROC Curve")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")

        st.pyplot(fig2)

    # Confusion Matrix
    with colB:
        cm = confusion_matrix(y_test, y_pred)

        fig3, ax3 = plt.subplots()
        ax3.imshow(cm)

        for i in range(2):
            for j in range(2):
                ax3.text(j, i, cm[i, j], ha="center", va="center")

        ax3.set_title("Confusion Matrix")
        st.pyplot(fig3)

    st.divider()

    # 📊 Accuracy
    st.subheader("Model Accuracy")

    fig4, ax4 = plt.subplots()
    ax4.bar(["Accuracy"], [accuracy])
    ax4.set_ylim(0, 1)

    st.pyplot(fig4)

    st.divider()

    # 📊 Feature Importance (Logistic Regression)
    st.subheader("Feature Importance")

    features = ['Income', 'Credit', 'Annuity']
    importance = model.coef_[0]

    fig5, ax5 = plt.subplots()
    ax5.barh(features, importance)
    ax5.set_title("Feature Importance")

    st.pyplot(fig5)