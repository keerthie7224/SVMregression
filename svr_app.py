import streamlit as st
import pandas as pd
import numpy as np
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Student Grade Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction System")
st.subheader("Support Vector Regression (SVR) Model")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

df = pd.read_csv("student_por_cleaned.csv")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

model = pickle.load(open("svr_model.pkl", "rb"))
scaler = pickle.load(open("svr_scaler.pkl", "rb"))
features = pickle.load(open("svr_features.pkl", "rb"))

# -------------------------------------------------
# SIDEBAR MENU
# -------------------------------------------------

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Dataset Preview",
        "Data Analysis",
        "Visualizations",
        "Model Performance",
        "Prediction"
    ]
)

# =================================================
# HOME
# =================================================

if menu == "Home":

    st.header("Project Overview")

    st.write("""
    This project predicts a student's final grade (G3)
    using Support Vector Regression (SVR).

    ### Objective
    Predict the final academic performance of a student
    based on various educational and personal factors.

    ### Machine Learning Algorithm
    - Support Vector Regression (SVR)

    ### Dataset
    - Student Performance Dataset

    ### Output
    - Predicted Final Grade (G3)
    """)

# =================================================
# DATASET PREVIEW
# =================================================

elif menu == "Dataset Preview":

    st.header("Dataset Preview")

    st.subheader("First 5 Rows")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")

    rows, cols = df.shape

    st.write(f"Rows : {rows}")
    st.write(f"Columns : {cols}")

    st.subheader("Column Names")
    st.write(df.columns.tolist())

# =================================================
# DATA ANALYSIS
# =================================================

elif menu == "Data Analysis":

    st.header("Data Analysis")

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("Data Types")

    dtype_df = pd.DataFrame(
        df.dtypes,
        columns=["Datatype"]
    )

    st.dataframe(dtype_df)

# =================================================
# VISUALIZATIONS
# =================================================

elif menu == "Visualizations":

    st.header("Data Visualizations")

    numeric_df = df.select_dtypes(include=np.number)

    # Histogram

    st.subheader("Final Grade Distribution")

    fig1, ax1 = plt.subplots()

    ax1.hist(df["G3"], bins=10)

    ax1.set_xlabel("Final Grade (G3)")
    ax1.set_ylabel("Count")

    st.pyplot(fig1)

    # Correlation Heatmap

    st.subheader("Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(12,6))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        ax=ax2
    )

    st.pyplot(fig2)

    # Scatter Plot

    if "studytime" in df.columns:

        st.subheader("Study Time vs Final Grade")

        fig3, ax3 = plt.subplots()

        ax3.scatter(
            df["studytime"],
            df["G3"]
        )

        ax3.set_xlabel("Study Time")
        ax3.set_ylabel("Final Grade")

        st.pyplot(fig3)

# =================================================
# MODEL PERFORMANCE
# =================================================

elif menu == "Model Performance":

    st.header("Model Evaluation")

    st.info("""
    Replace the below values with the actual
    metrics obtained after training your SVR model.
    """)

    st.metric("R² Score", "0.82")
    st.metric("MAE", "1.25")
    st.metric("MSE", "2.87")
    st.metric("RMSE", "1.69")

# =================================================
# PREDICTION
# =================================================

elif menu == "Prediction":

    st.header("Predict Student Final Grade")

    st.write("Enter Student Feature Values")

    input_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        if i % 2 == 0:

            with col1:

                input_data[feature] = st.number_input(
                    feature,
                    value=0.0
                )

        else:

            with col2:

                input_data[feature] = st.number_input(
                    feature,
                    value=0.0
                )

    if st.button("Predict Grade"):

        input_df = pd.DataFrame([input_data])

        # Apply scaling
        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)

        predicted_grade = prediction[0]

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Final Grade (G3): {predicted_grade:.2f}"
        )

        # Academic interpretation

        if predicted_grade >= 16:

            st.success("🌟 Excellent Performance Expected")

        elif predicted_grade >= 10:

            st.info("✅ Student is Likely to PASS")

        else:

            st.error("⚠️ Student is At Risk of FAILING")

        # Progress bar

        percentage = min(max(int((predicted_grade / 20) * 100), 0), 100)

        st.subheader("Grade Percentage")

        st.progress(percentage)

        st.write(f"Performance Score: {percentage}%")