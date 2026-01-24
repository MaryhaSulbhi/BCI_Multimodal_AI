import streamlit as st
import numpy as np
import pandas as pd

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="BCI Multimodal AI",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🧠 BCI Multimodal AI System")
st.markdown(
    """
    **Brain–Computer Interface using Multimodal AI**  
    EEG Signal Analysis & Intelligent Prediction Platform
    """
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("⚙️ App Controls")
mode = st.sidebar.selectbox(
    "Select Mode",
    ["EEG Signal Analysis", "Prediction", "About Project"]
)

# --------------------------------------------------
# EEG SIGNAL ANALYSIS
# --------------------------------------------------
if mode == "EEG Signal Analysis":
    st.subheader("📊 EEG Signal Upload & Analysis")

    uploaded_file = st.file_uploader(
        "Upload EEG Data (CSV format)",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        st.success("EEG file uploaded successfully!")
        st.write("### EEG Data Preview")
        st.dataframe(df.head())

        st.write("### Signal Statistics")
        st.write(df.describe())

        st.write("### EEG Signal Visualization")
        st.line_chart(df.iloc[:, :5])  # show first 5 channels

    else:
        st.info("Please upload a CSV file containing EEG signals.")

# --------------------------------------------------
# PREDICTION (DUMMY MODEL)
# --------------------------------------------------
elif mode == "Prediction":
    st.subheader("🤖 EEG-Based Prediction")

    st.warning(
        "This demo uses simulated predictions. "
        "Real model can be connected via cloud storage."
    )

    uploaded_file = st.file_uploader(
        "Upload EEG Data for Prediction",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        st.write("Uploaded EEG Data")
        st.dataframe(df.head())

        if st.button("Run Prediction"):
            # Dummy prediction logic
            prediction_classes = [
                "Left Hand Movement",
                "Right Hand Movement",
                "Rest State",
                "Eye Blink"
            ]

            predicted_class = np.random.choice(prediction_classes)
            confidence = np.random.uniform(85, 99)

            st.success("✅ Prediction Complete")
            st.metric("Predicted Class", predicted_class)
            st.metric("Confidence", f"{confidence:.2f}%")

    else:
        st.info("Upload EEG data to perform prediction.")

# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------
elif mode == "About Project":
    st.subheader("📘 About This Project")

    st.markdown(
        """
        ### 🔹 Project Title
        **BCI Multimodal AI System**

        ### 🔹 Description
        This project focuses on analyzing EEG brain signals using
        Artificial Intelligence techniques to interpret human intent.

        ### 🔹 Technologies Used
        - Python
        - Streamlit
        - NumPy
        - Pandas
        - Deep Learning (CNN – external model)

        ### 🔹 Applications
        - Assistive technologies
        - Neuro-rehabilitation
        - Smart prosthetics
        - Human-computer interaction

        ### 🔹 Deployment
        Deployed using **Streamlit Cloud** with GitHub integration.

        ---
        **Developed as a Final Year Engineering Project**
        """
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption("© 2026 | BCI Multimodal AI | Streamlit Deployment")
