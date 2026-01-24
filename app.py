# import streamlit as st
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from tensorflow.keras.models import load_model
# import time
# import os

# # ------------------ Page Config ------------------
# st.set_page_config(
#     page_title="BCI Multimodal AI",
#     page_icon="🧠",
#     layout="wide"
# )

# # ------------------ Load Model ------------------
# MODEL_PATH = "bci_cnn_multimodal.h5"

# model = None
# if os.path.exists(MODEL_PATH):
#     model = load_model(MODEL_PATH)
# else:
#     st.warning("⚠️ Model file not found. Prediction will be disabled.")


# # ------------------ UI ------------------

# st.title("🧠 Brain Computer Interface - Multimodal AI")
# st.write("EEG-based Motor Imagery Classification using Deep Learning")

# class_labels = ["Left Hand", "Right Hand", "Foot"]

# # ------------------ File Upload ------------------
# uploaded_file = st.file_uploader(
#     "📂 Upload EEG file (.npy or .csv)", type=["npy", "csv"]
# )

# eeg = None
# df = None
# probabilities = None

# # ------------------ Load EEG ------------------
# if uploaded_file is not None:

#     if uploaded_file.name.endswith(".npy"):
#         eeg = np.load(uploaded_file)
#         st.write("EEG data shape:", eeg.shape)

#     else:
#         df = pd.read_csv(uploaded_file)
#         st.write("EEG data preview:")
#         st.dataframe(df.head())

#         # ✅ FIX: Select only numeric EEG columns
#         numeric_df = df.select_dtypes(include=["int64", "float64"])

#         if numeric_df.empty:
#             st.error("❌ No numeric EEG channels found in the uploaded CSV.")
#         else:
#             st.subheader("📊 EEG Signal Visualization")

#             channels = st.multiselect(
#                 "Select EEG channels to visualize",
#                 options=numeric_df.columns.tolist(),
#                 default=numeric_df.columns.tolist()[:3]
#             )

#             if channels:
#                 st.line_chart(numeric_df[channels])
#             else:
#                 st.info("Please select at least one EEG channel.")

#             # Convert to numpy for model
#             eeg = numeric_df.values.T  # shape: (channels, samples)

#     # ------------------ Fix Shape ------------------
#     if eeg is not None and eeg.shape == (64, 641):
#         eeg = eeg[..., np.newaxis]
#         eeg = np.expand_dims(eeg, axis=0)

#     # ------------------ Prediction ------------------
#     if eeg is not None and model is not None:
#         if st.button("🔍 Predict"):
#             prediction = model.predict(eeg)
#             predicted_class = np.argmax(prediction, axis=1)[0]
#             probabilities = prediction[0]

#             st.success(f"✅ Predicted Class: **{class_labels[predicted_class]}**")

#             # ---- Probability Table ----
#             st.subheader("📌 Prediction Probabilities")
#             for label, prob in zip(class_labels, probabilities):
#                 st.write(f"{label}: {prob:.4f}")

#             # ---- Bar Chart ----
#             fig, ax = plt.subplots()
#             ax.bar(class_labels, probabilities)
#             ax.set_ylim(0, 1)
#             ax.set_ylabel("Probability")
#             ax.set_title("Class Probability Distribution")
#             st.pyplot(fig)

# # ------------------ Real-Time Simulation ------------------
# if eeg is not None and model is not None:
#     st.subheader("🟢 Real-Time EEG Simulation")

#     if st.button("▶ Start Real-Time Simulation"):
#         placeholder = st.empty()

#         for i in range(10):
#             noisy_eeg = eeg + np.random.normal(0, 0.01, eeg.shape)
#             prediction = model.predict(noisy_eeg)

#             pred_class = np.argmax(prediction, axis=1)[0]
#             confidence = np.max(prediction)

#             placeholder.info(
#                 f"Step {i+1} | Predicted: {class_labels[pred_class]} "
#                 f"(Confidence: {confidence:.2f})"
#             )
#             time.sleep(1)

# # ------------------ Model Performance ------------------
# st.subheader("📈 Model Performance")

# if os.path.exists("training_history.npy"):
#     history_data = np.load("training_history.npy", allow_pickle=True).item()

#     fig1, ax1 = plt.subplots()
#     ax1.plot(history_data["accuracy"], label="Train Accuracy")
#     ax1.plot(history_data["val_accuracy"], label="Validation Accuracy")
#     ax1.set_xlabel("Epochs")
#     ax1.set_ylabel("Accuracy")
#     ax1.legend()
#     st.pyplot(fig1)

#     fig2, ax2 = plt.subplots()
#     ax2.plot(history_data["loss"], label="Train Loss")
#     ax2.plot(history_data["val_loss"], label="Validation Loss")
#     ax2.set_xlabel("Epochs")
#     ax2.set_ylabel("Loss")
#     ax2.legend()
#     st.pyplot(fig2)

# else:
#     st.info("📊 Model performance plots will appear after training.")


# # --------------------------------------------------
# # FOOTER
# # --------------------------------------------------
# st.divider()
# st.caption("© 2026 | BCI Multimodal AI | Streamlit Deployment")















# import streamlit as st
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from tensorflow.keras.models import load_model
# import time
# import os

# # ------------------ Page Config ------------------
# st.set_page_config(
#     page_title="BCI Multimodal AI",
#     page_icon="🧠",
#     layout="wide"
# )

# # ------------------ Sidebar ------------------
# st.sidebar.header("⚙️ App Controls")

# mode = st.sidebar.selectbox(
#     "Select Mode",
#     ["EEG Signal Analysis", "Prediction", "About Project"]
# )

# st.sidebar.markdown("---")
# st.sidebar.info("🧠 BCI Multimodal AI Dashboard")

# # ------------------ Load Model ------------------
# MODEL_PATH = "bci_cnn_multimodal.h5"

# model = None
# if os.path.exists(MODEL_PATH):
#     model = load_model(MODEL_PATH)
# else:
#     st.warning("⚠️ Model file not found. Prediction will be disabled.")

# class_labels = ["Left Hand", "Right Hand", "Foot"]

# # ------------------ File Upload ------------------
# uploaded_file = st.sidebar.file_uploader(
#     "📂 Upload EEG file (.npy or .csv)",
#     type=["npy", "csv"]
# )

# eeg = None
# df = None

# # ------------------ Load EEG ------------------
# if uploaded_file is not None:
#     if uploaded_file.name.endswith(".npy"):
#         eeg = np.load(uploaded_file)
#         st.sidebar.success("✅ EEG .npy file loaded")

#     else:
#         df = pd.read_csv(uploaded_file)

#         numeric_df = df.select_dtypes(include=["int64", "float64"])
#         if not numeric_df.empty:
#             eeg = numeric_df.values.T  # (channels, samples)

# # ------------------ Fix Shape ------------------
# if eeg is not None and eeg.shape == (64, 641):
#     eeg = eeg[..., np.newaxis]
#     eeg = np.expand_dims(eeg, axis=0)

# # =================================================
# #               MODE 1: EEG ANALYSIS
# # =================================================
# if mode == "EEG Signal Analysis":
#     st.title("📊 EEG Signal Analysis")

#     if df is not None:
#         st.subheader("EEG Data Preview")
#         st.dataframe(df.head())

#         numeric_df = df.select_dtypes(include=["int64", "float64"])

#         if numeric_df.empty:
#             st.error("❌ No numeric EEG channels found.")
#         else:
#             channels = st.multiselect(
#                 "Select EEG channels to visualize",
#                 numeric_df.columns.tolist(),
#                 default=numeric_df.columns.tolist()[:3]
#             )

#             if channels:
#                 st.line_chart(numeric_df[channels])
#             else:
#                 st.info("Select at least one channel.")

#     else:
#         st.info("📂 Upload a CSV EEG file from the sidebar.")

# # =================================================
# #               MODE 2: PREDICTION
# # =================================================
# elif mode == "Prediction":
#     st.title("🔍 EEG Prediction")

#     if eeg is not None and model is not None:

#         if st.button("🔮 Predict EEG Class"):
#             prediction = model.predict(eeg)
#             predicted_class = np.argmax(prediction, axis=1)[0]
#             probabilities = prediction[0]

#             st.success(f"✅ Predicted Class: **{class_labels[predicted_class]}**")

#             st.subheader("📌 Prediction Probabilities")
#             for label, prob in zip(class_labels, probabilities):
#                 st.write(f"{label}: {prob:.4f}")

#             fig, ax = plt.subplots()
#             ax.bar(class_labels, probabilities)
#             ax.set_ylim(0, 1)
#             ax.set_ylabel("Probability")
#             ax.set_title("Class Probability Distribution")
#             st.pyplot(fig)

#         # -------- Real-Time Simulation --------
#         st.subheader("🟢 Real-Time EEG Simulation")

#         if st.button("▶ Start Real-Time Simulation"):
#             placeholder = st.empty()

#             for i in range(10):
#                 noisy_eeg = eeg + np.random.normal(0, 0.01, eeg.shape)
#                 prediction = model.predict(noisy_eeg)

#                 pred_class = np.argmax(prediction, axis=1)[0]
#                 confidence = np.max(prediction)

#                 placeholder.info(
#                     f"Step {i+1} | Predicted: {class_labels[pred_class]} "
#                     f"(Confidence: {confidence:.2f})"
#                 )
#                 time.sleep(1)

#     else:
#         st.warning("⚠️ Please upload EEG data and ensure model is available.")

# # =================================================
# #               MODE 3: ABOUT PROJECT
# # =================================================
# elif mode == "About Project":
#     st.title("ℹ️ About the Project")

#     st.markdown("""
#     ### 🧠 BCI Multimodal AI System

#     This project focuses on **EEG-based Motor Imagery Classification**
#     using **Deep Learning (CNN)** models.

#     #### 🚀 Key Features
#     - EEG signal visualization
#     - Multiclass prediction (Left Hand, Right Hand, Foot)
#     - Real-time EEG simulation
#     - Model performance tracking

#     #### 🛠 Tech Stack
#     - Python
#     - Streamlit
#     - TensorFlow / Keras
#     - NumPy, Pandas, Matplotlib

#     #### 🎯 Applications
#     - Brain-Computer Interfaces
#     - Neurorehabilitation
#     - Assistive technologies

#     ---
#     Developed as part of a **BCI Multimodal AI Research Project**
#     """)

# # =================================================
# #           MODEL PERFORMANCE (GLOBAL)
# # =================================================
# st.markdown("---")
# st.subheader("📈 Model Performance")

# if os.path.exists("training_history.npy"):
#     history_data = np.load("training_history.npy", allow_pickle=True).item()

#     fig1, ax1 = plt.subplots()
#     ax1.plot(history_data["accuracy"], label="Train Accuracy")
#     ax1.plot(history_data["val_accuracy"], label="Validation Accuracy")
#     ax1.set_xlabel("Epochs")
#     ax1.set_ylabel("Accuracy")
#     ax1.legend()
#     st.pyplot(fig1)

#     fig2, ax2 = plt.subplots()
#     ax2.plot(history_data["loss"], label="Train Loss")
#     ax2.plot(history_data["val_loss"], label="Validation Loss")
#     ax2.set_xlabel("Epochs")
#     ax2.set_ylabel("Loss")
#     ax2.legend()
#     st.pyplot(fig2)
# else:
#     st.info("📊 Model performance plots will appear after training.")

# # --------------------------------------------------
# # FOOTER
# # --------------------------------------------------
# st.divider()
# st.caption("© 2026 | BCI Multimodal AI | Streamlit Deployment")




















import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import time
import os


# ------------------ Page Config ------------------
st.set_page_config(
    page_title="BCI Multimodal AI",
    page_icon="🧠",
    layout="wide"
)

# ------------------ Sidebar ------------------
st.sidebar.header("⚙️ App Controls")
mode = st.sidebar.selectbox(
    "Select Mode",
    ["EEG Signal Analysis", "Prediction", "About Project"]
)
st.sidebar.markdown("---")
st.sidebar.info("🧠 BCI Multimodal AI Dashboard")

# ------------------ Load Model ------------------
MODEL_PATH = "bci_cnn_multimodal.h5"
model = None
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
else:
    st.warning("⚠️ Model file not found. Prediction will be disabled.")

class_labels = ["Left Hand", "Right Hand", "Foot"]

# ------------------ File Upload ------------------
uploaded_file = st.sidebar.file_uploader(
    "📂 Upload EEG file (.npy or .csv)", type=["npy", "csv"]
)
eeg = None
df = None

# ------------------ Load EEG ------------------
if uploaded_file is not None:
    if uploaded_file.name.endswith(".npy"):
        eeg = np.load(uploaded_file)
        st.sidebar.success("✅ EEG .npy file loaded")
    else:
        df = pd.read_csv(uploaded_file)
        numeric_df = df.select_dtypes(include=["int64", "float64"])
        if numeric_df.empty:
            st.sidebar.error("❌ No numeric EEG channels found.")
        else:
            eeg = numeric_df.values.T  # shape: (channels, samples)
            st.sidebar.success("✅ EEG CSV file loaded")

# ------------------ Fix EEG Shape ------------------
if eeg is not None and eeg.shape == (64, 641):
    eeg = eeg[..., np.newaxis]
    eeg = np.expand_dims(eeg, axis=0)

# =================================================
#                  MODE: EEG ANALYSIS
# =================================================
if mode == "EEG Signal Analysis":
    st.title("📊 EEG Signal Analysis")

    if df is not None:
        st.subheader("EEG Data Preview")
        st.dataframe(df.head())

        numeric_df = df.select_dtypes(include=["int64", "float64"])
        if not numeric_df.empty:
            channels = st.multiselect(
                "Select EEG channels to visualize",
                numeric_df.columns.tolist(),
                default=numeric_df.columns.tolist()[:3]
            )
            if channels:
                st.line_chart(numeric_df[channels])
            else:
                st.info("Select at least one channel.")
    else:
        st.info("📂 Upload a CSV EEG file from the sidebar.")

# =================================================
#                  MODE: PREDICTION
# =================================================
elif mode == "Prediction":
    st.title("🔍 EEG Prediction")

    if eeg is not None and model is not None:

        if st.button("🔮 Predict EEG Class"):
            prediction = model.predict(eeg)
            predicted_class = np.argmax(prediction, axis=1)[0]
            probabilities = prediction[0]

            st.success(f"✅ Predicted Class: **{class_labels[predicted_class]}**")
            st.subheader("📌 Prediction Probabilities")
            for label, prob in zip(class_labels, probabilities):
                st.write(f"{label}: {prob:.4f}")

            fig, ax = plt.subplots()
            ax.bar(class_labels, probabilities)
            ax.set_ylim(0, 1)
            ax.set_ylabel("Probability")
            ax.set_title("Class Probability Distribution")
            st.pyplot(fig)

        # -------- Real-Time Simulation --------
        st.subheader("🟢 Real-Time EEG Simulation")
        if st.button("▶ Start Real-Time Simulation"):
            placeholder = st.empty()
            for i in range(10):
                noisy_eeg = eeg + np.random.normal(0, 0.01, eeg.shape)
                prediction = model.predict(noisy_eeg)
                pred_class = np.argmax(prediction, axis=1)[0]
                confidence = np.max(prediction)
                placeholder.info(
                    f"Step {i+1} | Predicted: {class_labels[pred_class]} "
                    f"(Confidence: {confidence:.2f})"
                )
                time.sleep(1)
    else:
        st.warning("⚠️ Please upload EEG data and ensure the model is available.")

# =================================================
#                  MODE: ABOUT PROJECT
# =================================================
elif mode == "About Project":
    st.title("ℹ️ About the Project")
    st.markdown("""
    ### 🧠 BCI Multimodal AI System

    This project focuses on **EEG-based Motor Imagery Classification**
    using **Deep Learning (CNN)** models.

    #### 🚀 Key Features
    - EEG signal visualization
    - Multiclass prediction (Left Hand, Right Hand, Foot)
    - Real-time EEG simulation
    - Model performance tracking

    #### 🛠 Tech Stack
    - Python
    - Streamlit
    - TensorFlow / Keras
    - NumPy, Pandas, Matplotlib

    #### 🎯 Applications
    - Brain-Computer Interfaces
    - Neurorehabilitation
    - Assistive technologies

    ---
    Developed as part of a **BCI Multimodal AI Research Project**
    """)

# =================================================
#               MODEL PERFORMANCE
# =================================================
st.markdown("---")
st.subheader("📈 Model Performance")
if os.path.exists("training_history.npy"):
    history_data = np.load("training_history.npy", allow_pickle=True).item()

    fig1, ax1 = plt.subplots()
    ax1.plot(history_data["accuracy"], label="Train Accuracy")
    ax1.plot(history_data["val_accuracy"], label="Validation Accuracy")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.plot(history_data["loss"], label="Train Loss")
    ax2.plot(history_data["val_loss"], label="Validation Loss")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")
    ax2.legend()
    st.pyplot(fig2)
else:
    st.info("📊 Model performance plots will appear after training.")

# ------------------ Footer ------------------
st.divider()
st.caption("© 2026 | BCI Multimodal AI | Streamlit Deployment")


import gdown
import os
import streamlit as st
from tensorflow.keras.models import load_model

MODEL_PATH = "bci_cnn_multimodal.h5"
GDRIVE_ID = "1YzPowyUnY63ipzrmI-jj1CdgHbQgMwWC"

if not os.path.exists(MODEL_PATH):
    with st.spinner("📥 Downloading model (first run only)..."):
        gdown.download(
            f"https://drive.google.com/uc?id={GDRIVE_ID}",
            MODEL_PATH,
            quiet=False
        )

model = load_model(MODEL_PATH)
