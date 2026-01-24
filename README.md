# 🧠 Brain Computer Interface (BCI) – Multimodal AI

An end-to-end **EEG-based Motor Imagery Classification system** using **Deep Learning (CNN)** and an interactive **Streamlit web application**.

This project demonstrates how brain signals can be processed and classified to predict human motor intentions such as **Left Hand**, **Right Hand**, and **Foot movement**.

---

## 🚀 Features

- 📂 Upload EEG data files (`.npy` or `.csv`)
- 🧠 Deep Learning CNN model for classification
- 📊 Class probability visualization
- 🟢 Real-time EEG signal simulation
- 📈 Training vs Validation performance plots
- 🌐 Interactive web interface using Streamlit

---

## 🧪 Model Details

- **Input Shape:** `(1, 64, 641, 1)`
- **Architecture:** Convolutional Neural Network (CNN)
- **Loss Function:** Sparse Categorical Crossentropy
- **Optimizer:** Adam
- **Classes:**
  - Left Hand
  - Right Hand
  - Foot

> ⚠️ The trained model file (`.h5`) is **not included in this repository** due to GitHub’s 100 MB file size limitation.

---

## 📥 Trained Model Download

Download the trained model from the link below and place it in the project root directory:

