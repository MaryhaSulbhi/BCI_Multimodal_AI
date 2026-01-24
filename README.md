# 🧠 Brain Computer Interface (BCI) - Multimodal AI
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

# EEG Dataset

This project uses an EEG Motor Imagery dataset to study
brain–computer interface (BCI) systems.

The dataset contains multi-channel EEG recordings collected
from human subjects while performing motor imagery tasks
such as imagining left-hand and right-hand movements.

Source: PhysioNet
Use case: EEG signal classification for BCI applications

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


[![Live Demo](https://img.shields.io/badge/Live-Demo-green)](https://bcimultimodalai-bvc7f2bvxedhk54wtyjkuu.streamlit.app)

