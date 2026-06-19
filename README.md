# Traffic Sign Recognition

A machine learning project that classifies traffic signs from images using handcrafted visual features and a Random Forest classifier. Includes a corrected training notebook and a Streamlit web application for interactive prediction.

---

## Overview

The model takes a traffic sign image as input and predicts which of 13 sign classes it belongs to, along with a confidence score. It was trained on 2,496 images and achieves 93.6% accuracy on the held-out test set.

**Classes supported**

Ahead Only, Caution, Keep Right, No Entry, Priority Road, Speed Limit 30, Speed Limit 50, Speed Limit 60, Speed Limit 80, Stop, Turn Left, Turn Right, Yield.

---

## Project Structure

```
traffic_sign_recognition/
├── app.py                   # Streamlit web application
├── traffic_sign_model.ipynb # Corrected training notebook
├── traffic_sign_rf.pkl      # Trained Random Forest model
├── scaler.pkl               # Fitted StandardScaler
├── class_names.pkl          # Ordered list of class labels
├── requirements.txt         # Python dependencies
└── traffic_signs_clear/     # Dataset folder (images)
```

---

## Setup

**Requirements:** Python 3.9 or later.

```bash
# Install dependencies
pip install -r requirements.txt

# Run the web application
streamlit run app.py
```

The app opens at `http://localhost:8501`.

Place all `.pkl` files in the same directory as `app.py` before running.

---

## How It Works

Each image goes through a three-part feature extraction pipeline before classification.

**1. HOG (Histogram of Oriented Gradients) — 1,764 features**
Captures the direction of edges in the image. This distinguishes the octagonal shape of a Stop sign, the triangular outline of Yield and Caution signs, the circular border of speed limit signs, and the arrow shapes of direction signs.

**2. LBP (Local Binary Pattern) — 26 features**
Captures fine texture patterns in small local regions. This is particularly useful for telling apart speed limit signs, which share the same circular shape but differ only in the numeral inside (30, 50, 60, 80).

**3. HSV Colour Histogram — 82 features**
Describes the distribution of hue, saturation, and value across the image. Traffic signs are designed with distinct, high-contrast colours — red for Stop and No Entry, yellow for Caution and Priority Road, blue for directional signs — which makes colour a strong discriminating feature.

The 1,872 combined features are normalised with StandardScaler and passed to a Random Forest classifier with 300 decision trees.

---

## Model Performance

| Metric | Value |
|---|---|
| Test accuracy | 93.6% |
| Train / test split | 80 / 20 stratified |
| Training images | 1,996 |
| Test images | 500 |
| Classes | 13 |
| Algorithm | Random Forest (300 trees) |

---

## Using the Web App

1. Open `http://localhost:8501` in a browser.
2. Upload a traffic sign image (JPG, PNG, BMP, or WebP).
3. The predicted sign class, confidence percentage, and recommended action appear on the right.
4. The probability breakdown chart shows the model's confidence across all 13 classes.

For best results, upload a clear, front-facing photo where the sign occupies most of the frame.

---

## Dataset

The dataset contains 2,496 images across 13 classes, with 192 images per class. Images are stored as 160x160 PNG files in the `traffic_signs_clear/` folder. File naming follows the pattern `classname_NNN.png`, for example `stop_114.png` or `speed60_090.png`.

---

## What Was Corrected in the Notebook

The original notebook had several issues that were fixed.

- The `preprocess_image` function was defined but never called. The code instead used a separate resize and flatten loop, which produced raw pixel features.
- Raw pixel flattening at 32x32 resolution generated weak features. The corrected version extracts HOG, LBP, and HSV histogram features at 64x64 resolution.
- The StandardScaler was fitted and saved but the Random Forest was trained on unscaled data, creating an inconsistency at inference time. Both the KNN and Random Forest models now train on scaled features, and the saved scaler is used consistently during prediction.

These corrections raised accuracy from approximately 70% to 93.6%.

---

## Dependencies

```
streamlit
opencv-python-headless
scikit-learn
scikit-image
numpy
pandas
joblib
Pillow
matplotlib
seaborn
```

Full versions are listed in `requirements.txt`.
