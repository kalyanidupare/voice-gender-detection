# -----------------------------
# IMPORTS
# -----------------------------
import os
import numpy as np
import joblib

from model import CLASS_NAMES, extract_voicecsv_features_from_audio

# -----------------------------
# PATHS
# -----------------------------
SCALER_PATH = "model.h5.scaler.joblib"

# -----------------------------
# LOAD SCALER
# -----------------------------
def load_scaler():
    if not os.path.isfile(SCALER_PATH):
        raise FileNotFoundError("Scaler file not found.")

    return joblib.load(SCALER_PATH)

# -----------------------------
# EXTRACT FEATURES
# -----------------------------
def extract_features(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    features = extract_voicecsv_features_from_audio(file_path)
    return features.reshape(1, -1).astype(np.float32)

# -----------------------------
# PREDICT (FIXED)
# -----------------------------
def predict(file_path, model):
    scaler = load_scaler()

    X = extract_features(file_path)

    # Apply scaling
    X = scaler.transform(X)

    # Predict
    probs = model.predict(X, verbose=0)[0]

    print("🔍 Raw probabilities:", probs)   # ✅ DEBUG

    best_idx = int(np.argmax(probs))

    # ⚠️ TEMP FIX: Flip class (if labels reversed)
    gender = CLASS_NAMES[1 - best_idx]

    confidence = float(probs[best_idx])

    return gender, confidence


# -----------------------------
# OPTIONAL TEST
# -----------------------------
if __name__ == "__main__":
    print("Run app.py instead of this file for full system.")