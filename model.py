# ==============================
# Gender Detection Model (FINAL FIXED FOR CSV + PREDICTION)
# ==============================

import os
import argparse
from typing import List, Tuple

import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

import librosa  # 🔥 REQUIRED


# -----------------------------
# Configuration
# -----------------------------
CLASS_NAMES = ["Female", "Male"]
LABEL_TO_INDEX = {"female": 0, "male": 1}

VOICE_CSV_FEATURE_COLUMNS: List[str] = [
    "meanfreq", "sd", "median", "Q25", "Q75", "IQR",
    "skew", "kurt", "sp.ent", "sfm", "mode", "centroid",
    "meanfun", "minfun", "maxfun", "meandom",
    "mindom", "maxdom", "dfrange", "modindx",
]


# -----------------------------
# Load CSV Dataset
# -----------------------------
def load_voice_csv_dataset(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:

    print("Loading CSV Dataset...")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"voice.csv not found: {csv_path}")

    df = pd.read_csv(csv_path)

    df.columns = [c.strip() for c in df.columns]

    if "label" not in df.columns:
        raise ValueError("CSV must contain 'label' column")

    missing = [c for c in VOICE_CSV_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[VOICE_CSV_FEATURE_COLUMNS].astype(np.float32).values
    X = np.nan_to_num(X)

    y_raw = df["label"].astype(str).str.lower().values
    y = np.array([LABEL_TO_INDEX[v] for v in y_raw])

    print("Dataset Loaded Successfully!")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# -----------------------------
# Feature Extraction (CRITICAL)
# -----------------------------
def extract_voicecsv_features_from_audio(file_path, sr=22050):

    y, sr = librosa.load(file_path, sr=sr)

    meanfreq = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    sd = np.std(y)
    median = np.median(y)
    Q25 = np.percentile(y, 25)
    Q75 = np.percentile(y, 75)
    IQR = Q75 - Q25

    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    skew = np.mean((spec_centroid - np.mean(spec_centroid))**3)
    kurt = np.mean((spec_centroid - np.mean(spec_centroid))**4)

    sp_ent = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))  # matches sp.ent
    sfm = np.mean(librosa.feature.spectral_flatness(y=y))

    mode = np.argmax(np.abs(np.fft.fft(y)))
    centroid = np.mean(spec_centroid)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    meanfun = np.mean(mfcc)
    minfun = np.min(mfcc)
    maxfun = np.max(mfcc)

    meandom = np.mean(y)
    mindom = np.min(y)
    maxdom = np.max(y)
    dfrange = maxdom - mindom
    modindx = np.std(y)

    features = np.array([
        meanfreq, sd, median, Q25, Q75, IQR,
        skew, kurt, sp_ent, sfm, mode, centroid,
        meanfun, minfun, maxfun,
        meandom, mindom, maxdom, dfrange, modindx
    ], dtype=np.float32)

    return features


# -----------------------------
# Model
# -----------------------------
def build_model(input_dim):

    model = Sequential([
        tf.keras.Input(shape=(input_dim,)),
        Dense(256, activation="relu"),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(2, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# -----------------------------
# Training
# -----------------------------
def train_model(dataset_path, model_path="model.h5"):

    print("Loading Dataset...")
    X, y = load_voice_csv_dataset(dataset_path)

    print("Splitting Data...")
    y_cat = to_categorical(y, num_classes=2)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y
    )

    print("Scaling Data...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    print("Building Model...")
    model = build_model(X.shape[1])

    print("Training Started...")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    print("Saving Model...")
    model.save(model_path, include_optimizer=False)

    joblib.dump(scaler, model_path + ".scaler.joblib")

    print("Training Complete!")
    print(f"Model saved as {model_path}")


# -----------------------------
# MAIN
# -----------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-dir", type=str, default="dataset/voice.csv")
    parser.add_argument("--model-path", type=str, default="model.h5")

    args = parser.parse_args()

    train_model(args.dataset_dir, args.model_path)


if __name__ == "__main__":
    main()