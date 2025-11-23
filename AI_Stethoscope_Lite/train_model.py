import os
os.environ["NUMBA_DISABLE_JIT"] = "1"  # Fix for librosa/numba error on Python 3.11

import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# ===================== PATHS ===================== #
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))  # Root folder where script exists
DATA_CSV = os.path.join(PROJECT_ROOT, "data", "synthetic_meta.csv")
WAV_ROOT = os.path.join(PROJECT_ROOT, "data", "wav")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# ===================== FEATURE EXTRACTION ===================== #
def extract_features(path, n_mfcc=20):
    y, sr = librosa.load(path, sr=8000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

# ===================== TRAINING PIPELINE ===================== #
def main():
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"Dataset CSV not found at: {DATA_CSV}")

    df = pd.read_csv(DATA_CSV)
    X, y = [], []

    print("\nExtracting features from audio files...\n")

    for _, row in df.iterrows():
        wav_path = os.path.join(WAV_ROOT, row["filename"])
        if not os.path.exists(wav_path):
            print(f"Missing audio file: {wav_path}")
            continue
        X.append(extract_features(wav_path))
        y.append(row["label"])

    X, y = np.array(X), np.array(y)

    print("\nTraining the model...\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "stethoscope_model.joblib")
    joblib.dump(pipe, model_path)

    print(f"\nModel saved successfully at: {model_path}\n")

# ===================== RUN ===================== #
if __name__ == "__main__":
    main()
