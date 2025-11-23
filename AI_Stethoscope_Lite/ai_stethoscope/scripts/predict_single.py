
import os
import sys
import numpy as np
import librosa
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "stethoscope_model.joblib")

def extract_features(path, n_mfcc=20):
    y, sr = librosa.load(path, sr=8000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

def predict(wav_path):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Run train_model.py first.")
    model = joblib.load(MODEL_PATH)
    feats = extract_features(wav_path).reshape(1, -1)
    proba = model.predict_proba(feats)[0]
    label = model.classes_[np.argmax(proba)]
    return label, proba

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_single.py path/to/file.wav")
        sys.exit(1)
    wav_path = sys.argv[1]
    label, proba = predict(wav_path)
    print("Predicted:", label)
    print("Probabilities:", proba)
