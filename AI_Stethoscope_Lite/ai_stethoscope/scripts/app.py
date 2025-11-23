from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import tempfile
import os
import numpy as np
import librosa
import joblib

# ============ PATHS (MATCHES YOUR FOLDER) ============ #
# Current file: ai_stethoscope/scripts/app.py
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ai_stethoscope/
MODEL_PATH = os.path.join(BASE_DIR, "models", "stethoscope_model.joblib")

# ============ FEATURE EXTRACTION ============ #
def extract_features(path, n_mfcc=20):
    y, sr = librosa.load(path, sr=8000)  # Fixed sample rate
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc, axis=1)

# ============ APP LIFESPAN (MODEL LOAD) ============ #
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model not found.\nTrain model first → python train_model.py\nExpected at: {MODEL_PATH}"
        )
    model = joblib.load(MODEL_PATH)
    print("✔ Model loaded successfully!")
    yield
    print("🛑 API Shutdown")

# ============ FASTAPI APP ============ #
app = FastAPI(
    title="AI Stethoscope API",
    description="Upload a .wav heart/lung sound to classify abnormality.",
    version="1.0.0",
    lifespan=lifespan
)

# ============ PREDICT ENDPOINT ============ #
@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav audio files are accepted.")

    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        # Extract features & predict
        feats = extract_features(tmp_path).reshape(1, -1)
        proba = model.predict_proba(feats)[0]
        label = model.classes_[np.argmax(proba)]

        # Return JSON response
        return JSONResponse({
            "prediction": label,
            "probabilities": {cls: float(p) for cls, p in zip(model.classes_, proba)}
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)  # Clean temp file properly
