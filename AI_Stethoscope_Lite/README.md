
# AI Stethoscope Lite

This package contains synthetic lung/heart audio, training code, and a FastAPI backend
to experiment with an AI stethoscope pipeline.

## Structure

- ai_stethoscope/data/wav/*.wav : 600 synthetic audio samples
- ai_stethoscope/data/synthetic_meta.csv : metadata with labels
- ai_stethoscope/scripts/train_model.py : train a simple classifier
- ai_stethoscope/scripts/predict_single.py : predict a single .wav file
- ai_stethoscope/scripts/live_mic.py : microphone live inference (demo)
- ai_stethoscope/scripts/app.py : FastAPI backend
- ai_stethoscope/models/ : saved model
- requirements.txt : Python dependencies

## Quickstart

```bash
pip install -r requirements.txt

# Train model
python ai_stethoscope/scripts/train_model.py

# Predict single file
python ai_stethoscope/scripts/predict_single.py ai_stethoscope/data/wav/heart_normal_0001.wav

# Run API
uvicorn ai_stethoscope.scripts.app:app --reload
```
