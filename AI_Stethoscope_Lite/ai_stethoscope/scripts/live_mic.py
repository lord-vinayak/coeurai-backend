
import sounddevice as sd
import numpy as np
import joblib
import librosa
import os
import queue
import threading

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "stethoscope_model.joblib")

q = queue.Queue()

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(indata.copy())

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Run train_model.py first.")
    model = joblib.load(MODEL_PATH)
    sr = 8000
    duration = 1.0
    chunk_samples = int(duration * sr)
    buffer = np.zeros(chunk_samples)

    def process_loop():
        nonlocal buffer
        while True:
            data = q.get()
            data = data[:, 0]  # mono
            needed = chunk_samples - len(buffer)
            if len(data) >= needed:
                buffer = np.concatenate([buffer, data[:needed]])
                # process buffer
                y = buffer.astype(np.float32)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
                feats = np.mean(mfcc, axis=1).reshape(1, -1)
                proba = model.predict_proba(feats)[0]
                label = model.classes_[np.argmax(proba)]
                print("Live prediction:", label, "| Proba:", proba)
                buffer = np.zeros(chunk_samples)
            else:
                buffer = np.concatenate([buffer, data])

    threading.Thread(target=process_loop, daemon=True).start()

    with sd.InputStream(channels=1, samplerate=sr, callback=audio_callback):
        print("Listening... Ctrl+C to stop.")
        while True:
            sd.sleep(1000)

if __name__ == "__main__":
    main()
