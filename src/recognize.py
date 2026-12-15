"""
Function 4 — Real-time recognition.

Loads the trained model and classifies the live webcam feed, drawing the
predicted gesture and confidence on screen. This is the main demo to show
during the presentation.

Usage:
    python src/recognize.py
    python src/recognize.py --threshold 0.7   # only show confident predictions

Controls:
    q   quit
"""
import argparse
import os
import pickle

import cv2
import numpy as np

from hand_landmarks import HandLandmarker

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models",
                          "gesture_model.pkl")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"No model at {MODEL_PATH}. Run train.py first.")
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["scaler"], bundle["labels"]


def predict(model, scaler, features):
    """Return (label, confidence) for one 63-dim feature vector."""
    x = scaler.transform(features.reshape(1, -1))
    proba = model.predict_proba(x)[0]
    idx = int(np.argmax(proba))
    return model.classes_[idx], float(proba[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="hide predictions below this confidence")
    args = ap.parse_args()

    model, scaler, labels = load_model()
    detector = HandLandmarker()
    cap = cv2.VideoCapture(0)
    print(f"[recognize] classes: {labels}. Press 'q' to quit.")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        features, raw = detector.extract(frame)
        detector.draw(frame, raw)

        label, conf = "-", 0.0
        if features is not None:
            label, conf = predict(model, scaler, features)
            if conf < args.threshold:
                label = "uncertain"

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, f"{label}  ({conf:.2f})", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Function 4 - Real-time recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
