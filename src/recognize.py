"""
Function 4 — Real-time recognition (one or two hands).

Loads the trained model and classifies the live webcam feed, drawing the
predicted gesture and confidence next to each hand. This is the main demo to
show during the presentation.

Both hands are recognised independently. A left hand is the mirror image of
a right hand, so a model trained on one hand does poorly on the other. Tell
the script which hand the training data was recorded with (--train-hand) and
the other hand is mirrored before classification, so both hands look like
the training hand to the model:
    Right / Left : mirror only the other hand (best, if you know)
    auto         : try each hand as seen and mirrored, keep the more
                   confident prediction (slightly less accurate)
    both         : data has both hands, never mirror

Usage:
    python src/recognize.py --train-hand Right
    python src/recognize.py --threshold 0.7   # only show confident predictions
    python src/recognize.py --hands 1         # old single-hand behaviour

Controls:
    q   quit
"""
import argparse
import os
import pickle

import cv2
import numpy as np

from hand_landmarks import FPSMeter, HandLandmarker, mirror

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


def predict_either_side(model, scaler, features):
    """Classify a hand whichever hand the training data came from.

    Predicts on the hand as seen and on its mirror image, and keeps the
    more confident of the two.
    """
    as_seen = predict(model, scaler, features)
    mirrored = predict(model, scaler, mirror(features))
    return as_seen if as_seen[1] >= mirrored[1] else mirrored


def classify_hand(model, scaler, features, side, train_hand):
    """Classify one hand, mirroring it as --train-hand says (see top)."""
    if train_hand == "auto":
        return predict_either_side(model, scaler, features)
    if train_hand in ("Left", "Right") and side != train_hand:
        features = mirror(features)
    return predict(model, scaler, features)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="hide predictions below this confidence")
    ap.add_argument("--hands", type=int, choices=[1, 2], default=2,
                    help="maximum number of hands to recognise")
    ap.add_argument("--train-hand", choices=["auto", "Left", "Right", "both"],
                    default="auto",
                    help="hand the training data was recorded with")
    args = ap.parse_args()

    model, scaler, labels = load_model()
    detector = HandLandmarker(max_num_hands=args.hands)
    cap = cv2.VideoCapture(0)
    print(f"[recognize] classes: {labels}, up to {args.hands} hand(s). "
          "Press 'q' to quit.")
    fps = FPSMeter()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        fps.tick()
        frame = cv2.flip(frame, 1)

        results = []                               # (side, label, conf)
        for features, raw, side in detector.extract_all(frame):
            detector.draw(frame, raw)
            label, conf = classify_hand(model, scaler, features, side,
                                        args.train_hand)
            if conf < args.threshold:
                label = "uncertain"
            results.append((side, label, conf))
            detector.draw_label(frame, raw, f"{side}: {label} {conf:.2f}",
                                colour=(0, 255, 0), min_y=70)

        results.sort()                             # Left first, then Right
        summary = "  |  ".join(f"{s}: {l} ({c:.2f})" for s, l, c in results)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, summary or "-", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        fps.draw(frame)
        cv2.imshow("Function 4 - Real-time recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print(f"[recognize] {fps.summary()}")


if __name__ == "__main__":
    main()
