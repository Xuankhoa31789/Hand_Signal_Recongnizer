"""
Function 5 — Application: gesture -> action (with stabilisation).

Builds on recognition and adds two things a raw classifier doesn't have:
  1) temporal smoothing (majority vote over the last N frames) so a gesture
     must be held briefly before it fires — this removes flicker,
  2) an action map: each stable gesture triggers a command exactly once
     (on the transition), e.g. to control a simple on-screen media panel.

This is the "intelligent system" wrapper to demo and to describe in the
report's Implementation section. Edit ACTIONS to map your own gestures.

Usage:
    python src/app.py
Controls:
    q   quit
"""
import argparse
import os
import pickle
from collections import deque, Counter

import cv2
import numpy as np

from hand_landmarks import HandLandmarker

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models",
                          "gesture_model.pkl")

# Map each gesture label to a human-readable action.
# Change the keys to match the labels you collected in collect_data.py.
ACTIONS = {
    "palm": "PLAY  / RESUME",
    "fist": "PAUSE / STOP",
    "thumbs_up": "VOLUME  UP",
    "peace": "NEXT TRACK",
}


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"No model at {MODEL_PATH}. Run train.py first.")
    with open(MODEL_PATH, "rb") as f:
        b = pickle.load(f)
    return b["model"], b["scaler"], b["labels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--window", type=int, default=8,
                    help="frames of majority vote before a gesture is 'stable'")
    args = ap.parse_args()

    model, scaler, labels = load_model()
    detector = HandLandmarker()
    cap = cv2.VideoCapture(0)

    history = deque(maxlen=args.window)
    stable_gesture = None          # the currently-held stable gesture
    last_fired = None              # last action we triggered
    banner = "ready"

    print(f"[app] gestures->actions: {ACTIONS}. Press 'q' to quit.")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        features, raw = detector.extract(frame)
        detector.draw(frame, raw)

        current = None
        if features is not None:
            x = scaler.transform(features.reshape(1, -1))
            proba = model.predict_proba(x)[0]
            idx = int(np.argmax(proba))
            if proba[idx] >= args.threshold:
                current = model.classes_[idx]
        history.append(current)

        # majority vote over the window -> stable gesture
        votes = Counter(h for h in history if h is not None)
        if votes and votes.most_common(1)[0][1] >= args.window // 2 + 1:
            stable_gesture = votes.most_common(1)[0][0]
        else:
            stable_gesture = None

        # fire the action once, on transition into a new stable gesture
        if stable_gesture and stable_gesture != last_fired:
            action = ACTIONS.get(stable_gesture, f"(no action for {stable_gesture})")
            banner = f"{stable_gesture} -> {action}"
            print(f"[app] FIRED: {banner}")
            last_fired = stable_gesture
        elif stable_gesture is None:
            last_fired = None          # reset so the same gesture can re-fire

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(frame, banner, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("Function 5 - Gesture control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
