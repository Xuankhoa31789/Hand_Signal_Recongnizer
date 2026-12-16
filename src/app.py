"""
Function 5 — Application: gesture -> action (with stabilisation).

Builds on recognition and adds two things a raw classifier doesn't have:
  1) temporal smoothing (majority vote over the last N frames) so a gesture
     must be held briefly before it fires — this removes flicker,
  2) an action map: each stable gesture triggers a command exactly once
     (on the transition), e.g. to control a simple on-screen media panel.

This is the "intelligent system" wrapper to demo and to describe in the
report's Implementation section. Edit ACTIONS to map your own gestures.

Up to two hands are tracked. Each hand (Left / Right) has its own vote
window and fires its own actions, so both hands can give commands at once.
Classification is shared with recognize.py (same --train-hand option).

Usage:
    python src/app.py
    python src/app.py --train-hand Right   # data recorded with right hand
    python src/app.py --hands 1            # single-hand behaviour
Controls:
    q   quit
"""
import argparse
import os
import pickle
from collections import deque, Counter

import cv2

from hand_landmarks import FPSMeter, HandLandmarker
from recognize import classify_hand

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models",
                          "gesture_model.pkl")

# Map each gesture label to a human-readable action.
# Change the keys to match the labels you collected in collect_data.py.
ACTIONS = {
    "palm": "PLAY  / RESUME",
    "fist": "PAUSE / STOP",
    "thumbs_up": "VOLUME  UP",
    "thumbs_down": "VOLUME  DOWN",
    "peace": "NEXT TRACK",
}


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"No model at {MODEL_PATH}. Run train.py first.")
    with open(MODEL_PATH, "rb") as f:
        b = pickle.load(f)
    return b["model"], b["scaler"], b["labels"]


class HandTrack:
    """Stabilisation state for one hand (Left or Right)."""

    def __init__(self, window):
        self.window = window
        self.history = deque(maxlen=window)
        self.last_fired = None     # last action this hand triggered
        self.banner = "ready"

    def update(self, current, side):
        """Add this frame's prediction (or None); fire on a new stable gesture."""
        self.history.append(current)

        # majority vote over the window -> stable gesture
        votes = Counter(h for h in self.history if h is not None)
        if votes and votes.most_common(1)[0][1] >= self.window // 2 + 1:
            stable_gesture = votes.most_common(1)[0][0]
        else:
            stable_gesture = None

        # fire the action once, on transition into a new stable gesture
        if stable_gesture and stable_gesture != self.last_fired:
            action = ACTIONS.get(stable_gesture,
                                 f"(no action for {stable_gesture})")
            self.banner = f"{stable_gesture} -> {action}"
            print(f"[app] FIRED ({side}): {self.banner}")
            self.last_fired = stable_gesture
        elif stable_gesture is None:
            self.last_fired = None     # reset so the same gesture can re-fire


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--window", type=int, default=8,
                    help="frames of majority vote before a gesture is 'stable'")
    ap.add_argument("--hands", type=int, choices=[1, 2], default=2,
                    help="maximum number of hands to track")
    ap.add_argument("--train-hand", choices=["auto", "Left", "Right", "both"],
                    default="both",
                    help="hand the training data was recorded with "
                         "(see recognize.py)")
    args = ap.parse_args()

    model, scaler, labels = load_model()
    detector = HandLandmarker(max_num_hands=args.hands)
    cap = cv2.VideoCapture(0)

    tracks = {side: HandTrack(args.window) for side in ("Left", "Right")}

    print(f"[app] gestures->actions: {ACTIONS}, up to {args.hands} hand(s). "
          "Press 'q' to quit.")
    fps = FPSMeter()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        fps.tick()
        frame = cv2.flip(frame, 1)

        current = {"Left": None, "Right": None}
        for features, raw, side in detector.extract_all(frame):
            detector.draw(frame, raw)
            label, conf = classify_hand(model, scaler, features, side,
                                        args.train_hand)
            if conf >= args.threshold and current[side] is None:
                current[side] = label
            detector.draw_label(frame, raw,
                                f"{side}: {label if conf >= args.threshold else '-'}",
                                min_y=105)

        for side, track in tracks.items():
            track.update(current[side], side)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), -1)
        for row, side in enumerate(("Left", "Right")):
            cv2.putText(frame, f"{side}: {tracks[side].banner}",
                        (10, 30 + 35 * row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        fps.draw(frame)
        cv2.imshow("Function 5 - Gesture control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print(f"[app] {fps.summary()}")


if __name__ == "__main__":
    main()
