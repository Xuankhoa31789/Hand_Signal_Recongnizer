"""
Function 1 — Hand detection & landmark extraction.

Wraps MediaPipe Hands. Given a camera frame it:
  - detects one hand (extract) or up to two hands (extract_all),
  - returns the 21 landmarks as a normalised 63-dim feature vector
    (translation- and scale-invariant, so the classifier generalises
     across hand position/size),
  - optionally draws the skeleton on the frame.

Run this file directly to see the live landmark overlay (no model needed):
    python src/hand_landmarks.py
"""
import time

import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# 21 landmarks x (x, y, z) = 63 features
NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3


def normalise(landmarks: np.ndarray) -> np.ndarray:
    """Make the feature vector invariant to where the hand is and how big it is.

    1) shift so the wrist (landmark 0) is the origin,
    2) scale so the largest coordinate magnitude is 1.
    landmarks: (21, 3) array -> returns (63,) float32 vector.
    """
    base = landmarks[0]                      # wrist
    centred = landmarks - base               # translation invariant
    max_val = np.max(np.abs(centred))
    if max_val > 0:
        centred = centred / max_val          # scale invariant
    return centred.flatten().astype(np.float32)


def mirror(features: np.ndarray) -> np.ndarray:
    """Left/right mirror image of a normalised (63,) feature vector.

    The vector is already centred on the wrist, so negating every x
    coordinate turns a left hand into the equivalent right hand (and back).
    """
    m = features.reshape(NUM_LANDMARKS, 3).copy()
    m[:, 0] *= -1
    return m.flatten()


class FPSMeter:
    """Frames-per-second of the whole loop (camera + detection + model).

    tick() once per frame; .fps is a smoothed live value for the overlay,
    summary() gives the average over the run (the number to report).
    """

    def __init__(self, smoothing=0.9):
        self.smoothing = smoothing
        self.fps = 0.0
        self.frames = 0
        self.start = self.last = None

    def tick(self):
        now = time.perf_counter()
        if self.last is not None:
            inst = 1.0 / max(now - self.last, 1e-6)
            self.fps = inst if self.frames == 1 else (
                self.smoothing * self.fps + (1 - self.smoothing) * inst)
        else:
            self.start = now
        self.last = now
        self.frames += 1

    def draw(self, frame_bgr):
        h = frame_bgr.shape[0]
        cv2.putText(frame_bgr, f"FPS: {self.fps:.1f}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    def summary(self):
        if self.frames < 2:
            return "not enough frames to measure FPS"
        avg = (self.frames - 1) / (self.last - self.start)
        return (f"average FPS = {avg:.1f} over {self.frames} frames "
                f"({self.last - self.start:.1f} s)")


class HandLandmarker:
    """Thin reusable wrapper around MediaPipe Hands."""

    def __init__(self, max_num_hands=1, detection_conf=0.6, tracking_conf=0.5):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    def extract(self, frame_bgr):
        """Process one BGR frame.

        Returns (features, raw_landmarks):
          features       : (63,) np.float32 vector, or None if no hand found
          raw_landmarks  : the MediaPipe landmark object (for drawing), or None
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return None, None

        hand = results.multi_hand_landmarks[0]
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark])  # (21,3)
        return normalise(pts), hand

    def extract_all(self, frame_bgr):
        """Process one BGR frame and return every detected hand.

        Returns a list (empty if no hand) of (features, raw_landmarks, side):
          features       : (63,) np.float32 vector
          raw_landmarks  : the MediaPipe landmark object (for drawing)
          side           : "Left" or "Right". MediaPipe assumes a mirrored
                           (selfie) image, which is what every script here
                           feeds it after cv2.flip, so this is the user's
                           real hand.
        Create the landmarker with max_num_hands=2 to get both hands.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return []

        hands = []
        for hand, handed in zip(results.multi_hand_landmarks,
                                results.multi_handedness):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark])
            hands.append((normalise(pts), hand,
                          handed.classification[0].label))
        return hands

    def draw(self, frame_bgr, raw_landmarks):
        """Draw the hand skeleton on the frame (in place)."""
        if raw_landmarks is not None:
            mp_draw.draw_landmarks(
                frame_bgr,
                raw_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

    @staticmethod
    def draw_label(frame_bgr, raw_landmarks, text, colour=(0, 255, 255),
                   min_y=60):
        """Write text just above a hand's bounding box (in place).

        min_y keeps the label below any status bar drawn at the top.
        """
        h, w = frame_bgr.shape[:2]
        x = min(lm.x for lm in raw_landmarks.landmark) * w
        y = min(lm.y for lm in raw_landmarks.landmark) * h - 10
        cv2.putText(frame_bgr, text, (int(max(x, 0)), int(max(y, min_y))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

    def close(self):
        self.hands.close()


def _demo():
    """Live preview of the landmark detector (Function 1 on its own)."""
    cap = cv2.VideoCapture(0)
    detector = HandLandmarker(max_num_hands=2)
    print("[hand_landmarks] Detecting up to 2 hands. Press 'q' to quit.")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)           # mirror for a natural view
        hands = detector.extract_all(frame)
        for _, raw, side in hands:
            detector.draw(frame, raw)
            detector.draw_label(frame, raw, side)
        sides = sorted(side for _, _, side in hands)
        status = (f"{len(hands)} HAND(S): {' + '.join(sides)}"
                  if hands else "no hand")
        cv2.putText(frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Function 1 - Hand landmarks", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _demo()
