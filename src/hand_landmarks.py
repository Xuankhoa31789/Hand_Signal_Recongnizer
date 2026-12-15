"""
Function 1 — Hand detection & landmark extraction.

Wraps MediaPipe Hands. Given a camera frame it:
  - detects one hand,
  - returns the 21 landmarks as a normalised 63-dim feature vector
    (translation- and scale-invariant, so the classifier generalises
     across hand position/size),
  - optionally draws the skeleton on the frame.

Run this file directly to see the live landmark overlay (no model needed):
    python src/hand_landmarks.py
"""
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

    def close(self):
        self.hands.close()


def _demo():
    """Live preview of the landmark detector (Function 1 on its own)."""
    cap = cv2.VideoCapture(0)
    detector = HandLandmarker()
    print("[hand_landmarks] Press 'q' to quit.")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)           # mirror for a natural view
        features, raw = detector.extract(frame)
        detector.draw(frame, raw)
        status = "HAND DETECTED" if features is not None else "no hand"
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
