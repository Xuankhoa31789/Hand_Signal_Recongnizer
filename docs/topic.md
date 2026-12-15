# Topic 3 — Hand gesture recognition model

From the course topic list (Topics.xlsx):

- **Number:** 3
- **Topic:** Hand gesture recognition model
- **Team members:** 2–3
- **Background requirements:**
  - Programming Language: Python, PyTorch, TensorFlow
  - Data analysis
  - Object Detection
  - Image Recognition
  - Skeleton Recognition

## How this project meets the requirements

- **Python** — the whole project.
- **Skeleton Recognition** — MediaPipe Hands returns the 21-point hand
  skeleton; we use the landmark coordinates as features.
- **Object Detection / Image Recognition** — MediaPipe locates the hand in the
  frame; the classifier recognises which gesture it is.
- **Data analysis** — we collect our own landmark dataset, split train/test,
  report accuracy and a confusion matrix.
- **PyTorch/TensorFlow (optional)** — the baseline classifier is a scikit-learn
  MLP (a neural network); `CLAUDE.md` has a drop-in Keras/TensorFlow version if
  the team wants to report a deep-learning framework explicitly.

## Scope (keep it achievable before 18 Dec)

- Recognise **3–5 static gestures** (e.g. palm, fist, peace, thumbs-up, ok).
- Real-time from a laptop webcam, CPU only.
- An application layer that maps stable gestures to commands (demo value).

## Possible extensions (only if time allows)

- Add a "no gesture / background" class to reduce false fires.
- Dynamic gestures (swipe) via a short landmark sequence + a small RNN.
- On-screen media/slide control as the concrete application.
