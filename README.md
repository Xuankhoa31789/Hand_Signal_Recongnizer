# Hand Signal Recognizer

Real-time hand gesture recognition from a webcam. MediaPipe extracts 21 hand
landmarks per frame; a small neural-network classifier (MLP) maps the
landmarks to a gesture; an application layer turns stable gestures into
commands.

IT159 Artificial Intelligence — Project (Topic 3: Hand gesture recognition model).

## Pipeline / the 5 functions

| # | File | What it does |
|---|------|--------------|
| 1 | `src/hand_landmarks.py` | Detect a hand, extract + normalise 21 landmarks (63 features) |
| 2 | `src/collect_data.py`   | Record samples per gesture into `data/gestures.csv` |
| 3 | `src/train.py`          | Train the MLP classifier, report accuracy, save the model |
| 4 | `src/recognize.py`      | Real-time recognition with live confidence overlay |
| 5 | `src/app.py`            | Stabilised gesture -> action (the "intelligent system" demo) |

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10–3.12 is recommended (MediaPipe wheels). A normal laptop webcam is
enough; no GPU needed.

## Run (in order)

```bash
# 1. See the raw detector
python src/hand_landmarks.py

# 2. Collect ~200 samples for each gesture (3-5 gestures)
python src/collect_data.py --label palm      --samples 200
python src/collect_data.py --label fist      --samples 200
python src/collect_data.py --label peace     --samples 200
python src/collect_data.py --label thumbs_up --samples 200

# 3. Train
python src/train.py

# 4. Real-time recognition
python src/recognize.py

# 5. Gesture -> action demo
python src/app.py
```

## Notes

- `data/` and `models/` are git-ignored except for a `.gitkeep`, so the repo
  stays small. Each teammate collects their own samples (this also makes the
  dataset more diverse and improves the Evaluation section).
- Project documents, the report outline and the slides outline live in
  `docs/`. See `CLAUDE.md` for how to continue this project with Claude Code.
