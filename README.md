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

Python **3.10–3.12** is required (MediaPipe wheels). A normal laptop webcam is
enough; no GPU needed.

**Windows (PowerShell)** — no activation needed, so this works even when
PowerShell blocks scripts ("running scripts is disabled on this system"):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick demo (trained model included)

A trained model (`models/gesture_model.pkl`) and the team's dataset
(`data/gestures.csv`: fist, palm, peace, thumbs_up, thumbs_down) are in the
repo, so the
demo runs straight after setup:

```powershell
.venv\Scripts\python.exe src/recognize.py --train-hand both   # recognition, both hands
.venv\Scripts\python.exe src/app.py                           # gesture -> action, both hands
```

On macOS/Linux (venv activated) use `python` instead of
`.venv\Scripts\python.exe`. Press `q` to close any window.

## Run the full pipeline (in order)

```powershell
# 1. See the raw detector (shows both hands, labelled Left / Right)
.venv\Scripts\python.exe src/hand_landmarks.py

# 2. Collect ~200 samples for each gesture (SPACE = start/pause, q = quit).
#    Appends to data/gestures.csv. Both hands are saved by default;
#    add --hand Left or --hand Right to save only one.
.venv\Scripts\python.exe src/collect_data.py --label palm      --samples 200
.venv\Scripts\python.exe src/collect_data.py --label fist      --samples 200
.venv\Scripts\python.exe src/collect_data.py --label peace     --samples 200
.venv\Scripts\python.exe src/collect_data.py --label thumbs_up --samples 200
.venv\Scripts\python.exe src/collect_data.py --label thumbs_down --samples 200

# 3. Train (prints accuracy + confusion matrix, saves the model)
.venv\Scripts\python.exe src/train.py

# 4. Real-time recognition (up to two hands)
.venv\Scripts\python.exe src/recognize.py --train-hand both

# 5. Gesture -> action demo (each hand fires its own actions)
.venv\Scripts\python.exe src/app.py
```

### Recognition options (`recognize.py` and `app.py`)

| Option | Meaning |
|---|---|
| `--train-hand both` | training data has both hands (default way of collecting) |
| `--train-hand Right` / `Left` | data recorded with one hand only; the other hand is mirrored to match |
| `--train-hand auto` | unknown: try each hand as seen and mirrored, keep the more confident |
| `--hands 1` | recognise a single hand only |
| `--threshold 0.7` | hide predictions below this confidence |

## Notes

- The included dataset and model let the demo run without recording data.
  Teammates can add their own samples with `collect_data.py` (this makes the
  dataset more diverse) and re-run `train.py`.
- Project documents, the report outline and the slides outline live in
  `docs/`. See `CLAUDE.md` for how to continue this project with Claude Code.
