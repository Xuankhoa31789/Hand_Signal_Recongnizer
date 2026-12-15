# CLAUDE.md — project context for Claude Code

> This file is read automatically by Claude Code when you open this folder.
> It tells Claude what the project is, where the documents are, and how to help.

## How to feed documents to Claude Code

All course documents live in **`docs/`**. Claude Code can read any file there
(PDF, Markdown, images, etc.) with its Read tool.

- To add a new document: **drop the file into `docs/`**, then tell Claude
  e.g. *"read docs/<filename> and update the report outline"*.
- To point Claude at everything at once: *"read everything in docs/"*.
- The original assessment brief is `docs/Assessment_26_27_AIProject.pdf`;
  a plain-text summary is `docs/assessment.md` (faster to read).

You do **not** need to paste document contents into the chat — just put the
file in `docs/` and name it.

## What this project is

- **Course:** IT159 Artificial Intelligence — Project (group, 30% of the module).
- **Topic (3):** Hand gesture recognition model.
- **Goal:** a webcam system that recognises hand gestures in real time and
  turns them into commands.
- **Stack:** Python, MediaPipe (hand landmarks), scikit-learn MLP classifier,
  OpenCV. CPU-only, no GPU needed.

## Deliverables & deadlines (see docs/assessment.md for detail)

1. Working demo program + **GitHub** link.
2. **2500-word report** (structure in `docs/report_outline.md`).
3. **15-min presentation** + slides, zipped (outline in `docs/slides_outline.md`).
- **Submit before 23:00, 18 Dec 2026** (no late window).
- **Presentation: 21 Dec 2026, Lab A1.604.**
- Pass mark 50%. Plagiarism-checked — the report must be written by the team.

## Code layout — the 5 functions

- `src/hand_landmarks.py` — detect hand, extract/normalise 63-dim feature vector.
- `src/collect_data.py` — record gesture samples to `data/gestures.csv`.
- `src/train.py` — train MLP, report accuracy + confusion matrix, save model.
- `src/recognize.py` — real-time recognition overlay.
- `src/app.py` — stabilised gesture -> action application layer.

## Conventions for Claude when editing this repo

- Keep it runnable and dependency-light; don't add heavy frameworks unless asked.
- The academic report is written by the team — Claude may draft **outlines,
  structure, and explanations of the code/method**, but must not fabricate
  experimental results (accuracy numbers, confusion matrices). Those come from
  actually running `train.py` on the team's own collected data.
- scikit-learn's `MLPClassifier` is a multi-layer-perceptron neural network;
  describe it that way in the report. If the team wants to report a deep-
  learning framework explicitly (TensorFlow/PyTorch, as the brief lists),
  swap the classifier in `train.py` for a small Keras model:

  ```python
  # Keras alternative for train.py (optional)
  import tensorflow as tf
  model = tf.keras.Sequential([
      tf.keras.layers.Input(shape=(63,)),
      tf.keras.layers.Dense(128, activation="relu"),
      tf.keras.layers.Dense(64, activation="relu"),
      tf.keras.layers.Dense(n_classes, activation="softmax"),
  ])
  model.compile(optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
  ```

## Suggested next steps

1. Create the GitHub repo and push this scaffold.
2. Each member collects samples for the shared gesture set (improves diversity).
3. Run `train.py`, record the real accuracy/confusion matrix for the report.
4. Fill `docs/report_outline.md` section by section with the team's own words.
5. Build slides from `docs/slides_outline.md`; record a backup demo video.
