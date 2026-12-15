# Report outline — 2500 words (mapped to P1–P5)

Write this yourselves, in your own words (plagiarism-checked). This is the
skeleton + a suggested word budget so the weighting matches the rubric.
Put the GitHub link at the top or in Implementation.

---

## P1 — Introduction  [10 pts · ~300 words]
- **Overview:** what the system is (real-time hand gesture recognition from a
  webcam) and the context (human–computer interaction, touchless control).
- **Problem statement:** why gesture control matters (accessibility, hygienic/
  touchless interfaces, AR/VR, controlling devices without a mouse/keyboard).
- **Scope & objectives:** 3–5 static gestures, real-time on CPU, gesture→action.
- **Proposed solution (1–2 sentences):** MediaPipe landmarks + MLP classifier.

## P2 — Related work  [20 pts · ~500 words]
Review **at least two** existing approaches and compare them. Candidates:
- Classic computer vision: skin-colour segmentation + contour/convexity defects.
- CNN on raw hand images (e.g. training on a static-gesture image dataset).
- Landmark-based approaches (MediaPipe / OpenPose) + a lightweight classifier.
- Commercial: Leap Motion, device-maker gesture controls.
For each: what it does, its strengths, its limitation (lighting, cost, data
needs, latency). End by stating the gap your approach fills (cheap, fast,
no GPU, small dataset).

## P3 — Methodology  [30 pts · ~700 words] — biggest written section
- **Pipeline diagram:** Camera → MediaPipe Hands (21 landmarks) → normalise
  (wrist-relative + scale) → MLP classifier → temporal smoothing → action.
  *(Draw this; P3's top band requires diagrams.)*
- **Feature design:** why landmarks over raw pixels (invariance, tiny model,
  robust to background); the 63-dim vector; the normalisation step and why.
- **Model:** MLP architecture (input 63 → hidden 128 → 64 → softmax over N
  classes), activation, optimiser, train/test split, why an MLP is enough.
- **Stabilisation:** majority vote over a frame window, confidence threshold,
  fire-once-on-transition logic.

## P4 — Implementation & results  [30 pts · ~500 words] — show all 5 functions
- **The five functions** (one short paragraph + screenshot each):
  1. Landmark detection, 2. Data collection, 3. Training,
  4. Real-time recognition, 5. Gesture→action application.
- **Dataset:** gestures chosen, #samples per class, who collected what.
- **Results (REAL numbers — run `train.py`):** test accuracy, the confusion
  matrix, per-class precision/recall. Screenshot of the live demo.
- GitHub link + how to run.

## P5 — Evaluation & conclusion  [10 pts · ~500 words]
- **Evaluation:** where it works vs fails (lighting, fast motion, similar
  gestures that get confused — read it off your confusion matrix), latency/FPS.
- **Limitations & future work:** background class, dynamic gestures, more data.
- **Conclusion:** restate the objectives and whether they were met.

---

### Figures checklist (P3/P4 need them)
- [ ] Pipeline/architecture diagram (P3)
- [ ] Screenshot per function (P4, ×5)
- [ ] Confusion matrix figure (P4/P5)
- [ ] Accuracy/results table (P4)
