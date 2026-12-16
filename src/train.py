"""
Function 3 — Train the gesture classifier.

Reads data/gestures.csv, trains a Multi-Layer Perceptron (a small neural
network), prints accuracy + a confusion matrix, and saves the model and the
label list to models/.

Usage:
    python src/train.py
    python src/train.py --test-size 0.2 --hidden 128 64

Output:
    models/gesture_model.pkl       (the trained MLP + the scaler + labels)
    results/confusion_matrix.png   (figure for the report / slides;
                                    skip with --no-plot)

NOTE on the stack: this baseline uses scikit-learn's MLPClassifier so it
trains in seconds on a CPU with no GPU. The topic brief also lists
TensorFlow / PyTorch — see docs/report_outline.md for how to describe this
as a neural-network classifier, and CLAUDE.md for a drop-in Keras version
if you want to report a deep-learning framework explicitly.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "gesture_model.pkl")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CM_PNG_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")

# Figure colours: one-hue sequential ramp (light -> dark blue) + chart inks.
_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
         "#2370cd", "#1757ac", "#0e3d7e"]
_SURFACE, _EMPTY = "#ffffff", "#f3f3f3"
_INK, _INK_2 = "#191919", "#666666"


def save_confusion_png(cm, labels, acc, path):
    """Save the confusion matrix as a PNG figure (for the report / slides).

    Rows = true gesture, columns = predicted. Every cell shows its count;
    the shade is the share of that true gesture landing in the cell, so a
    single error is visible next to a full diagonal. Empty cells are grey.
    Recall per gesture is listed on the right.
    """
    import matplotlib
    matplotlib.use("Agg")                 # file output only, no window
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cm = np.asarray(cm)
    n = len(labels)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("seq_blue", _RAMP)

    cell_in = 1.25                         # wide enough for "thumbs_down"
    fig, ax = plt.subplots(figsize=(cell_in * n + 2.4, cell_in * n + 1.4),
                           dpi=200)
    fig.patch.set_facecolor(_SURFACE)
    for i in range(n):
        for j in range(n):
            count = int(cm[i, j])
            face = cmap(share[i, j]) if count else _EMPTY
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face,
                                   edgecolor=_SURFACE, linewidth=2.5))
            if count == 0:
                colour, weight = _INK_2, "normal"
            elif share[i, j] >= 0.55:
                colour, weight = _SURFACE, "bold"     # on a dark cell
            else:
                colour, weight = _INK, "bold"         # an error: stands out
            ax.text(j + 0.5, i + 0.5, str(count), ha="center", va="center",
                    fontsize=12, color=colour, fontweight=weight)
        ax.text(n + 0.15, i + 0.5, f"{share[i, i]:.1%}", ha="left",
                va="center", fontsize=10, color=_INK_2)
    ax.text(n + 0.15, -0.15, "Recall", ha="left", va="bottom",
            fontsize=10, color=_INK_2)

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)                      # first label on top
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_xticklabels(labels, fontsize=10, color=_INK)
    ax.set_yticklabels(labels, fontsize=10, color=_INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Predicted gesture", fontsize=10, color=_INK_2, labelpad=8)
    ax.set_ylabel("True gesture", fontsize=10, color=_INK_2, labelpad=8)
    ax.set_title(f"Confusion matrix: {int(cm.sum())} test samples, "
                 f"accuracy {acc:.1%}", loc="left", fontsize=12,
                 color=_INK, pad=22)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)


def load_data():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"No dataset at {DATA_PATH}. Run collect_data.py first.")
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["label"]).values.astype("float32")
    y = df["label"].values
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64],
                    help="hidden layer sizes, e.g. --hidden 128 64")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-plot", action="store_true",
                    help="don't save results/confusion_matrix.png")
    args = ap.parse_args()

    X, y = load_data()
    labels = sorted(np.unique(y).tolist())
    print(f"[train] {len(X)} samples, {len(labels)} classes: {labels}")
    if len(labels) < 2:
        raise SystemExit("Need at least 2 gesture classes. Collect more data.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = MLPClassifier(
        hidden_layer_sizes=tuple(args.hidden),
        activation="relu",
        max_iter=500,
        random_state=args.seed,
    )
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[train] test accuracy = {acc:.3f}\n")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (rows=true, cols=pred):")
    print("labels:", labels)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print(cm)
    if not args.no_plot:
        save_confusion_png(cm, labels, acc, CM_PNG_PATH)
        print(f"[train] figure -> {CM_PNG_PATH}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "scaler": scaler, "labels": labels}, f)
    print(f"\n[train] saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
