"""
Function 3 — Train the gesture classifier.

Reads data/gestures.csv, trains a Multi-Layer Perceptron (a small neural
network), prints accuracy + a confusion matrix, and saves the model and the
label list to models/.

Usage:
    python src/train.py
    python src/train.py --test-size 0.2 --hidden 128 64

Output:
    models/gesture_model.pkl   (the trained MLP + the scaler + labels)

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
    print(confusion_matrix(y_test, y_pred, labels=labels))

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "scaler": scaler, "labels": labels}, f)
    print(f"\n[train] saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
