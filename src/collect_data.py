"""
Function 2 — Dataset collection.

Record samples for one gesture label and append them to data/gestures.csv.
Each row = 63 landmark features + the label.

Usage:
    python src/collect_data.py --label fist   --samples 200
    python src/collect_data.py --label palm   --samples 200
    python src/collect_data.py --label peace  --samples 200
    python src/collect_data.py --label thumbs_up --samples 200

Both hands are detected and drawn (labelled Left / Right). By default every
visible hand is saved, one row per hand, so showing both hands records two
samples per frame. Use --hand to save only one of them:
    python src/collect_data.py --label fist --samples 200 --hand Right

Controls while the window is open:
    SPACE  start / pause recording
    q      quit

Tip: collect ~200 samples per gesture, moving your hand slightly
(angle, distance) so the model sees variety. Aim for 3-5 gesture classes.
"""
import argparse
import csv
import os
import cv2

from hand_landmarks import HandLandmarker, FEATURE_DIM

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_PATH = os.path.join(DATA_DIR, "gestures.csv")


def ensure_csv():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        header = [f"f{i}" for i in range(FEATURE_DIM)] + ["label"]
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerow(header)


def count_label(label):
    if not os.path.exists(CSV_PATH):
        return 0
    with open(CSV_PATH) as f:
        return sum(1 for row in csv.reader(f) if row and row[-1] == label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="gesture name, e.g. fist")
    ap.add_argument("--samples", type=int, default=200,
                    help="how many samples (one hand = one sample) to record")
    ap.add_argument("--hand", choices=["both", "Left", "Right"],
                    default="both",
                    help="which hand(s) to save; both are always shown")
    args = ap.parse_args()

    ensure_csv()
    detector = HandLandmarker(max_num_hands=2)
    cap = cv2.VideoCapture(0)
    recording = False
    saved = 0
    already = count_label(args.label)

    print(f"[collect] label='{args.label}', target={args.samples} "
          f"(already have {already}), saving hand: {args.hand}. "
          "SPACE=start/pause, q=quit.")

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        while cap.isOpened() and saved < args.samples:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            for features, raw, side in detector.extract_all(frame):
                detector.draw(frame, raw)
                wanted = args.hand in ("both", side)
                if recording and wanted and saved < args.samples:
                    writer.writerow(list(features) + [args.label])
                    saved += 1
                tag = "REC" if recording and wanted else (
                    "ready" if wanted else "skip")
                detector.draw_label(frame, raw, f"{side} [{tag}]",
                                    colour=(0, 0, 255) if tag == "REC"
                                    else (0, 255, 255), min_y=95)

            colour = (0, 0, 255) if recording else (200, 200, 200)
            cv2.putText(frame, f"{args.label}: {saved}/{args.samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
            cv2.putText(frame, "REC" if recording else "paused",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            cv2.imshow("Function 2 - Collect data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print(f"[collect] done. Saved {saved} new samples to {CSV_PATH}")


if __name__ == "__main__":
    main()
