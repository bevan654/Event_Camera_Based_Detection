# Slide through the paired test set: real camera frame on the left, events on the right, crack boxes in yellow.
# Space plays the recording live around the current moment: frames on the left, a sliding event window on the right.
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

from eval_old_model import OLD_MODEL, clahe
from make_event_images import load_events, make_image

KEYS_NEXT, KEYS_PREV = {ord("d"), 65363, 16777236}, {ord("a"), 65361, 16777234}  # d / right arrow, a / left arrow (GTK and Qt codes)
STEP_US = 33_000  # playback advances ~30 steps per second of recording


def boxes_from_lines(lines):
    # YOLO "0 cx cy w h" lines -> list of (cx, cy, w, h) scaled 0-1
    return [tuple(map(float, l.split()[1:])) for l in lines if l.strip()]


def predict(model, img, conf):
    # run a model on one image, return boxes as (x1, y1, x2, y2, confidence) scaled 0-1
    if model is None:
        return []
    r = model.predict(img, imgsz=640, conf=conf, iou=0.4, verbose=False)[0].boxes
    return [(*b, c) for b, c in zip(r.xyxyn.tolist(), r.conf.tolist())]


def draw(img, boxes, scale, preds=()):
    # yellow = labelled crack, green = model prediction with confidence
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 255, 255), 2)
    for x1, y1, x2, y2, c in preds:
        cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 255, 0), 2)
        cv2.putText(img, f"{c:.2f}", (int(x1 * w) + 3, max(int(y1 * h) - 5, 12)), 0, 0.5, (0, 255, 0), 2)
    return img


def show(left, right, left_title, right_title, bottom):
    view = np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right])
    cv2.putText(view, left_title, (10, 30), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(view, right_title, (left.shape[1] + 16, 30), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(view, bottom, (10, view.shape[0] - 12), 0, 0.5, (255, 255, 255), 1)
    cv2.imshow("pairs", view)


def load_recording(seq_dir):
    # everything needed to play one recording: events, frames and crack labels (COCO px -> YOLO 0-1)
    t, x, y, p = load_events(seq_dir / f"{seq_dir.name}_events.h5")
    with h5py.File(seq_dir / f"{seq_dir.name}_frames.h5") as h:
        frames, ft = h["frames"][:], h["frame_timestamp"][:].astype(np.int64)
    lab = np.load(seq_dir / f"{seq_dir.name}_label.npy")
    lab = lab[lab[:, 1] == 0]
    return t, x, y, p, frames, ft, lab


def label_boxes(lab, t_now, max_gap_us=50_000):
    # crack boxes from the label time closest to t_now (none if no label nearby)
    if len(lab) == 0 or np.abs(lab[:, 0] - t_now).min() > max_gap_us:
        return []
    rows = lab[lab[:, 0] == lab[np.argmin(np.abs(lab[:, 0] - t_now)), 0]]
    return [((x + w / 2) / 346, (y + h / 2) / 260, w / 346, h / 260) for x, y, w, h in rows[:, 2:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_lowlight", choices=["test_day", "test_lowlight"])
    ap.add_argument("--data", default="data/paired")
    ap.add_argument("--samples", default="data/processed_40/samples.csv")
    ap.add_argument("--raw", default="data/evCIVIL_Field_dataset")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=0.5)  # playback speed (1 = real time)
    ap.add_argument("--play", action="store_true")  # start playing live events right away
    ap.add_argument("--detect", action="store_true")  # run both crack models: old model on the frame, event model on the events
    ap.add_argument("--event-weights", default="best.pt")
    ap.add_argument("--old-weights", default=OLD_MODEL)
    ap.add_argument("--conf", type=float, default=0.2)
    args = ap.parse_args()
    root = Path(args.data)
    samples = pd.read_csv(args.samples).set_index("image")
    names = sorted(f.name for f in (root / "frames" / "images" / args.split).glob("*.png"))
    i, use_clahe, playing, rec, rec_dir = 0, args.detect, False, None, None  # CLAHE starts on with --detect (old model expects it)
    detect_on, old_model, event_model = args.detect, None, None
    if args.detect:
        from ultralytics import YOLO
        old_model, event_model = YOLO(args.old_weights), YOLO(args.event_weights)
    key = ord(" ") if args.play else None  # --play acts like pressing space on the first pair
    print("d / right: next   a / left: back   space: play/pause live events   c: CLAHE on/off   p: detection on/off   q / Esc: quit")
    while True:
        n, stem = names[i], names[i][:-4]
        if key == ord(" "):
            playing = not playing
            if playing:
                seq_dir = Path(args.raw) / samples.loc[stem, "sequence"]
                if seq_dir != rec_dir:
                    rec, rec_dir = load_recording(seq_dir), seq_dir
                t_now = int(samples.loc[stem, "timestamp_us"]) - 1_000_000  # start 1 s before the labelled moment
                t_now = max(t_now, int(rec[0][0]) + 30_000)
        prep = lambda g: cv2.cvtColor(clahe(g) if use_clahe else g, cv2.COLOR_GRAY2BGR)
        frame_name = "Frame + CLAHE" if use_clahe else "Frame"
        titles = (f"Old model on: {frame_name}", "Event model on: Events") if detect_on else (frame_name, "Events")
        legend = "   yellow = labelled crack, green = detected crack" if detect_on else "   yellow = labelled crack"
        where = f"{i + 1}/{len(names)}  {stem.split('__', 1)[1]}"
        if not playing:
            frame = cv2.imread(str(root / "frames" / "images" / args.split / n), cv2.IMREAD_GRAYSCALE)
            events = cv2.imread(str(root / "events" / "images" / args.split / n))
            fb = boxes_from_lines((root / "frames" / "labels" / args.split / f"{stem}.txt").read_text().splitlines())
            eb = boxes_from_lines((root / "events" / "labels" / args.split / f"{stem}.txt").read_text().splitlines())
            left = prep(frame)
            show(draw(left, fb, args.scale, predict(old_model if detect_on else None, left, args.conf)), draw(events, eb, args.scale, predict(event_model if detect_on else None, events, args.conf)),
                 *titles, where + "   (still)" + legend)
            key = cv2.waitKeyEx(0)
        else:
            t, x, y, p, frames, ft, lab = rec
            win_us = 30_000 if samples.loc[stem, "light"] == "night" else 15_000
            s, e = np.searchsorted(t, [t_now - win_us, t_now])
            events = make_image(x[s:e], y[s:e], p[s:e])[..., ::-1] if e > s else np.zeros((260, 346, 3), np.uint8)
            frame = frames[np.searchsorted(ft, t_now, side="right") - 1] if t_now >= ft[0] else frames[0]  # latest frame so far
            boxes = label_boxes(lab, t_now)
            left = prep(frame)
            show(draw(left, boxes, args.scale, predict(old_model if detect_on else None, left, args.conf)), draw(events, boxes, args.scale, predict(event_model if detect_on else None, events, args.conf)), *titles,
                 f"{where}   LIVE t={t_now / 1e6:.3f}s  {win_us // 1000} ms window  x{args.speed}" + legend)
            key = cv2.waitKeyEx(max(1, int(STEP_US / 1000 / args.speed)))
            t_now += STEP_US
            if t_now > t[-1]:
                t_now = t[0] + win_us  # loop the recording
        if key in (ord("q"), 27) or cv2.getWindowProperty("pairs", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in KEYS_NEXT or key in KEYS_PREV:
            i = (i + (1 if key in KEYS_NEXT else -1)) % len(names)
            playing = False
        elif key == ord("c"):
            use_clahe = not use_clahe
        elif key == ord("p") and args.detect:
            detect_on = not detect_on
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
