# ootd_2stage.py
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

# --- paths ---
PERSON_MODEL = "yolov8n.pt"  # COCO person detector (class 0 = person)
FASHION_MODEL = r"runs\detect\train6\weights\best.pt"  # <-- set to your latest best.pt

# If for any reason names are missing from the weights, we fall back to these:
FALLBACK_NAMES = {
    0: "Celtic FC training kit",
    1: "Acne Studios jeans",
    2: "Timberland boots",
}

# Vertical placement gates (fraction of person-ROI height)
REGIONS = {
    "Celtic FC training kit": (0.00, 0.55),  # top / torso
    "Acne Studios jeans":     (0.45, 0.90),  # mid / legs
    "Timberland boots":       (0.80, 1.00),  # feet
}

MIN_AREA_FRAC = 0.025  # ignore tiny boxes (<1.5% of person area)
CONF_FASHION = 0.55    # fashion model confidence
SHOW_CONF = False

def clip(v, lo, hi): return max(lo, min(hi, v))

def main():
    # Load models
    person = YOLO(PERSON_MODEL)
    if not Path(FASHION_MODEL).exists():
        raise SystemExit(f"Fashion weights not found: {FASHION_MODEL}")
    fashion = YOLO(FASHION_MODEL)

    # Resolve class-name mapping, prefer names baked in the weights
    baked_names = getattr(getattr(fashion, "model", None), "names", None) or getattr(fashion, "names", None)
    if isinstance(baked_names, list):
        names_map = {i: n for i, n in enumerate(baked_names)}
    elif isinstance(baked_names, dict):
        names_map = {int(k): str(v) for k, v in baked_names.items()}
    else:
        names_map = FALLBACK_NAMES.copy()

    print("Using class names:", names_map)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("No webcam found")

    win = "OOTD (press q to quit)"
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        H, W = frame.shape[:2]

        # 1) Detect person(s), take the largest box
        r = person(frame, classes=[0], conf=0.5, iou=0.5, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        areas = (r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])
        i_max = int(np.argmax(areas))
        x1, y1, x2, y2 = map(int, r.boxes.xyxy[i_max].tolist())

        # pad a bit and clamp
        pad = int(0.05 * max(x2 - x1, y2 - y1))
        x1 = clip(x1 - pad, 0, W - 1); y1 = clip(y1 - pad, 0, H - 1)
        x2 = clip(x2 + pad, 0, W - 1); y2 = clip(y2 + pad, 0, H - 1)

        roi = frame[y1:y2, x1:x2].copy()
        hR, wR = roi.shape[:2]
        person_area = float(hR * wR)

        # 2) Fashion detection within the person ROI
        fr = fashion(roi, conf=CONF_FASHION, iou=0.5, verbose=False)[0]
        if fr.boxes is not None and len(fr.boxes) > 0:
            xs = fr.boxes.xyxy.cpu().numpy()
            clses = fr.boxes.cls.cpu().numpy().astype(int)
            confs = fr.boxes.conf.cpu().numpy()

            for (x1r, y1r, x2r, y2r), cls, cf in zip(xs, clses, confs):
                bw, bh = x2r - x1r, y2r - y1r
                area_frac = (bw * bh) / person_area
                if area_frac < MIN_AREA_FRAC:
                    continue

                name = names_map.get(int(cls), str(int(cls)))
                ymid_frac = ((y1r + y2r) * 0.5) / hR
                (ylo, yhi) = REGIONS.get(name, (0.0, 1.0))
                if not (ylo <= ymid_frac <= yhi):
                    continue

                # Transform ROI coords back to full frame
                xa, ya, xb, yb = int(x1 + x1r), int(y1 + y1r), int(x1 + x2r), int(y1 + y2r)
                label = name if not SHOW_CONF else f"{name} {cf:.2f}"

                # Draw
                color = (0, 255, 255)
                cv2.rectangle(frame, (xa, ya), (xb, yb), color, 3)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                y_text = max(ya - 8, th + 8)
                cv2.rectangle(frame, (xa, y_text - th - 6), (xa + tw + 6, y_text), color, -1)
                cv2.putText(frame, label, (xa + 3, y_text - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        # optional: show person box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 60), 2)

        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
