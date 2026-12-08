"""Real-time webcam traffic sign recognition client (Bonus Part 1).

Captures frames from the webcam at full FPS, applies the shared OpenCV CLAHE
preprocessing on a center ROI, and sends frames to the FastAPI `/predict`
endpoint in a background thread so the camera feed stays smooth.
"""
import argparse
import threading
import time
import cv2
import requests


def apply_clahe_bgr(img_bgr):
    """Apply CLAHE in LAB color space to match the training preprocessing."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


def main():
    parser = argparse.ArgumentParser(description="Real-time GTSRB webcam client")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict", help="FastAPI predict endpoint")
    parser.add_argument("--model", default="mobilenetv2", help="Model name parameter")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    state = {"lines": ["Starting..."], "busy": False, "last_fail": 0.0}
    lock = threading.Lock()

    def infer_async(roi_bgr):
        try:
            roi_clahe = apply_clahe_bgr(roi_bgr)
            _, encoded = cv2.imencode(".jpg", roi_clahe)
            t0 = time.time()
            resp = requests.post(
                args.url,
                params={"model_name": args.model},
                files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                timeout=0.5,
            )
            latency_ms = (time.time() - t0) * 1000
            if resp.ok:
                preds = resp.json().get("predictions", [])[:3]
                lines = [f"{p['class']}: {p['confidence']*100:.1f}%" for p in preds]
                lines.append(f"Latency: {latency_ms:.0f} ms")
            else:
                lines = [f"API Error: {resp.status_code}"]
        except requests.RequestException:
            lines = ["API offline (start api/app.py)"]
            with lock:
                state["last_fail"] = time.time()
        with lock:
            state["lines"] = lines
            state["busy"] = False

    print(f"Streaming from camera {args.camera} -> {args.url} (press 'q' to quit)")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        size = min(h, w) // 2
        x1, y1 = (w - size) // 2, (h - size) // 2
        x2, y2 = x1 + size, y1 + size

        with lock:
            can_send = not state["busy"] and (time.time() - state["last_fail"] > 1.0)
            overlay_lines = list(state["lines"])
            if can_send:
                state["busy"] = True

        if can_send:
            roi = frame[y1:y2, x1:x2].copy()
            threading.Thread(target=infer_async, args=(roi,), daemon=True).start()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (15, 118, 110), 2)
        for i, line in enumerate(overlay_lines):
            cv2.putText(frame, line, (15, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.imshow("GTSRB Real-Time Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
