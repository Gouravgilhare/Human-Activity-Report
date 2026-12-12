from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Lock, Thread
import logging
import re
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse


# --------------------------------------------------
# Logging and File Paths
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("har_api")

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "processed" / "pose_dataset.csv"
CLASSIFIER_PATH = ROOT / "models" / "activity_classifier.joblib"
POSE_MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"
METRICS_PATH = ROOT / "reports" / "metrics.txt"

# Photoshop Dark Mode accent (#378ef0) converted to OpenCV BGR format
ACCENT_BGR = (240, 142, 55)
WARNING_BGR = (41, 139, 227)
ERROR_BGR = (70, 70, 235)
HUD_BG_BGR = (30, 30, 30)

# MediaPipe upper/lower-body connections for clearer skeleton visualization
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Shoulders & arms
    (11, 23), (12, 24), (23, 24),                      # Torso
    (23, 25), (25, 27), (24, 26), (26, 28),            # Legs
]


# --------------------------------------------------
# Model & Landmarker Initialization (with Safety Checks)
# --------------------------------------------------

def load_classifier(model_path: Path):
    """Safely load the trained scikit-learn classifier from disk."""
    if not model_path.exists():
        logger.warning("Classifier file not found at %s", model_path)
        return None
    try:
        saved = joblib.load(model_path)
        model = saved.get("model") if isinstance(saved, dict) else saved
        if model is None or not hasattr(model, "predict_proba"):
            logger.error("Loaded object at %s does not support predict_proba.", model_path)
            return None
        logger.info("Activity classifier loaded successfully.")
        return model
    except Exception as exc:
        logger.exception("Failed to load classifier: %s", exc)
        return None


def load_pose_landmarker(task_path: Path):
    """Safely initialize the MediaPipe PoseLandmarker in VIDEO mode."""
    if not task_path.exists():
        logger.warning("Pose landmarker model not found at %s", task_path)
        return None
    try:
        base_options = mp.tasks.BaseOptions(model_asset_path=str(task_path))
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        logger.info("MediaPipe PoseLandmarker initialized successfully.")
        return landmarker
    except Exception as exc:
        logger.exception("Failed to initialize PoseLandmarker: %s", exc)
        return None


classifier = load_classifier(CLASSIFIER_PATH)
pose_landmarker = load_pose_landmarker(POSE_MODEL_PATH)


# --------------------------------------------------
# Thread-Safe Shared State
# --------------------------------------------------

state_lock = Lock()
stop_event = Event()
camera_thread: Thread | None = None
camera_running = False

latest_frame: np.ndarray | None = None
latest_prediction = {
    "activity": "Waiting",
    "confidence": 0.0,
    "timestamp": None,
}
prediction_history: deque[dict] = deque(maxlen=200)
frame_timestamp_ms = 0


# --------------------------------------------------
# FastAPI Application & Lifespan Cleanup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure camera threads and MediaPipe resources close cleanly on server exit."""
    yield
    logger.info("Shutting down HAR API—releasing camera and MediaPipe resources...")
    stop_event.set()
    if camera_thread is not None and camera_thread.is_alive():
        camera_thread.join(timeout=2.0)
    if pose_landmarker is not None:
        pose_landmarker.close()


app = FastAPI(title="Human Activity Recognition API", lifespan=lifespan)

# Allow all local/LAN origins; credentials must be False when allow_origins=["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Helper Functions: Drawing & Video Opening
# --------------------------------------------------

def open_webcam(index: int = 0) -> cv2.VideoCapture | None:
    """Attempt to open the webcam using DirectShow first on Windows, then fallback."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened():
        return cap
    cap.release()

    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return cap
    cap.release()
    return None


def draw_pose_overlay(frame: np.ndarray, landmarks) -> None:
    """Draw skeleton lines and visible pose keypoints onto the frame."""
    height, width = frame.shape[:2]
    coords: dict[int, tuple[int, int]] = {}

    for idx, landmark in enumerate(landmarks):
        if getattr(landmark, "visibility", 0.0) < 0.35:
            continue
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        if 0 <= x < width and 0 <= y < height:
            coords[idx] = (x, y)

    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in coords and end_idx in coords:
            cv2.line(frame, coords[start_idx], coords[end_idx], ACCENT_BGR, 2, cv2.LINE_AA)

    for pt in coords.values():
        cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 3, ACCENT_BGR, -1, cv2.LINE_AA)


def draw_hud_badge(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
    """Render a high-contrast dark badge at the top-left of the video stream."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)

    cv2.rectangle(frame, (14, 14), (28 + text_w, 32 + text_h), HUD_BG_BGR, -1)
    cv2.rectangle(frame, (14, 14), (28 + text_w, 32 + text_h), color, 1)
    cv2.putText(frame, text, (21, 23 + text_h), font, scale, color, thickness, cv2.LINE_AA)


# --------------------------------------------------
# Background Webcam & Inference Worker
# --------------------------------------------------

def camera_worker() -> None:
    """Capture webcam frames, extract 33 pose landmarks, and classify activity."""
    global camera_running, latest_frame, frame_timestamp_ms

    smoother_window: deque[np.ndarray] = deque(maxlen=9)
    last_logged_activity: str | None = None
    last_logged_time = 0.0

    cap = open_webcam(0)
    if cap is None:
        logger.error("Could not open webcam device 0.")
        with state_lock:
            camera_running = False
            latest_prediction.update({
                "activity": "Camera unavailable",
                "confidence": 0.0,
                "timestamp": time.time(),
            })
        return

    try:
        while not stop_event.is_set():
            success, frame = cap.read()
            if not success or frame is None:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()

            if pose_landmarker is not None and classifier is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # MediaPipe VIDEO mode requires strictly monotonically increasing timestamps
                now_ms = int(time.monotonic() * 1000)
                frame_timestamp_ms = max(frame_timestamp_ms + 1, now_ms)

                result = pose_landmarker.detect_for_video(mp_image, frame_timestamp_ms)

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    draw_pose_overlay(display_frame, landmarks)

                    # Feature vector must match training order: [x, y, z, visibility] * 33
                    features = [
                        val
                        for pt in landmarks
                        for val in (pt.x, pt.y, pt.z, pt.visibility)
                    ]

                    if len(features) == 132:
                        X = np.asarray(features, dtype=np.float32).reshape(1, -1)
                        probabilities = classifier.predict_proba(X)[0]
                        classes = classifier.classes_

                        smoother_window.append(probabilities)
                        averaged = np.mean(np.stack(smoother_window), axis=0)

                        best_idx = int(np.argmax(averaged))
                        confidence = float(averaged[best_idx])
                        activity = (
                            "Uncertain"
                            if confidence < 0.55
                            else str(classes[best_idx]).capitalize()
                        )

                        now = time.time()
                        prediction = {
                            "activity": activity,
                            "confidence": round(confidence, 4),
                            "timestamp": now,
                        }

                        with state_lock:
                            latest_prediction.update(prediction)
                            # Log to history when activity changes or every 2 seconds
                            if activity != last_logged_activity or (now - last_logged_time) >= 2.0:
                                prediction_history.append({
                                    **prediction,
                                    "time": time.strftime("%H:%M:%S", time.localtime(now)),
                                })
                                last_logged_activity = activity
                                last_logged_time = now

                        badge_color = WARNING_BGR if activity == "Uncertain" else ACCENT_BGR
                        draw_hud_badge(display_frame, f"{activity} ({confidence:.0%})", badge_color)
                else:
                    smoother_window.clear()
                    draw_hud_badge(display_frame, "No person detected", WARNING_BGR)
            else:
                draw_hud_badge(display_frame, "Model files unavailable", ERROR_BGR)

            with state_lock:
                latest_frame = display_frame

    except Exception as exc:
        logger.exception("Unexpected error in camera_worker: %s", exc)
    finally:
        cap.release()
        with state_lock:
            camera_running = False
            latest_frame = None
        logger.info("Webcam released and camera_worker stopped.")


# --------------------------------------------------
# API Endpoints: Health, Stats & Model Metrics
# --------------------------------------------------

@app.get("/api/health")
def health():
    with state_lock:
        is_running = camera_running
    return {
        "status": "online",
        "model_loaded": classifier is not None,
        "pose_model_loaded": pose_landmarker is not None,
        "camera_running": is_running,
    }


@app.get("/api/stats")
def stats():
    if not DATASET_PATH.exists():
        return {
            "total_samples": 0,
            "total_sessions": 0,
            "activities": {},
            "error": "Dataset CSV not found",
        }

    try:
        df = pd.read_csv(DATASET_PATH)
        activities = (
            df["activity"].value_counts().to_dict()
            if "activity" in df.columns
            else {}
        )
        sessions = (
            int(df["session_id"].nunique())
            if "session_id" in df.columns
            else 0
        )
        return {
            "total_samples": int(len(df)),
            "total_sessions": sessions,
            "activities": {str(name): int(count) for name, count in activities.items()},
        }
    except Exception as exc:
        logger.exception("Error reading dataset CSV: %s", exc)
        return {
            "total_samples": 0,
            "total_sessions": 0,
            "activities": {},
            "error": str(exc),
        }


@app.get("/api/metrics")
def metrics():
    result = {
        "accuracy": None,
        "report": "",
        "confusion_matrix": [],
    }

    if not METRICS_PATH.exists():
        return result

    try:
        content = METRICS_PATH.read_text(encoding="utf-8")
        result["report"] = content

        acc_match = re.search(r"(?:accuracy|Accuracy)\s*[:=]\s*([0-9]*\.?[0-9]+)", content)
        if acc_match:
            result["accuracy"] = float(acc_match.group(1))

        # Parse confusion matrix rows such as [[45 2 0] [1 50 1] [0 3 48]]
        cm_section = re.split(r"confusion\s*matrix", content, flags=re.IGNORECASE)[-1]
        rows = re.findall(r"\[\s*(\d+(?:\s+\d+)+)\s*\]", cm_section)
        if len(rows) >= 2:
            result["confusion_matrix"] = [
                [int(val) for val in row.split()] for row in rows
            ]
    except Exception as exc:
        logger.exception("Error parsing metrics report: %s", exc)

    return result


# --------------------------------------------------
# API Endpoints: Predictions & Camera Control
# --------------------------------------------------

@app.get("/api/prediction")
def get_prediction():
    with state_lock:
        return {
            **latest_prediction,
            "camera_running": camera_running,
        }


@app.get("/api/history")
def get_history():
    with state_lock:
        return list(prediction_history)


@app.post("/api/detection/start")
def start_detection():
    global camera_running, camera_thread

    if classifier is None:
        return {
            "status": "error",
            "message": "Trained classifier not found. Run training first.",
        }

    if pose_landmarker is None:
        return {
            "status": "error",
            "message": "Pose model not found: models/pose_landmarker_lite.task",
        }

    with state_lock:
        if camera_running and camera_thread is not None and camera_thread.is_alive():
            return {"status": "running", "message": "Detection is already running."}

        stop_event.clear()
        camera_running = True
        camera_thread = Thread(target=camera_worker, daemon=True)
        camera_thread.start()

    return {"status": "starting", "message": "Camera detection started."}


@app.post("/api/detection/stop")
def stop_detection():
    global camera_running, latest_frame

    stop_event.set()
    with state_lock:
        camera_running = False
        latest_frame = None

    return {"status": "stopping", "message": "Camera detection stopped."}


# --------------------------------------------------
# API Endpoint: Live MJPEG Video Stream
# --------------------------------------------------

def video_generator():
    """Yield JPEG frames at ~30 FPS while the camera is active."""
    while True:
        with state_lock:
            is_running = camera_running
            frame = latest_frame.copy() if latest_frame is not None else None

        if frame is None:
            if not is_running:
                break
            time.sleep(0.05)
            continue

        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            time.sleep(0.03)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + encoded.tobytes()
            + b"\r\n"
        )
        time.sleep(0.033)


@app.get("/api/video")
def video_stream():
    return StreamingResponse(
        video_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )