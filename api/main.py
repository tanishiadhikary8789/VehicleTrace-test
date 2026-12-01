"""Local VehicleTrace API for the campus vehicle-tracking proof of concept."""

from __future__ import annotations

import base64
import hmac
import os
import sqlite3
import threading
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import subprocess
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR.parent / ".env")
MODEL_NAME = os.getenv("YOLO_MODEL", "yolo26n.pt")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "5400"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
DATABASE_PATH = Path(os.getenv("VEHICLETRACE_DB", str(APP_DIR / "vehicletrace.db")))
OUTPUT_DIR = Path(tempfile.gettempdir()) / "vehicletrace-outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VehicleTrace AI API", version="0.2.0")
origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_api_key(request, call_next):
    """Require a shared bearer key when API_ACCESS_TOKEN is configured."""
    expected = os.getenv("API_ACCESS_TOKEN", "").strip()
    if expected and request.method != "OPTIONS":
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {expected}"):
            return JSONResponse({"detail": "A valid API key is required."}, status_code=401)
    return await call_next(request)

model: YOLO | None = None
live_sessions: dict[str, dict[str, Any]] = {}
live_sessions_lock = threading.Lock()
inference_lock = threading.Lock()


def db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with db_connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS vehicle_tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                colour TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                first_seconds REAL NOT NULL,
                last_seconds REAL NOT NULL,
                frames_seen INTEGER NOT NULL,
                average_confidence REAL NOT NULL,
                best_crop BLOB,
                created_at TEXT NOT NULL,
                UNIQUE(job_id, track_id)
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_vehicle_tracks_search "
            "ON vehicle_tracks(vehicle_type, colour, camera_id, last_seen)"
        )


initialize_database()


def get_model() -> YOLO:
    global model
    if model is None:
        model = YOLO(MODEL_NAME)
    return model


def parse_clip_start(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Clip start time must be a valid date and time.") from exc


def display_time(seconds: float, clip_start: datetime | None) -> str:
    if clip_start is not None:
        return (clip_start + timedelta(seconds=seconds)).isoformat(timespec="seconds")
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def estimate_colour(crop: Any) -> str:
    """Return a broad, approximate colour from the central part of a vehicle crop."""
    if crop is None or crop.size == 0:
        return "unknown"
    height, width = crop.shape[:2]
    center = crop[int(height * 0.18):max(int(height * 0.82), 1), int(width * 0.18):max(int(width * 0.82), 1)]
    if center.size == 0:
        center = crop
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    usable = (value > 35) & (value < 248)
    if not usable.any():
        return "black" if float(value.mean()) < 90 else "white"
    median_value = float(value[usable].mean())
    saturated = usable & (saturation > 45)
    if float(saturated.mean()) < 0.12:
        if median_value < 70:
            return "black"
        if median_value > 205:
            return "white"
        return "silver / gray"
    hue = int(np.median(hsv[:, :, 0][saturated]))
    if hue < 8 or hue >= 170:
        return "red"
    if hue < 20:
        return "orange"
    if hue < 34:
        return "yellow"
    if hue < 85:
        return "green"
    if hue < 132:
        return "blue"
    return "purple"


def encode_crop(crop: Any) -> bytes | None:
    if crop is None or crop.size == 0:
        return None
    height, width = crop.shape[:2]
    scale = min(1.0, 480 / max(width, height))
    if scale < 1:
        crop = cv2.resize(crop, (max(1, int(width * scale)), max(1, int(height * scale))))
    ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return encoded.tobytes() if ok else None


def crop_data_url(value: bytes | None) -> str | None:
    if not value:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(value).decode("ascii")


def cleanup_old_outputs() -> None:
    cutoff = datetime.now().timestamp() - 6 * 60 * 60
    for output in OUTPUT_DIR.glob("*.mp4"):
        try:
            if output.stat().st_mtime < cutoff:
                output.unlink(missing_ok=True)
        except OSError:
            continue


def serialize_track(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    crop = item.pop("best_crop", None)
    item["evidence_crop"] = crop_data_url(crop)
    item["average_confidence"] = round(float(item["average_confidence"]), 3)
    return item


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "project": "VehicleTrace AI",
        "model": MODEL_NAME,
        "tracker": "ByteTrack",
        "vehicle_classes": ["car", "motorcycle", "bus", "truck"],
        "model_loaded": model is not None or bool(live_sessions),
    }


@app.post("/api/live/sessions")
def create_live_session(camera_id: str = Form("Browser camera")) -> dict[str, Any]:
    """Start one browser-camera tracking session with an isolated ByteTrack state."""
    camera_id = camera_id.strip()[:80] or "Browser camera"
    with live_sessions_lock:
        if live_sessions:
            raise HTTPException(status_code=409, detail="A live camera session is already running on this API. Stop it before starting another.")
        session_id = str(uuid.uuid4())
        try:
            session_model = YOLO(MODEL_NAME)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load the YOLO model: {exc}") from exc
        started_at = datetime.now().astimezone()
        live_sessions[session_id] = {
            "model": session_model,
            "camera_id": camera_id,
            "started_at": started_at,
            "started_monotonic": time.monotonic(),
            "tracks": {},
            "lock": threading.Lock(),
        }
    return {
        "session_id": session_id,
        "camera_id": camera_id,
        "started_at": started_at.isoformat(timespec="seconds"),
        "tracker": "ByteTrack",
        "message": "Live session started. Track IDs are temporary and local to this session.",
    }


@app.post("/api/live/sessions/{session_id}/frame")
def analyze_live_frame(session_id: str, frame: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze one JPEG frame from the browser camera and update live sightings."""
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Live camera session has ended.")

    try:
        payload = frame.file.read(3 * 1024 * 1024 + 1)
        if len(payload) > 3 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Live camera frame is too large.")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=415, detail="The live camera sent an unsupported frame.")

        height, width = image.shape[:2]
        elapsed = max(0.0, time.monotonic() - session["started_monotonic"])
        now = datetime.now().astimezone()
        detections: list[dict[str, Any]] = []
        with session["lock"], inference_lock:
            result = session["model"].track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                classes=sorted(VEHICLE_CLASSES),
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for track_id, xyxy, confidence, class_id in zip(ids, coords, confidences, class_ids):
                    x1, y1, x2, y2 = [int(value) for value in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    vehicle_type = str(session["model"].names.get(class_id, f"vehicle {class_id}"))
                    current: dict[str, Any] = {
                        "track_id": int(track_id) if track_id is not None else None,
                        "vehicle_type": vehicle_type,
                        "confidence": round(float(confidence), 3),
                        "bbox": [x1, y1, x2, y2],
                    }
                    if track_id is not None:
                        track_id = int(track_id)
                        record = session["tracks"].setdefault(
                            track_id,
                            {
                                "vehicle_type": vehicle_type,
                                "colour": "unknown",
                                "first_seconds": elapsed,
                                "last_seconds": elapsed,
                                "frames_seen": 0,
                                "confidence_sum": 0.0,
                                "best_area": 0,
                                "best_crop": None,
                            },
                        )
                        record["last_seconds"] = elapsed
                        record["frames_seen"] += 1
                        record["confidence_sum"] += float(confidence)
                        crop = image[y1:y2, x1:x2]
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        if area > record["best_area"]:
                            encoded_crop = encode_crop(crop)
                            if encoded_crop:
                                record["best_area"] = area
                                record["best_crop"] = encoded_crop
                                record["colour"] = estimate_colour(crop)
                        current["colour"] = record["colour"]
                    detections.append(current)

            response_tracks: list[dict[str, Any]] = []
            with db_connect() as connection:
                for track_id, record in sorted(session["tracks"].items()):
                    first_seen = (session["started_at"] + timedelta(seconds=record["first_seconds"])).isoformat(timespec="seconds")
                    last_seen = (session["started_at"] + timedelta(seconds=record["last_seconds"])).isoformat(timespec="seconds")
                    average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                    connection.execute(
                        """INSERT OR REPLACE INTO vehicle_tracks
                        (job_id, camera_id, filename, track_id, vehicle_type, colour,
                         first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                         average_confidence, best_crop, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            session_id, session["camera_id"], "Live browser camera", track_id,
                            record["vehicle_type"], record["colour"], first_seen, last_seen,
                            record["first_seconds"], record["last_seconds"], record["frames_seen"],
                            average_confidence, record["best_crop"],
                            session["started_at"].isoformat(timespec="seconds"),
                        ),
                    )
                    response_tracks.append(
                        {
                            "track_id": track_id,
                            "camera_id": session["camera_id"],
                            "vehicle_type": record["vehicle_type"],
                            "colour": record["colour"],
                            "first_seen": first_seen,
                            "last_seen": last_seen,
                            "first_seconds": round(record["first_seconds"], 1),
                            "last_seconds": round(record["last_seconds"], 1),
                            "frames_seen": record["frames_seen"],
                            "average_confidence": round(average_confidence, 3),
                            "evidence_crop": crop_data_url(record["best_crop"]),
                        }
                    )
        return {
            "session_id": session_id,
            "camera_id": session["camera_id"],
            "frame_width": width,
            "frame_height": height,
            "detections": detections,
            "tracks": response_tracks,
        }
    finally:
        frame.file.close()


@app.delete("/api/live/sessions/{session_id}")
def stop_live_session(session_id: str) -> dict[str, Any]:
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.pop(session_id, None)
    if session is None:
        return {"stopped": True, "tracks_saved": 0}
    return {"stopped": True, "tracks_saved": len(session["tracks"]), "camera_id": session["camera_id"]}


@app.post("/api/analyze")
def analyze_video(
    file: UploadFile = File(...),
    camera_id: str = Form("CAM-01"),
    clip_start_time: str | None = Form(None),
) -> dict[str, Any]:
    """Detect COCO vehicle classes and track them within one uploaded clip."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload an MP4, MOV, AVI, MKV, WEBM, or M4V video.")
    camera_id = camera_id.strip()[:80] or "Unspecified camera"
    clip_start = parse_clip_start(clip_start_time)

    job_id = str(uuid.uuid4())
    temp_path: Path | None = None
    output_path = OUTPUT_DIR / f"{job_id}.mp4"
    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="vehicletrace-", suffix=suffix, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            total_bytes = 0
            while chunk := file.file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
                temp_file.write(chunk)

        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            raise HTTPException(status_code=422, detail="OpenCV could not read this video file.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 120:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > MAX_FRAMES:
            raise HTTPException(status_code=413, detail=f"Video has {frame_count} frames; the limit is {MAX_FRAMES}.")

        tracker_model = get_model()
        # Each request gets a new tracker state. IDs must never carry over between clips.
        if tracker_model.predictor is not None:
            tracker_model.predictor.trackers = []
        track_records: dict[int, dict[str, Any]] = {}
        processed_frames = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            processed_frames += 1
            if processed_frames > MAX_FRAMES:
                raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_FRAMES}-frame processing limit.")
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise HTTPException(status_code=500, detail="OpenCV could not create the annotated MP4 output.")

            with inference_lock:
                result = tracker_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=sorted(VEHICLE_CLASSES),
                    verbose=False,
                )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for track_id, xyxy, confidence, class_id in zip(ids, coords, confidences, class_ids):
                    x1, y1, x2, y2 = [int(value) for value in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    label = str(tracker_model.names.get(class_id, f"vehicle {class_id}"))
                    color = (58, 173, 112)
                    if track_id is not None:
                        relative_seconds = max(0.0, (processed_frames - 1) / fps)
                        record = track_records.setdefault(
                            int(track_id),
                            {
                                "vehicle_type": label,
                                "colour": "unknown",
                                "first_seconds": relative_seconds,
                                "last_seconds": relative_seconds,
                                "frames_seen": 0,
                                "confidence_sum": 0.0,
                                "best_area": 0,
                                "best_crop": None,
                            },
                        )
                        record["last_seconds"] = relative_seconds
                        record["frames_seen"] += 1
                        record["confidence_sum"] += float(confidence)
                        vehicle_crop = frame[y1:y2, x1:x2]
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        if area > record["best_area"]:
                            encoded_crop = encode_crop(vehicle_crop)
                            if encoded_crop:
                                record["best_area"] = area
                                record["best_crop"] = encoded_crop
                                record["colour"] = estimate_colour(vehicle_crop)
                    id_text = f" #{int(track_id)}" if track_id is not None else ""
                    display = f"{label}{id_text} {float(confidence):.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, display, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            writer.write(frame)

        if processed_frames == 0 or writer is None:
            raise HTTPException(status_code=422, detail="The uploaded video contains no readable frames.")

        capture.release()
        capture = None
        writer.release()
        writer = None

                # Convert annotated video to H.264 for browser compatibility.
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        converted_path = OUTPUT_DIR / f"{job_id}-h264.mp4"

        try:
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i", str(output_path),
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(converted_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            os.replace(converted_path, output_path)
        except subprocess.CalledProcessError as exc:
            converted_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Could not convert annotated video to browser-compatible format: {exc.stderr[-1500:]}",
            ) from exc

        original_filename = Path(file.filename or "video").name
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        tracks: list[dict[str, Any]] = []
        with db_connect() as connection:
            for track_id, record in sorted(track_records.items()):
                first_seen = display_time(record["first_seconds"], clip_start)
                last_seen = display_time(record["last_seconds"], clip_start)
                average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                connection.execute(
                    """INSERT OR REPLACE INTO vehicle_tracks
                    (job_id, camera_id, filename, track_id, vehicle_type, colour,
                     first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                     average_confidence, best_crop, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job_id, camera_id, original_filename, track_id,
                        record["vehicle_type"], record["colour"], first_seen, last_seen,
                        record["first_seconds"], record["last_seconds"], record["frames_seen"],
                        average_confidence, record["best_crop"], created_at,
                    ),
                )
                tracks.append(
                    {
                        "track_id": track_id,
                        "camera_id": camera_id,
                        "vehicle_type": record["vehicle_type"],
                        "colour": record["colour"],
                        "first_seen": first_seen,
                        "last_seen": last_seen,
                        "first_seconds": round(record["first_seconds"], 2),
                        "last_seconds": round(record["last_seconds"], 2),
                        "frames_seen": record["frames_seen"],
                        "average_confidence": round(average_confidence, 3),
                        "evidence_crop": crop_data_url(record["best_crop"]),
                    }
                )

        cleanup_old_outputs()
        return {
            "job_id": job_id,
            "filename": original_filename,
            "camera_id": camera_id,
            "model": MODEL_NAME,
            "tracker": "ByteTrack",
            "class_filter": ["car", "motorcycle", "bus", "truck"],
            "video_fps": round(fps, 2),
            "frames_processed": processed_frames,
            "unique_clip_tracks": len(tracks),
            "annotated_video_url": f"/api/jobs/{job_id}/video",
            "tracks": tracks,
            "privacy_note": "Vehicle IDs apply only within this uploaded clip. License plates are not read, and no cross-camera identity match is claimed.",
        }
    except Exception:
        # Release OpenCV's writer before removing its output. Windows keeps
        # the MP4 locked until release(), which otherwise masks the real error.
        if capture is not None:
            capture.release()
            capture = None
        if writer is not None:
            writer.release()
            writer = None
        output_path.unlink(missing_ok=True)
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        file.file.close()


@app.get("/api/jobs/{job_id}/video")
def annotated_video(job_id: str) -> FileResponse:
    try:
        safe_job_id = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Annotated clip not found.") from exc
    path = OUTPUT_DIR / f"{safe_job_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated clip has expired or was not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"vehicletrace-{safe_job_id}.mp4")


@app.get("/api/tracks")
def search_tracks(
    vehicle_type: str | None = Query(None, max_length=30),
    colour: str | None = Query(None, max_length=30),
    camera_id: str | None = Query(None, max_length=80),
    after_seconds: float | None = Query(None, ge=0),
    before_seconds: float | None = Query(None, ge=0),
    job_id: str | None = Query(None, max_length=36),
) -> dict[str, Any]:
    """Search indexed sightings by broad vehicle attributes and clip time."""
    clauses: list[str] = []
    values: list[Any] = []
    for column, value in (("vehicle_type", vehicle_type), ("colour", colour), ("camera_id", camera_id)):
        if value:
            clauses.append(f"lower({column}) LIKE ?")
            values.append(f"%{value.strip().lower()}%")
    if after_seconds is not None:
        clauses.append("last_seconds >= ?")
        values.append(after_seconds)
    if before_seconds is not None:
        clauses.append("first_seconds <= ?")
        values.append(before_seconds)
    if job_id:
        try:
            values.append(str(uuid.UUID(job_id)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Clip ID is not valid.") from exc
        clauses.append("job_id = ?")

    query = "SELECT * FROM vehicle_tracks"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, first_seconds ASC LIMIT 100"
    with db_connect() as connection:
        rows = connection.execute(query, values).fetchall()
    return {"count": len(rows), "tracks": [serialize_track(row) for row in rows]}
