"""
MediaPipe Face Landmarker Tracker for Aura Visual AI Companion.
Extracts 3D head pose (pitch/yaw/roll), head nod/shake gestures,
eye blink count & drowsiness, eye-contact/gaze direction, and key mesh points.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    mp_python = None
    mp_vision = None
    HAS_MEDIAPIPE = False

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

# Compact landmark indices (eyes, eyebrows, nose tip, mouth outline) for lightweight UI overlay
PREVIEW_LANDMARK_INDICES = (
    1, 33, 133, 159, 145, 362, 263, 386, 374,
    70, 105, 107, 336, 296, 300,
    61, 291, 13, 14, 152, 10, 234, 454,
)


@dataclass
class SessionGestureState:
    pitch_history: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    yaw_history: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    was_blinking: bool = False
    blink_count: int = 0
    closed_eye_frames: int = 0


def rotation_matrix_to_euler_degrees(matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert a 4x4 facial transformation matrix to (pitch, yaw, roll) in degrees."""
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sy = math.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[1, 0], rot[0, 0])
    else:
        pitch = math.atan2(-rot[1, 2], rot[1, 1])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = 0.0

    return (
        round(math.degrees(pitch), 1),
        round(math.degrees(yaw), 1),
        round(math.degrees(roll), 1),
    )


def detect_head_gesture(state: SessionGestureState, roll: float) -> str:
    """Classify nod, shake, tilt, or steady from rolling pitch/yaw history."""
    if len(state.pitch_history) >= 4:
        pitches = list(state.pitch_history)
        pitch_span = max(pitches) - min(pitches)
        pitch_deltas = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
        has_pitch_reversal = any(
            pitch_deltas[i] * pitch_deltas[i + 1] < -4.0 for i in range(len(pitch_deltas) - 1)
        )
        if pitch_span >= 10.0 and has_pitch_reversal:
            return "nod"

    if len(state.yaw_history) >= 4:
        yaws = list(state.yaw_history)
        yaw_span = max(yaws) - min(yaws)
        yaw_deltas = [yaws[i + 1] - yaws[i] for i in range(len(yaws) - 1)]
        has_yaw_reversal = any(
            yaw_deltas[i] * yaw_deltas[i + 1] < -6.0 for i in range(len(yaw_deltas) - 1)
        )
        if yaw_span >= 14.0 and has_yaw_reversal:
            return "shake"

    if abs(roll) >= 14.0:
        return "tilt"

    return "steady"


def evaluate_blink_and_gaze(
    blendshapes: dict[str, float],
    pitch: float,
    yaw: float,
    state: SessionGestureState,
) -> dict[str, Any]:
    """Compute blink count, drowsiness cue, eye contact, and gaze direction."""
    blink_l = blendshapes.get("eyeBlinkLeft", 0.0)
    blink_r = blendshapes.get("eyeBlinkRight", 0.0)
    avg_blink = (blink_l + blink_r) / 2.0
    is_blinking = avg_blink >= 0.45

    if is_blinking:
        state.closed_eye_frames += 1
        if not state.was_blinking:
            state.blink_count += 1
    else:
        state.closed_eye_frames = 0
    state.was_blinking = is_blinking

    drowsy = state.closed_eye_frames >= 3

    if is_blinking:
        return {
            "blink": {
                "is_blinking": True,
                "blink_count": state.blink_count,
                "blink_score": round(avg_blink, 2),
                "drowsy": drowsy,
            },
            "eye_contact": False,
            "gaze_direction": "eyes_closed",
        }

    look_left = max(blendshapes.get("eyeLookOutLeft", 0.0), blendshapes.get("eyeLookInRight", 0.0))
    look_right = max(blendshapes.get("eyeLookInLeft", 0.0), blendshapes.get("eyeLookOutRight", 0.0))
    look_up = max(blendshapes.get("eyeLookUpLeft", 0.0), blendshapes.get("eyeLookUpRight", 0.0))
    look_down = max(blendshapes.get("eyeLookDownLeft", 0.0), blendshapes.get("eyeLookDownRight", 0.0))

    if yaw < -16.0 or look_left > 0.44:
        gaze = "left"
    elif yaw > 16.0 or look_right > 0.44:
        gaze = "right"
    elif pitch > 15.0 or look_up > 0.44:
        gaze = "up"
    elif pitch < -15.0 or look_down > 0.44:
        gaze = "down"
    else:
        gaze = "camera"

    return {
        "blink": {
            "is_blinking": False,
            "blink_count": state.blink_count,
            "blink_score": round(avg_blink, 2),
            "drowsy": False,
        },
        "eye_contact": gaze == "camera",
        "gaze_direction": gaze,
    }


def infer_emotion_from_blendshapes(blendshapes: dict[str, float]) -> tuple[str, float]:
    """Lightweight emotion estimate from ARKit-52 blendshapes when DeepFace is absent."""
    smile = (blendshapes.get("mouthSmileLeft", 0.0) + blendshapes.get("mouthSmileRight", 0.0)) / 2.0
    frown = (blendshapes.get("mouthFrownLeft", 0.0) + blendshapes.get("mouthFrownRight", 0.0)) / 2.0
    brow_down = (blendshapes.get("browDownLeft", 0.0) + blendshapes.get("browDownRight", 0.0)) / 2.0
    brow_up = blendshapes.get("browInnerUp", 0.0)
    jaw_open = blendshapes.get("jawOpen", 0.0)

    if smile >= 0.42:
        return "happy", round(min(98.0, smile * 100.0), 1)
    if jaw_open >= 0.45 and brow_up >= 0.30:
        return "surprise", round(min(95.0, (jaw_open + brow_up) * 60.0), 1)
    if brow_down >= 0.45:
        return "angry", round(min(95.0, brow_down * 100.0), 1)
    if frown >= 0.32 or (brow_up >= 0.38 and smile < 0.15):
        return "sad", round(min(92.0, max(frown, brow_up) * 100.0), 1)
    return "neutral", 70.0


class MediaPipeFaceTracker:
    """Wraps MediaPipe FaceLandmarker Tasks API with per-session gesture state."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or os.getenv("FACE_LANDMARKER_MODEL", DEFAULT_MODEL_PATH))
        self.sessions: dict[str, SessionGestureState] = {}
        self.detector = None
        self.enabled = False
        self.status_message = "MediaPipe not initialized"

        if not HAS_MEDIAPIPE:
            self.status_message = "mediapipe package not installed"
            return

        if not self.model_path.exists():
            self.status_message = f"Model file missing at {self.model_path} (run: python face_tracker.py --download-model)"
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self.detector = mp_vision.FaceLandmarker.create_from_options(options)
            self.enabled = True
            self.status_message = "MediaPipe FaceLandmarker active"
        except Exception as exc:
            self.status_message = f"MediaPipe init error: {exc}"

    def analyze(self, frame_bgr: np.ndarray, session_id: str) -> dict[str, Any] | None:
        """Analyze a BGR OpenCV frame and return pose, gesture, blink, eye contact, and bbox."""
        if not self.enabled or self.detector is None or mp is None:
            return None

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        if not result.face_landmarks:
            return {
                "face_detected": False,
                "bbox": {"x": 0, "y": 0, "w": 0, "h": 0},
                "head_pose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
                "gesture": "steady",
                "blink": {"is_blinking": False, "blink_count": 0, "blink_score": 0.0, "drowsy": False},
                "eye_contact": False,
                "gaze_direction": "away",
                "landmarks_preview": [],
                "blendshape_emotion": ("neutral", 0.0),
            }

        landmarks = result.face_landmarks[0]
        xs = [lm.x * w for lm in landmarks]
        ys = [lm.y * h for lm in landmarks]
        x_min, x_max = max(0, int(min(xs))), min(w, int(max(xs)))
        y_min, y_max = max(0, int(min(ys))), min(h, int(max(ys)))

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            blendshapes = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}

        pitch, yaw, roll = (0.0, 0.0, 0.0)
        if result.facial_transformation_matrixes:
            pitch, yaw, roll = rotation_matrix_to_euler_degrees(result.facial_transformation_matrixes[0])

        state = self.sessions.setdefault(session_id, SessionGestureState())
        state.pitch_history.append(pitch)
        state.yaw_history.append(yaw)

        gesture = detect_head_gesture(state, roll)
        eye_metrics = evaluate_blink_and_gaze(blendshapes, pitch, yaw, state)
        emotion_guess = infer_emotion_from_blendshapes(blendshapes)

        preview_pts = [
            {"x": round(landmarks[idx].x, 4), "y": round(landmarks[idx].y, 4)}
            for idx in PREVIEW_LANDMARK_INDICES
            if idx < len(landmarks)
        ]

        return {
            "face_detected": True,
            "bbox": {"x": x_min, "y": y_min, "w": x_max - x_min, "h": y_max - y_min},
            "head_pose": {"pitch": pitch, "yaw": yaw, "roll": roll},
            "gesture": gesture,
            "blink": eye_metrics["blink"],
            "eye_contact": eye_metrics["eye_contact"],
            "gaze_direction": eye_metrics["gaze_direction"],
            "landmarks_preview": preview_pts,
            "blendshape_emotion": emotion_guess,
        }


def download_face_landmarker_model(target_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the official MediaPipe Face Landmarker task bundle from Hugging Face."""
    from huggingface_hub import hf_hub_download

    target_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id="litert-community/MediaPipe-FaceLandmarker",
        filename="face_landmarker.task",
        local_dir=str(target_path.parent),
    )
    print(f"Downloaded Face Landmarker model to: {downloaded}")
    return Path(downloaded)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MediaPipe Face Landmarker helper")
    parser.add_argument("--download-model", action="store_true", help="Download face_landmarker.task into models/")
    args = parser.parse_args()
    if args.download_model:
        download_face_landmarker_model()
    else:
        tracker = MediaPipeFaceTracker()
        print("MediaPipe enabled:", tracker.enabled, "|", tracker.status_message)
