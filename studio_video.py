# studio_video.py
import os
import cv2
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from core import gaussian_blur_region, expand_box
from detect import load_yolov5, detect_faces_yolov5
from face_registry import FaceRegistry
from face_embedder import get_embedding

# --- Constants ---
YOLOV5_WEIGHTS = os.path.join(os.path.dirname(__file__), "best.pt")
DETECT_THUMB_W = 640
FACE_PAD = 0.18

# --- Dataclasses ---
@dataclass
class UBox:
    x: int
    y: int
    w: int
    h: int

@dataclass
class DBox(UBox):
    enabled: bool = True
    identity: Optional[str] = None
    emb: Optional[np.ndarray] = None

# --- Model Loading ---
try:
    DETECTOR = load_yolov5(YOLOV5_WEIGHTS)
except Exception as e:
    print(f"Error loading YOLOv5 model: {e}")
    DETECTOR = None

# --- Helper Functions ---
def _detect_on_frame(detector, frame) -> List[DBox]:
    h, w = frame.shape[:2]
    if w > DETECT_THUMB_W:
        scale = DETECT_THUMB_W / float(w)
        small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    else:
        scale = 1.0
        small = frame
    
    try:
        rects_small = detect_faces_yolov5(detector, small)
    except Exception:
        rects_small = []
        
    pad = float(FACE_PAD)
    faces: List[DBox] = []
    for (x, y, w0, h0) in rects_small:
        if scale != 1.0:
            x, y, w0, h0 = int(x / scale), int(y / scale), int(w0 / scale), int(h0 / scale)
        ex, ey, ew, eh = expand_box(x, y, w0, h0, pad, pad, w, h)
        if ew >= 12 and eh >= 12:
            faces.append(DBox(ex, ey, ew, eh, True))
    return faces

def _annotate_authorized_faces(registry: FaceRegistry, faces: List[DBox], frame_bgr):
    if not faces:
        return

    h, w = frame_bgr.shape[:2]
    for b in faces:
        if b.identity is not None:
            continue

        x1, y1 = max(0, b.x), max(0, b.y)
        x2, y2 = min(w, b.x + b.w), min(h, b.y + b.h)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        try:
            emb = b.emb
            if emb is None:
                emb = get_embedding(crop)
                b.emb = emb
            name, _dist = registry.match(emb)
            b.identity = name
        except Exception:
            b.identity = None

def _should_blur_auto_face(registry: FaceRegistry, b: DBox, auth_exclude_enable: bool) -> bool:
    if not b.enabled:
        return False

    if auth_exclude_enable and b.identity:
        mode = registry.get_policy(b.identity)
        if mode == "exclude":
            return False
        if mode == "force":
            return True

    return True

# --- Main Processing Function ---
def process_video(
    input_path: str,
    output_path: str,
    blur_strength: int,
    auth_exclude_enable: bool = False,
):
    """
    Reads a video, detects faces in each frame, applies Gaussian blur based on policies,
    and saves the processed video to the output path.
    """
    if DETECTOR is None:
        raise RuntimeError("Face detector model is not loaded.")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {input_path}")

    # Video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Cannot open video writer for: {output_path}")
        
    registry = FaceRegistry()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            # Detect faces
            detected_faces = _detect_on_frame(DETECTOR, frame)
            
            # Annotate faces if exclusion is enabled
            if auth_exclude_enable:
                _annotate_authorized_faces(registry, detected_faces, frame)

            # Apply blur to faces based on policy
            for face_box in detected_faces:
                if _should_blur_auto_face(registry, face_box, auth_exclude_enable):
                    gaussian_blur_region(frame, face_box.x, face_box.y, face_box.w, face_box.h, blur_strength)
            
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
