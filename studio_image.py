# studio_image.py
import os
import cv2
from PIL import Image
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
def process_image(
    input_path: str,
    output_path: str,
    blur_strength: int,
    auth_exclude_enable: bool = False,
):
    """
    Reads an image, detects faces, applies Gaussian blur based on policies, 
    and saves the result.

    Args:
        input_path: Path to the source image.
        output_path: Path to save the processed image.
        blur_strength: The strength of the Gaussian blur to apply.
        auth_exclude_enable: If True, uses the face registry to exclude known faces.
    """
    if DETECTOR is None:
        raise RuntimeError("Face detector model is not loaded.")

    frame = cv2.imread(input_path)
    if frame is None:
        raise IOError(f"Cannot read image file: {input_path}")
        
    registry = FaceRegistry() # Loads the registry from default path

    # Detect all faces in the frame
    detected_faces = _detect_on_frame(DETECTOR, frame)

    # Annotate faces if exclusion is enabled
    if auth_exclude_enable:
        _annotate_authorized_faces(registry, detected_faces, frame)

    # Apply blur based on detection and registry policy
    for face_box in detected_faces:
        if _should_blur_auto_face(registry, face_box, auth_exclude_enable):
            gaussian_blur_region(frame, face_box.x, face_box.y, face_box.w, face_box.h, blur_strength)

    # Save the processed image
    ext = os.path.splitext(output_path)[1].lower()
    encode_flag = {
        ".png": ".png", ".jpg": ".jpg", ".jpeg": ".jpg", ".bmp": ".bmp",
        ".webp": ".webp", ".tif": ".tif", ".tiff": ".tif",
    }.get(ext, ".png")

    try:
        ok, enc = cv2.imencode(encode_flag, frame)
        if not ok:
            raise RuntimeError("Image encoding failed")
        with open(output_path, "wb") as f:
            f.write(enc)
    except Exception:
        # Fallback for formats that cv2 might struggle with
        try:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pil_img.save(output_path)
        except Exception as e:
            raise IOError(f"Failed to save image to: {output_path} using both OpenCV and Pillow. Error: {e}")
