"""
face_tools.py — Face detection and embedding extraction for DeepFake Mirror.

Uses OpenCV Haar Cascade for face detection and facenet-pytorch
(InceptionResnetV1, pretrained='vggface2') for embedding extraction.
"""

import os
import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import InceptionResnetV1

_FACENET_MODEL = None
_FACE_CASCADE = None
_EYE_CASCADE = None


def get_facenet_model() -> InceptionResnetV1:
    """Returns a cached InceptionResnetV1 (vggface2) model in eval mode."""
    global _FACENET_MODEL
    if _FACENET_MODEL is None:
        _FACENET_MODEL = InceptionResnetV1(pretrained="vggface2").eval()
    return _FACENET_MODEL


def detect_single_face_opencv(image_path: str) -> dict:
    """
    Detects a single face in image_path using OpenCV Haar Cascade.
    Returns dict with keys: x, y, w, h, left_eye, right_eye.
    Raises ValueError if no face, multiple faces, or face < 50x50.
    """
    global _FACE_CASCADE, _EYE_CASCADE
    if _FACE_CASCADE is None:
        _FACE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    if _EYE_CASCADE is None:
        _EYE_CASCADE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError("We couldn't open this image. Try a different photo.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
    )
    if len(faces) == 0:
        raise ValueError("We couldn't detect a clear face. Try a well-lit photo with one visible face.")
    if len(faces) > 1:
        raise ValueError("We found more than one face. Please choose a photo of one person.")

    x, y, w, h = [int(v) for v in faces[0]]
    if w < 50 or h < 50:
        raise ValueError("The face is too small to analyze reliably. Try a closer photo.")

    roi_gray = gray[y : y + h, x : x + w]
    eyes = _EYE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
    left_eye, right_eye = None, None
    if len(eyes) >= 2:
        eyes_sorted = sorted(eyes, key=lambda e: e[0])
        ex1, ey1, ew1, eh1 = eyes_sorted[0]
        ex2, ey2, ew2, eh2 = eyes_sorted[1]
        left_eye = (int(x + ex1 + ew1 // 2), int(y + ey1 + eh1 // 2))
        right_eye = (int(x + ex2 + ew2 // 2), int(y + ey2 + eh2 // 2))

    return {"x": x, "y": y, "w": w, "h": h, "left_eye": left_eye, "right_eye": right_eye}


def get_face_embedding(image_path: str, model_name: str = "VGG-Face") -> list:
    """
    Detects a face in the provided image file and extracts its embedding vector.

    Args:
        image_path (str): Path to the image file (JPG or PNG).
        model_name (str): Face recognition model to use (default: 'VGG-Face').

    Returns:
        list: A list of floating-point numbers representing the facial embedding.

    Raises:
        FileNotFoundError: If the specified image_path does not exist.
        ValueError: If no face is detected, multiple faces exist, face is too small,
                    or the image cannot be decoded.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # Check file size limit (15MB)
    if os.path.getsize(image_path) > 15 * 1024 * 1024:
        raise ValueError("This image is too large. Please use a smaller file.")

    # Verify that the image can be opened and decoded
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        raise ValueError("We couldn't open this image. Try a different photo.") from e

    # Check image format explicitly
    try:
        with Image.open(image_path) as img:
            fmt = (img.format or "").upper()
            if fmt not in ["JPEG", "JPG", "PNG"]:
                raise ValueError("This file type is not supported. Please choose a JPG or PNG image.")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("We couldn't open this image. Try a different photo.") from e

    # Detect single face using OpenCV
    fa = detect_single_face_opencv(image_path)
    x, y, w, h = fa["x"], fa["y"], fa["w"], fa["h"]

    try:
        bgr = cv2.imread(image_path)
        rgb = cv2.cvtColor(bgr[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0)
        tensor = (tensor - 127.5) / 128.0

        model = get_facenet_model()
        with torch.no_grad():
            emb = model(tensor).squeeze(0).cpu().numpy().tolist()

        return emb

    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        exc_name = exc.__class__.__name__
        exc_str = str(exc).lower()

        if "facenotdetected" in exc_name.lower() or "face could not be detected" in exc_str or "no face" in exc_str:
            raise ValueError("We couldn't detect a clear face. Try a well-lit photo with one visible face.") from exc

        raise ValueError("We couldn't complete the analysis. Please try another photo.") from exc
