from dataclasses import dataclass

import numpy as np
from deepface import DeepFace

from config import (
    DETECTOR_BACKEND,
    FALLBACK_DETECTOR_BACKEND,
    MODEL_NAME,
    SIMILARITY_THRESHOLD,
)


@dataclass(frozen=True)
class RecognizedFace:
    x: int
    y: int
    width: int
    height: int
    name: str
    similarity: float
    is_known: bool


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    if first.shape != second.shape:
        raise ValueError(
            f"Embedding dimensions do not match: {first.size} and {second.size}."
        )

    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(first, second) / denominator)


def match_embedding(
    embedding: np.ndarray,
    known_faces: dict[str, np.ndarray],
) -> tuple[str, float, bool]:
    if not known_faces:
        raise ValueError("Cannot recognize faces without any known-face embeddings.")

    best_name = "Unknown"
    best_similarity = -1.0
    for name, known_embedding in known_faces.items():
        similarity = cosine_similarity(embedding, known_embedding)
        if similarity > best_similarity:
            best_name = name
            best_similarity = similarity

    is_known = best_similarity > SIMILARITY_THRESHOLD
    return (best_name if is_known else "Unknown", best_similarity, is_known)


def recognize_faces(
    frame: np.ndarray,
    known_faces: dict[str, np.ndarray],
) -> list[RecognizedFace]:
    detections = DeepFace.extract_faces(
        img_path=frame,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=False,
        align=True,
    )
    detections = [
        detection for detection in detections if detection.get("confidence", 0) > 0
    ]
    if not detections:
        detections = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=FALLBACK_DETECTOR_BACKEND,
            enforce_detection=False,
            align=True,
        )
        detections = [
            detection for detection in detections if detection.get("confidence", 0) > 0
        ]

    frame_height, frame_width = frame.shape[:2]
    matches: list[RecognizedFace] = []

    for detection in detections:
        area = detection["facial_area"]
        original_x = int(area["x"])
        original_y = int(area["y"])
        x = max(0, original_x)
        y = max(0, original_y)
        right = min(frame_width, original_x + int(area["w"]))
        bottom = min(frame_height, original_y + int(area["h"]))
        if right <= x or bottom <= y:
            continue

        face_crop = frame[y:bottom, x:right]
        representations = DeepFace.represent(
            img_path=face_crop,
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
        )
        if not representations:
            raise RuntimeError("DeepFace returned no embedding for a detected face.")

        name, similarity, is_known = match_embedding(
            np.asarray(representations[0]["embedding"], dtype=np.float32),
            known_faces,
        )
        matches.append(
            RecognizedFace(
                x=x,
                y=y,
                width=right - x,
                height=bottom - y,
                name=name,
                similarity=similarity,
                is_known=is_known,
            )
        )

    return matches
