import cv2
import numpy as np

from src.recognizer import RecognizedFace


KNOWN_COLOR = (0, 200, 0)
UNKNOWN_COLOR = (0, 0, 220)
TEXT_COLOR = (255, 255, 255)


def draw_faces(
    frame: np.ndarray,
    faces: list[RecognizedFace],
    fps: float,
) -> np.ndarray:
    output = frame.copy()
    for face in faces:
        color = KNOWN_COLOR if face.is_known else UNKNOWN_COLOR
        top_left = (face.x, face.y)
        bottom_right = (face.x + face.width, face.y + face.height)
        cv2.rectangle(output, top_left, bottom_right, color, 2)

        label = f"{face.name} ({face.similarity * 100:.1f}%)"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        label_top = max(0, face.y - text_height - baseline - 8)
        cv2.rectangle(
            output,
            (face.x, label_top),
            (face.x + text_width + 8, label_top + text_height + baseline + 8),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            output,
            label,
            (face.x + 4, label_top + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"Faces detected: {len(faces)}",
        (10, output.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    return output
