import argparse
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime

# Keep TensorFlow from consuming every available CPU thread during recognition.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import cv2
import numpy as np

from config import (
    DISPLAY_MAX_HEIGHT,
    DISPLAY_MAX_WIDTH,
    RECOGNITION_INTERVAL_SECONDS,
    RECOGNITION_MAX_HEIGHT,
    RECOGNITION_MAX_WIDTH,
    SCREENSHOTS_DIR,
    WINDOW_NAME,
)
from src.draw import draw_faces
from src.encoder import load_known_faces
from src.recognizer import RecognizedFace, recognize_faces


def resize_to_fit(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame
    return cv2.resize(
        frame,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def scale_faces(
    faces: list[RecognizedFace],
    scale_x: float,
    scale_y: float,
) -> list[RecognizedFace]:
    return [
        replace(
            face,
            x=round(face.x * scale_x),
            y=round(face.y * scale_y),
            width=round(face.width * scale_x),
            height=round(face.height * scale_y),
        )
        for face in faces
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time face recognition")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    return parser.parse_args()


def run(camera_index: int) -> None:
    known_faces = load_known_faces()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera with index {camera_index}.")

    recognized_faces = []
    recognition_future: Future | None = None
    last_recognition_time = 0.0
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-recognition")
    previous_time = time.time()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT)
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            display_frame = resize_to_fit(
                frame, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT
            )
            recognition_frame = resize_to_fit(
                frame, RECOGNITION_MAX_WIDTH, RECOGNITION_MAX_HEIGHT
            )
            current_time = time.monotonic()
            if recognition_future is not None and recognition_future.done():
                recognized_faces = recognition_future.result()
                recognition_future = None
            if (
                recognition_future is None
                and current_time - last_recognition_time
                >= RECOGNITION_INTERVAL_SECONDS
            ):
                recognition_future = executor.submit(
                    recognize_faces, recognition_frame.copy(), known_faces
                )
                last_recognition_time = current_time

            current_time = time.time()
            elapsed = current_time - previous_time
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            previous_time = current_time

            scale_x = display_frame.shape[1] / recognition_frame.shape[1]
            scale_y = display_frame.shape[0] / recognition_frame.shape[0]
            faces_to_draw = scale_faces(recognized_faces, scale_x, scale_y)
            output_frame = draw_faces(display_frame, faces_to_draw, fps)
            cv2.imshow(WINDOW_NAME, output_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                filename = datetime.now().strftime("screenshot_%Y%m%d_%H%M%S_%f.jpg")
                screenshot_path = SCREENSHOTS_DIR / filename
                if not cv2.imwrite(str(screenshot_path), output_frame):
                    raise OSError(f"Could not save screenshot to {screenshot_path}.")
                logging.info("Saved screenshot to %s", screenshot_path)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        executor.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args()
    run(args.camera)


if __name__ == "__main__":
    main()
