import logging
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image
from pillow_heif import register_heif_opener
from tqdm import tqdm

from config import DETECTOR_BACKEND, KNOWN_FACES_DIR, MODEL_NAME


register_heif_opener()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}


def load_known_faces(
    known_faces_dir: Path = KNOWN_FACES_DIR,
) -> dict[str, np.ndarray]:
    if not known_faces_dir.is_dir():
        raise FileNotFoundError(
            f"Known-faces directory does not exist: {known_faces_dir}"
        )

    image_paths = sorted(
        path
        for path in known_faces_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(
            f"No supported face images found in {known_faces_dir}. "
            f"Add an image with one face (for example, ali.jpg)."
        )

    known_faces: dict[str, np.ndarray] = {}
    for image_path in tqdm(image_paths, desc="Loading known faces", unit="image"):
        name = image_path.stem.strip()
        if not name:
            raise ValueError(
                f"Image filename must include a person's name: {image_path}"
            )
        if name in known_faces:
            raise ValueError(
                f"More than one image has the name {name!r}; "
                "use unique filenames for each person."
            )

        try:
            with Image.open(image_path) as image:
                rgb_image = np.asarray(image.convert("RGB"))
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            representations = DeepFace.represent(
                img_path=bgr_image,
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True,
            )
            if len(representations) != 1:
                raise ValueError(
                    f"Expected exactly one face, found {len(representations)}."
                )
            known_faces[name] = np.asarray(
                representations[0]["embedding"], dtype=np.float32
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not encode known-face image {image_path}: {exc}"
            ) from exc

    logging.info("Loaded %d known face(s).", len(known_faces))
    return known_faces
