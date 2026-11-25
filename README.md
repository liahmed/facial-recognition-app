# Real-time Face Recognition

A webcam face-recognition demo built with Python, OpenCV, and DeepFace. Known
faces are encoded once at startup with the Facenet512 model. The live camera
frame is resized for display, and recognition runs asynchronously at a limited
interval on a smaller copy so the preview stays responsive. Faces are matched
using cosine similarity.

## Requirements

- Python 3.10 or later
- A webcam
- On Windows, a recent Microsoft Visual C++ runtime may be needed by TensorFlow.

The app tries DeepFace's OpenCV detector first (`DETECTOR_BACKEND = "opencv"`),
then falls back to RetinaFace if OpenCV finds no face. Frames where neither
detector finds a face are shown without a face box. DeepFace does not require
dlib for these backends; dlib and CMake are therefore not included as
dependencies.

## Install

From the project directory, create and activate a virtual environment:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

DeepFace downloads the Facenet512 model weights the first time the app runs.
That first launch needs an internet connection.

## Add known faces

1. Put a clear image containing exactly one face in `known_faces/`.
2. Name the file after the person, such as `ali.jpg` or `john.png`.
3. Use a unique filename stem for each person. Supported formats are JPG, JPEG,
   PNG, BMP, WebP, HEIC, and HEIF.

The filename stem becomes the displayed name. Images are encoded every time the
app starts, so restart the app after adding or replacing a photo.

## Run

```powershell
python main.py
```

Choose a different camera device index with `--camera`:

```powershell
python main.py --camera 1
```

Press **Q** to quit. Press **S** to save the currently displayed frame in
`screenshots/`. Known faces use a green box; unknown faces use a red box. The
label percentage is the cosine similarity to the closest known face, not a
calibrated probability. Adjust `SIMILARITY_THRESHOLD` in `config.py` to tune
the match threshold.
