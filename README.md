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

For the OpenCV webcam window on Windows, remove DeepFace's headless OpenCV
variant after installation and restore the pinned GUI build:

```powershell
python -m pip uninstall -y opencv-contrib-python-headless
python -m pip install --force-reinstall --no-deps opencv-python==4.10.0.84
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

## Evaluate on LFW

The evaluator uses LFW's official development training pairs to select a
cosine-similarity threshold, then reports results on the separate development
test pairs. It does not fine-tune Facenet512. Download the
[LFW dataset from Kaggle](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset),
then install the pinned dependencies and run:

```powershell
python evaluate_lfw.py
```

By default, the script looks in KaggleHub's version 4 cache under your home
directory. If the dataset is elsewhere, provide the directory containing the
four `*DevTrain.csv`/`*DevTest.csv` pair files:

```powershell
python evaluate_lfw.py --dataset-dir "C:\path\to\lfw-dataset\versions\4"
```

The evaluator encodes each unique image once in memory. It writes the held-out
test metrics to `evaluation_results/metrics.json`, per-pair scores to
`test_pair_scores.csv`, and the confusion matrix, ROC curve, and score
distribution plots as PNG files. On a CPU, embedding the full set of 4,992
unique images can take around 20 minutes. The output folder is ignored by Git.
These results measure LFW pair verification and may not predict performance
on live webcam images. The LFW-selected threshold is reported for evaluation;
it does not automatically change the live app's threshold.

## Results

Evaluated the pretrained **Facenet512** model on LFW's official development
verification pairs on **2026-11-26**. The 2,200 development training pairs
(1,100 same-person and 1,100 different-person) were used to select the cosine
similarity threshold (**0.3603**) by balanced accuracy. The separate 1,000-pair
test split (500 same-person and 500 different-person) was used for the reported
metrics below. The model was not fine-tuned.

| Test metric | Result |
| --- | ---: |
| Accuracy | 94.9% |
| Balanced accuracy | 94.9% |
| ROC AUC | 0.989 |
| Precision (same person) | 95.2% |
| Recall (same person) | 94.6% |
| F1 (same person) | 94.9% |
| False acceptance rate (different people accepted as same) | 4.8% (24/500) |
| False rejection rate (same person rejected) | 5.4% (27/500) |

These are **LFW still-image pair-verification** results, not live webcam
identification accuracy. The chosen LFW threshold is for this benchmark and
does not replace the live app's configured threshold. Metrics are in
[`results/metrics.json`](results/metrics.json).

### Confusion matrix

Rows are actual pair labels; columns are predicted pair labels.

![LFW test confusion matrix](results/confusion_matrix.png)

### ROC curve

![LFW test ROC curve](results/roc_curve.png)

### Similarity score distributions

The dashed line is the threshold selected using the training split.

![LFW test similarity distributions](results/score_distribution.png)
