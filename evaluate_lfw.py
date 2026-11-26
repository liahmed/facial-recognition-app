import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from deepface import DeepFace
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import MODEL_NAME
from src.recognizer import cosine_similarity


PAIR_FILES = {
    "train_same": "matchpairsDevTrain.csv",
    "train_different": "mismatchpairsDevTrain.csv",
    "test_same": "matchpairsDevTest.csv",
    "test_different": "mismatchpairsDevTest.csv",
}


@dataclass(frozen=True)
class FacePair:
    split: str
    image_a: Path
    image_b: Path
    is_same: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Facenet512 on the official LFW verification pairs."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "jessicali9530"
        / "lfw-dataset"
        / "versions"
        / "4",
        help="Directory containing LFW pair CSV files and the image folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "evaluation_results",
        help="Directory for metrics, pair scores, and plots.",
    )
    return parser.parse_args()


def locate_image_root(dataset_dir: Path, pairs: list[FacePair]) -> Path:
    if not pairs:
        raise ValueError("The LFW pair lists are empty.")
    first_image = pairs[0].image_a
    expected_name = first_image.parent.name
    expected_filename = first_image.name
    for candidate in dataset_dir.rglob(expected_filename):
        if candidate.parent.name == expected_name:
            return candidate.parent.parent
    raise FileNotFoundError(
        f"Could not locate LFW images under {dataset_dir}; "
        f"expected a file like {expected_name}/{expected_filename}."
    )


def read_pair_file(
    csv_path: Path,
    split: str,
    is_same: bool,
) -> list[FacePair]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Required LFW pair file is missing: {csv_path}")

    pairs: list[FacePair] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        expected_header = (
            ["name", "imagenum1", "imagenum2"]
            if is_same
            else ["name", "imagenum1", "name", "imagenum2"]
        )
        if header != expected_header:
            raise ValueError(f"Unexpected columns in {csv_path}: {header}")

        for row in reader:
            if len(row) != len(expected_header):
                raise ValueError(f"Malformed row in {csv_path}: {row}")
            if is_same:
                name_a = row[0]
                name_b = name_a
                image_number_a = row[1]
                image_number_b = row[2]
            else:
                name_a = row[0]
                name_b = row[2]
                image_number_a = row[1]
                image_number_b = row[3]
            pairs.append(
                FacePair(
                    split=split,
                    image_a=Path(name_a)
                    / f"{name_a}_{int(image_number_a):04d}.jpg",
                    image_b=Path(name_b)
                    / f"{name_b}_{int(image_number_b):04d}.jpg",
                    is_same=is_same,
                )
            )
    return pairs


def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    positive = labels == 1
    negative = labels == 0
    true_positive_rate = (
        float(np.mean(predictions[positive] == 1)) if np.any(positive) else 0.0
    )
    true_negative_rate = (
        float(np.mean(predictions[negative] == 0)) if np.any(negative) else 0.0
    )
    return (true_positive_rate + true_negative_rate) / 2.0


def select_threshold(
    train_labels: np.ndarray,
    train_scores: np.ndarray,
) -> float:
    unique_scores = np.unique(train_scores)
    if unique_scores.size == 0:
        raise ValueError("No training similarity scores are available.")

    thresholds = np.concatenate(
        (
            [np.nextafter(unique_scores[-1], np.inf)],
            (unique_scores[:-1] + unique_scores[1:]) / 2,
            [unique_scores[0]],
        )
    )
    best_threshold = float(thresholds[0])
    best_score = -1.0
    for threshold in thresholds:
        score = balanced_accuracy(train_labels, train_scores >= threshold)
        if score > best_score or (score == best_score and threshold > best_threshold):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def calculate_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = scores >= threshold
    actual_same = labels == 1
    true_positive = int(np.sum(predictions & actual_same))
    false_positive = int(np.sum(predictions & ~actual_same))
    true_negative = int(np.sum(~predictions & ~actual_same))
    false_negative = int(np.sum(~predictions & actual_same))

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    far = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    frr = (
        false_negative / (false_negative + true_positive)
        if false_negative + true_positive
        else 0.0
    )
    return {
        "pairs": int(labels.size),
        "threshold": float(threshold),
        "accuracy": float((true_positive + true_negative) / labels.size),
        "balanced_accuracy": balanced_accuracy(labels, predictions.astype(int)),
        "precision_same": float(precision),
        "recall_same": float(recall),
        "f1_same": float(f1),
        "false_accept_rate": float(far),
        "false_reject_rate": float(frr),
        "true_accepts": true_positive,
        "false_accepts": false_positive,
        "true_rejects": true_negative,
        "false_rejects": false_negative,
    }


def roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    thresholds = np.concatenate(([np.inf], np.sort(np.unique(scores))[::-1]))
    positives = labels == 1
    negatives = labels == 0
    tprs = np.array(
        [np.mean(scores[positives] >= threshold) for threshold in thresholds]
    )
    fprs = np.array(
        [np.mean(scores[negatives] >= threshold) for threshold in thresholds]
    )
    order = np.argsort(fprs)
    auc = float(np.trapz(tprs[order], fprs[order]))
    return fprs, tprs, auc


def encode_images(
    image_root: Path,
    pairs: list[FacePair],
) -> dict[Path, np.ndarray]:
    image_paths = sorted(
        {
            image_root / relative_path
            for pair in pairs
            for relative_path in (pair.image_a, pair.image_b)
        }
    )
    embeddings: dict[Path, np.ndarray] = {}
    for path in tqdm(image_paths, desc="Encoding unique LFW faces", unit="image"):
        if not path.is_file():
            raise FileNotFoundError(f"LFW pair references a missing image: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"OpenCV could not read LFW image: {path}")
        representations = DeepFace.represent(
            img_path=image,
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
        )
        if not representations:
            raise RuntimeError(f"DeepFace returned no embedding for {path}")
        embeddings[path] = np.asarray(
            representations[0]["embedding"], dtype=np.float32
        )
    return embeddings


def score_pairs(
    pairs: list[FacePair],
    image_root: Path,
    embeddings: dict[Path, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.fromiter((pair.is_same for pair in pairs), dtype=np.int8)
    scores = np.fromiter(
        (
            cosine_similarity(
                embeddings[image_root / pair.image_a],
                embeddings[image_root / pair.image_b],
            )
            for pair in pairs
        ),
        dtype=np.float32,
    )
    return labels, scores


def save_confusion_matrix(
    metrics: dict[str, float | int],
    output_path: Path,
) -> None:
    matrix = np.array(
        [
            [metrics["true_rejects"], metrics["false_accepts"]],
            [metrics["false_rejects"], metrics["true_accepts"]],
        ]
    )
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of pairs")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Different", "Same"],
        yticklabels=["Different", "Same"],
        xlabel="Predicted pair type",
        ylabel="Actual pair type",
        title="LFW test confusion matrix",
    )
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    auc: float,
    output_path: Path,
) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False acceptance rate",
        ylabel="True acceptance rate",
        title="LFW test ROC curve",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_score_distribution(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.hist(scores[labels == 1], bins=30, alpha=0.65, label="Same person")
    axis.hist(scores[labels == 0], bins=30, alpha=0.65, label="Different people")
    axis.axvline(
        threshold,
        color="black",
        linestyle="--",
        label=f"Train-selected threshold = {threshold:.3f}",
    )
    axis.set(
        xlabel="Cosine similarity",
        ylabel="Number of pairs",
        title="LFW test similarity distributions",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[FacePair] = []
    for split, filename in PAIR_FILES.items():
        pairs.extend(
            read_pair_file(
                dataset_dir / filename,
                split=split,
                is_same=split.endswith("_same"),
            )
        )
    image_root = locate_image_root(dataset_dir, pairs)
    logging.info("LFW images: %s", image_root)
    logging.info(
        "Pairs: %d train and %d test",
        sum(pair.split.startswith("train") for pair in pairs),
        sum(pair.split.startswith("test") for pair in pairs),
    )

    embeddings = encode_images(image_root, pairs)
    train_pairs = [pair for pair in pairs if pair.split.startswith("train")]
    test_pairs = [pair for pair in pairs if pair.split.startswith("test")]
    train_labels, train_scores = score_pairs(train_pairs, image_root, embeddings)
    test_labels, test_scores = score_pairs(test_pairs, image_root, embeddings)

    threshold = select_threshold(train_labels, train_scores)
    test_metrics = calculate_metrics(test_labels, test_scores, threshold)
    _, _, test_auc = roc_curve(test_labels, test_scores)
    test_metrics["roc_auc"] = test_auc
    test_metrics["train_pairs"] = int(train_labels.size)
    test_metrics["train_balanced_accuracy_at_threshold"] = balanced_accuracy(
        train_labels, (train_scores >= threshold).astype(int)
    )

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=2)

    with (output_dir / "test_pair_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["pair_id", "actual_same", "cosine_similarity", "predicted_same"])
        for pair_id, (label, score) in enumerate(zip(test_labels, test_scores), start=1):
            writer.writerow(
                [pair_id, int(label), f"{score:.8f}", int(score >= threshold)]
            )

    save_confusion_matrix(test_metrics, output_dir / "confusion_matrix.png")
    save_roc_curve(test_labels, test_scores, test_auc, output_dir / "roc_curve.png")
    save_score_distribution(
        test_labels,
        test_scores,
        threshold,
        output_dir / "score_distribution.png",
    )
    logging.info("Test results (threshold %.4f):", threshold)
    for key, value in test_metrics.items():
        logging.info("  %s: %s", key, value)
    logging.info("Saved evaluation results to %s", output_dir)


if __name__ == "__main__":
    main()
