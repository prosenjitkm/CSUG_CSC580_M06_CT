"""
CSC580 CTA6 Option 1
Implementation of CIFAR-10 with CNNs Using TensorFlow

This script trains a Convolutional Neural Network (CNN) on the CIFAR-10 dataset.
It saves model-veracity outputs that can be used in the accompanying Word report:
- training history plot
- confusion matrix
- sample predictions
- misclassified examples
- classification report
- metrics JSON
- trained Keras model

Run:
    py -3.12 main.py --epochs 25 --batch-size 64

If training is slow on your computer, try:
    py -3.12 main.py --epochs 10 --batch-size 64

Quick pipeline check:
    py -3.12 main.py --epochs 1 --synthetic-data --train-limit 1000 --test-limit 200 --output-dir smoke_outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

plt.switch_backend("Agg")

LOGGER = logging.getLogger("cifar10_cnn")


CLASS_NAMES: List[str] = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def setup_logging(output_dir: Path, log_level: str, log_file: str) -> None:
    """Configure console and file logging for the full training pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / log_file

    LOGGER.setLevel(getattr(logging, log_level.upper()))
    LOGGER.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(getattr(logging, log_level.upper()))

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    LOGGER.addHandler(console_handler)
    LOGGER.addHandler(file_handler)
    LOGGER.info("Logging initialized. Detailed log file: %s", log_path.resolve())


def set_reproducibility(seed: int) -> None:
    """Set seeds for repeatable training as much as possible."""
    LOGGER.debug("Setting Python, NumPy, and TensorFlow random seeds to %s.", seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_prepare_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 and normalize pixel values to the 0-1 range."""
    LOGGER.info("Downloading/loading CIFAR-10 from tf.keras.datasets.")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    LOGGER.debug("Raw training shape: %s; raw test shape: %s.", x_train.shape, x_test.shape)

    # Step 1: Normalize RGB pixel values from [0, 255] to [0, 1].
    # Neural networks train more reliably when input features are on a small,
    # consistent scale instead of raw 8-bit image values.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Step 2: Flatten labels from shape (n, 1) to (n,) because sparse
    # categorical cross-entropy expects integer class ids in a 1-D array.
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)
    LOGGER.info("CIFAR-10 loaded and normalized.")
    return x_train, y_train, x_test, y_test


def load_synthetic_data(
    train_size: int,
    test_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create CIFAR-10-shaped synthetic data for fast pipeline verification only."""
    LOGGER.warning("Using synthetic data. This verifies the code path but is not assignment evidence.")
    LOGGER.debug("Synthetic training size: %s; synthetic test size: %s.", train_size, test_size)
    rng = np.random.default_rng(seed)

    # Step 1: Generate random image tensors with the same 32x32x3 shape as CIFAR-10.
    x_train = rng.random((train_size, 32, 32, 3), dtype=np.float32)
    y_train = np.arange(train_size, dtype=np.int64) % len(CLASS_NAMES)
    x_test = rng.random((test_size, 32, 32, 3), dtype=np.float32)
    y_test = np.arange(test_size, dtype=np.int64) % len(CLASS_NAMES)

    # Step 2: Shuffle labels so the smoke test exercises all reporting code.
    rng.shuffle(y_train)
    rng.shuffle(y_test)
    return x_train, y_train, x_test, y_test


def limit_dataset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    train_limit: int | None,
    test_limit: int | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optionally shrink the dataset for a fast end-to-end smoke test."""
    if train_limit is not None:
        LOGGER.info("Limiting training set to the first %s images.", train_limit)
        x_train = x_train[:train_limit]
        y_train = y_train[:train_limit]
    if test_limit is not None:
        LOGGER.info("Limiting test set to the first %s images.", test_limit)
        x_test = x_test[:test_limit]
        y_test = y_test[:test_limit]
    return x_train, y_train, x_test, y_test


def build_model(input_shape: Tuple[int, int, int] = (32, 32, 3), num_classes: int = 10) -> tf.keras.Model:
    """Build a compact CNN for CIFAR-10 classification."""
    LOGGER.info("Building CNN model with input shape %s and %s output classes.", input_shape, num_classes)

    # Step 1: Data augmentation makes training images vary slightly each epoch.
    # This can improve generalization because the model sees flipped, rotated,
    # and zoomed versions of the training images.
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
        ],
        name="data_augmentation",
    )

    inputs = tf.keras.Input(shape=input_shape)
    x = data_augmentation(inputs)

    # Step 2: First convolution block learns simple low-level features such as
    # edges, corners, and color contrasts.
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    # Step 3: Second convolution block learns more detailed image patterns.
    # Max pooling reduces spatial size, while dropout reduces overfitting.
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.30)(x)

    # Step 4: Third convolution block learns higher-level object features.
    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.40)(x)

    # Step 5: Dense layers convert learned image features into class probabilities.
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.50)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cifar10_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    LOGGER.info("Model compiled with Adam optimizer and sparse categorical cross-entropy loss.")
    return model


def save_model_summary(model: tf.keras.Model, output_dir: Path) -> None:
    """Save the Keras model summary as a text file."""
    lines: List[str] = []
    model.summary(print_fn=lambda x: lines.append(x))
    summary_path = output_dir / "model_summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved model architecture summary to %s.", summary_path)


def save_dataset_summary(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
    dataset_name: str,
) -> None:
    """Save dataset shape and class distribution evidence for the report."""
    LOGGER.info("Saving dataset summary and class counts.")
    summary = {
        "dataset": dataset_name,
        "image_shape": list(x_train.shape[1:]),
        "pixel_range_after_normalization": [float(x_train.min()), float(x_train.max())],
        "training_images": int(len(x_train)),
        "testing_images": int(len(x_test)),
        "classes": CLASS_NAMES,
        "training_class_counts": {
            CLASS_NAMES[class_id]: int(np.sum(y_train == class_id))
            for class_id in range(len(CLASS_NAMES))
        },
        "testing_class_counts": {
            CLASS_NAMES[class_id]: int(np.sum(y_test == class_id))
            for class_id in range(len(CLASS_NAMES))
        },
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.debug("Dataset summary: %s", json.dumps(summary))
    LOGGER.info("Saved dataset summary to %s.", summary_path)


def plot_training_history(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    """Save accuracy/loss curves."""
    LOGGER.info("Saving training history JSON and training curve plots.")
    hist = history.history
    history_json = {key: [float(value) for value in values] for key, values in hist.items()}
    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history_json, indent=2), encoding="utf-8")

    # Step 1: Plot training vs. validation accuracy to show learning progress.
    plt.figure(figsize=(8, 5))
    plt.plot(hist.get("accuracy", []), label="Training Accuracy")
    plt.plot(hist.get("val_accuracy", []), label="Validation Accuracy")
    plt.title("CIFAR-10 CNN Accuracy by Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    accuracy_path = output_dir / "training_accuracy.png"
    plt.savefig(accuracy_path, dpi=150)
    plt.close()

    # Step 2: Plot training vs. validation loss to show error reduction and
    # possible overfitting if validation loss rises while training loss falls.
    plt.figure(figsize=(8, 5))
    plt.plot(hist.get("loss", []), label="Training Loss")
    plt.plot(hist.get("val_loss", []), label="Validation Loss")
    plt.title("CIFAR-10 CNN Loss by Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = output_dir / "training_loss.png"
    plt.savefig(loss_path, dpi=150)
    plt.close()
    LOGGER.info("Saved training history to %s, %s, and %s.", history_path, accuracy_path, loss_path)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path) -> np.ndarray:
    """Create and save a confusion matrix heatmap."""
    LOGGER.info("Creating confusion matrix for class-by-class error analysis.")
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(CLASS_NAMES)).numpy()

    # The confusion matrix shows which true classes are most often mistaken for
    # which predicted classes, making it a strong veracity artifact for the paper.
    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix - CIFAR-10 CNN")
    plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(tick_marks, CLASS_NAMES)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    matrix_path = output_dir / "confusion_matrix.png"
    plt.savefig(matrix_path, dpi=150)
    plt.close()
    LOGGER.info("Saved confusion matrix to %s.", matrix_path)
    return cm


def plot_sample_predictions(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
    file_name: str = "sample_predictions.png",
    misclassified_only: bool = False,
) -> None:
    """Save a grid of prediction examples."""
    if misclassified_only:
        LOGGER.info("Selecting misclassified examples for visual review.")
        candidate_indices = np.where(y_test != y_pred)[0]
        if len(candidate_indices) == 0:
            LOGGER.info("No misclassified examples found; skipping %s.", file_name)
            return
    else:
        LOGGER.info("Selecting sample predictions for visual review.")
        candidate_indices = np.arange(len(y_test))

    # A fixed random generator makes the visual examples reproducible.
    rng = np.random.default_rng(42)
    chosen = rng.choice(candidate_indices, size=min(16, len(candidate_indices)), replace=False)

    plt.figure(figsize=(10, 10))
    for i, idx in enumerate(chosen):
        plt.subplot(4, 4, i + 1)
        plt.imshow(x_test[idx])
        truth = CLASS_NAMES[int(y_test[idx])]
        pred = CLASS_NAMES[int(y_pred[idx])]
        title = f"T: {truth}\nP: {pred}"
        plt.title(title, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    predictions_path = output_dir / file_name
    plt.savefig(predictions_path, dpi=150)
    plt.close()
    LOGGER.info("Saved prediction image grid to %s.", predictions_path)


def make_classification_text(y_test: np.ndarray, y_pred: np.ndarray, output_dir: Path) -> Dict[str, float]:
    """Save a NumPy-based classification report and calculate per-class accuracy."""
    LOGGER.info("Calculating per-class accuracy and classification report.")
    per_class_accuracy: Dict[str, float] = {}
    report_rows: List[Tuple[str, float, float, float, int, float]] = []

    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = y_test == class_id
        support = int(np.sum(mask))
        true_positive = int(np.sum((y_test == class_id) & (y_pred == class_id)))
        false_positive = int(np.sum((y_test != class_id) & (y_pred == class_id)))
        false_negative = int(np.sum((y_test == class_id) & (y_pred != class_id)))

        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        class_accuracy = true_positive / support if support else 0.0

        per_class_accuracy[class_name] = float(class_accuracy)
        report_rows.append((class_name, precision, recall, f1_score, support, class_accuracy))
        LOGGER.debug("Per-class accuracy for %s: %.4f", class_name, per_class_accuracy[class_name])

    total_support = int(len(y_test))
    accuracy = float(np.mean(y_pred == y_test)) if total_support else 0.0
    macro_precision = float(np.mean([row[1] for row in report_rows]))
    macro_recall = float(np.mean([row[2] for row in report_rows]))
    macro_f1 = float(np.mean([row[3] for row in report_rows]))

    lines = [
        "Classification Report - CIFAR-10 CNN",
        "",
        f"{'class':<12}{'precision':>12}{'recall':>12}{'f1-score':>12}{'support':>10}{'accuracy':>12}",
    ]
    for class_name, precision, recall, f1_score, support, class_accuracy in report_rows:
        lines.append(
            f"{class_name:<12}{precision:>12.4f}{recall:>12.4f}"
            f"{f1_score:>12.4f}{support:>10d}{class_accuracy:>12.4f}"
        )
    lines.extend(
        [
            "",
            f"{'overall accuracy':<12}{'':>12}{'':>12}{accuracy:>12.4f}{total_support:>10d}",
            f"{'macro avg':<12}{macro_precision:>12.4f}{macro_recall:>12.4f}{macro_f1:>12.4f}{total_support:>10d}",
        ]
    )
    report = "\n".join(lines)

    report_path = output_dir / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    LOGGER.info("Saved classification report to %s.", report_path)
    return per_class_accuracy


def validate_args(args: argparse.Namespace) -> None:
    """Fail early for argument combinations that cannot produce meaningful outputs."""
    LOGGER.debug("Validating command-line arguments: %s", vars(args))
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.train_limit is not None and args.train_limit < 20:
        raise ValueError("--train-limit must be at least 20 when provided.")
    if args.test_limit is not None and args.test_limit < 10:
        raise ValueError("--test-limit must be at least 10 when provided.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN on CIFAR-10 using TensorFlow/Keras.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default="cifar10_outputs", help="Folder for saved outputs.")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional number of training images to use.")
    parser.add_argument("--test-limit", type=int, default=None, help="Optional number of test images to use.")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-file", type=str, default="training_run.log", help="Detailed log file saved in output-dir.")
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="Use generated CIFAR-10-shaped data for a quick pipeline check only.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    setup_logging(output_dir, args.log_level, args.log_file)
    validate_args(args)

    # Flow step 1: Make runs reproducible and prepare the output directory.
    set_reproducibility(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Starting CIFAR-10 CNN pipeline.")
    LOGGER.info("TensorFlow version: %s", tf.__version__)
    LOGGER.info("Run configuration: %s", vars(args))

    # Flow step 2: Load the image dataset. The default path uses real CIFAR-10;
    # synthetic data is only for quick code verification.
    if args.synthetic_data:
        LOGGER.info("Loading synthetic CIFAR-10-shaped data for pipeline verification.")
        train_size = args.train_limit if args.train_limit is not None else 1000
        test_size = args.test_limit if args.test_limit is not None else 200
        x_train, y_train, x_test, y_test = load_synthetic_data(train_size, test_size, args.seed)
        dataset_name = "Synthetic CIFAR-10-shaped smoke-test data"
    else:
        LOGGER.info("Loading and preparing CIFAR-10 data.")
        x_train, y_train, x_test, y_test = load_and_prepare_data()
        x_train, y_train, x_test, y_test = limit_dataset(
            x_train,
            y_train,
            x_test,
            y_test,
            args.train_limit,
            args.test_limit,
        )
        dataset_name = "CIFAR-10"

    LOGGER.info("Training data shape: %s", x_train.shape)
    LOGGER.info("Testing data shape: %s", x_test.shape)

    # Flow step 3: Save dataset evidence before training. These files support
    # the written model-veracity analysis.
    save_dataset_summary(x_train, y_train, x_test, y_test, output_dir, dataset_name)

    # Flow step 4: Build and document the CNN architecture.
    model = build_model(input_shape=x_train.shape[1:], num_classes=len(CLASS_NAMES))
    save_model_summary(model, output_dir)

    # Flow step 5: Configure training controls.
    # ModelCheckpoint saves the best validation model, EarlyStopping avoids
    # unnecessary epochs, ReduceLROnPlateau lowers the learning rate when needed,
    # and CSVLogger writes per-epoch metrics to a spreadsheet-friendly file.
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=output_dir / "best_cifar10_cnn.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "training_log.csv"),
    ]

    # Flow step 6: Train with a 10% validation split so the model is monitored
    # on images it is not directly optimizing against.
    LOGGER.info("Training CNN model for up to %s epochs.", args.epochs)
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.10,
        callbacks=callbacks,
        verbose=2,
    )
    LOGGER.info("Training finished after %s epoch(s).", len(history.history.get("loss", [])))

    # Flow step 7: Evaluate the trained model on the held-out test set.
    LOGGER.info("Evaluating trained model on the test set.")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    correct = int(np.sum(y_pred == y_test))
    incorrect = int(np.sum(y_pred != y_test))
    LOGGER.info("Test accuracy: %.4f; test loss: %.4f.", test_accuracy, test_loss)
    LOGGER.info("Correct predictions: %s; incorrect predictions: %s.", correct, incorrect)

    # Flow step 8: Generate veracity artifacts for the paper: confusion matrix,
    # training plots, prediction grids, classification report, and metrics JSON.
    cm = plot_confusion_matrix(y_test, y_pred, output_dir)
    plot_training_history(history, output_dir)
    plot_sample_predictions(x_test, y_test, y_pred, output_dir, "sample_predictions.png")
    plot_sample_predictions(x_test, y_test, y_pred, output_dir, "misclassified_examples.png", misclassified_only=True)
    per_class_accuracy = make_classification_text(y_test, y_pred, output_dir)

    final_model_path = output_dir / "final_cifar10_cnn.keras"
    model.save(final_model_path)
    LOGGER.info("Saved final trained model to %s.", final_model_path)

    metrics = {
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "train_limit": args.train_limit,
        "test_limit": args.test_limit,
        "synthetic_data": args.synthetic_data,
        "dataset": dataset_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "total_test_images": int(len(y_test)),
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": cm.tolist(),
        "saved_model": str(final_model_path),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    LOGGER.info("Saved final metrics to %s.", metrics_path)

    LOGGER.info("Training complete.")
    LOGGER.info("Outputs saved to: %s", output_dir.resolve())


if __name__ == "__main__":
    main()
