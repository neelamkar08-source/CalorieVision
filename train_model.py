"""
train_model.py
--------------
Trains an Indian food image classification model using MobileNetV2 transfer
learning with TensorFlow/Keras.

Expected dataset directory layout:
    dataset/
      train/
        Biryani/
        Chapati/
        Dal/
        ...
      val/
        Biryani/
        ...
      test/
        Biryani/
        ...

Outputs:
    - model/calorie_vision_model.keras
    - model/class_names.json
    - model/evaluation_report.json
    - model/confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_SAVE_PATH = MODEL_DIR / "calorie_vision_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
REPORT_PATH = MODEL_DIR / "evaluation_report.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"

IMAGE_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE = 32
SEED = 42


def validate_dataset_structure(dataset_dir: Path) -> Tuple[Path, Path, Path]:
    """Verify that train, val, and test directories exist and contain class folders."""
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"

    for split_name, split_dir in [("train", train_dir), ("val", val_dir), ("test", test_dir)]:
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Missing '{split_name}' directory at {split_dir}. "
                "Please organise your dataset into dataset/train, dataset/val, and dataset/test."
            )
        class_folders = [p for p in split_dir.iterdir() if p.is_dir()]
        if len(class_folders) < 2:
            raise ValueError(
                f"Expected at least 2 food class folders in {split_dir}, found {len(class_folders)}. "
                "See README.md for dataset setup instructions."
            )
        image_count = sum(
            1
            for folder in class_folders
            for f in folder.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if image_count == 0:
            raise ValueError(
                f"No .jpg/.jpeg/.png images found inside {split_dir}. "
                "Add labelled food images before running train_model.py."
            )

    return train_dir, val_dir, test_dir


def load_datasets(
    train_dir: Path, val_dir: Path, test_dir: Path
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Load training, validation, and test datasets from directory structure."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=False,
    )

    class_names = list(train_ds.class_names)

    # Optimize input pipeline performance
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds, class_names


def build_mobilenetv2_model(num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build a MobileNetV2 transfer-learning classifier.

    Returns (full_model, base_model) so the base model can be unfrozen for
    optional fine-tuning.
    """
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze pretrained ImageNet weights initially

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="CalorieVision_MobileNetV2")
    return model, base_model


def evaluate_and_save_report(
    model: tf.keras.Model, test_ds: tf.data.Dataset, class_names: List[str]
) -> None:
    """Evaluate model on the test split and save metrics + confusion matrix."""
    y_true: List[int] = []
    y_pred: List[int] = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    cls_report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    report_payload = {
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": cls_report,
    }
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    print(f"Saved evaluation report to {REPORT_PATH}")

    # Save confusion matrix heatmap if matplotlib is installed
    try:
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            title="CalorieVision Confusion Matrix",
            ylabel="True Food Label",
            xlabel="Predicted Food Label",
        )
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )
        fig.tight_layout()
        fig.savefig(CONFUSION_MATRIX_PATH, dpi=150)
        plt.close(fig)
        print(f"Saved confusion matrix plot to {CONFUSION_MATRIX_PATH}")
    except ImportError:
        print("Matplotlib not installed; skipping confusion_matrix.png generation.")


def train(epochs: int = 12, fine_tune_epochs: int = 5) -> None:
    """Run transfer learning, optional fine-tuning, and test evaluation."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_dir, val_dir, test_dir = validate_dataset_structure(DATASET_DIR)

    train_ds, val_ds, test_ds, class_names = load_datasets(train_dir, val_dir, test_dir)
    print(f"Detected {len(class_names)} classes: {class_names}")

    with CLASS_NAMES_PATH.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    model, base_model = build_mobilenetv2_model(num_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_SAVE_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
        ),
    ]

    print("\n--- Phase 1: Training classification head ---")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    if fine_tune_epochs > 0:
        print("\n--- Phase 2: Fine-tuning top MobileNetV2 layers ---")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )

    # Load best saved checkpoint before final evaluation
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    evaluate_and_save_report(best_model, test_ds, class_names)
    print(f"\nTraining complete! Model saved at {MODEL_SAVE_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CalorieVision MobileNetV2 food classifier."
    )
    parser.add_argument("--epochs", type=int, default=12, help="Initial training epochs.")
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=5,
        help="Fine-tuning epochs (set 0 to skip).",
    )
    args = parser.parse_args()

    try:
        train(epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[Dataset Setup Required] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
