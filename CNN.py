#!/usr/bin/env python3
"""Train and evaluate a configurable CNN on MNIST.

Highlights:
- Reproducible runs via seed control.
- Configurable model/training hyperparameters from the CLI.
- Optional validation split and early stopping.
- Optional model export in Keras format.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CNN on the MNIST handwritten digits dataset."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Training batch size."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Adam learning rate."
    )
    parser.add_argument(
        "--dropout", type=float, default=0.25, help="Dropout after flatten layer."
    )
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of training data used for validation (0.0 to 0.5).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early stopping patience in epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Global random seed for reproducibility."
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="Optional output path to save the trained model (e.g. model.keras).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be > 0")
    if not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be in [0, 1)")
    if not 0 <= args.validation_split <= 0.5:
        raise ValueError("--validation-split must be in [0.0, 0.5]")
    if args.patience < 0:
        raise ValueError("--patience must be >= 0")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_preprocess_data() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    train_images = np.expand_dims(train_images, -1)
    test_images = np.expand_dims(test_images, -1)

    train_labels = tf.keras.utils.to_categorical(train_labels, num_classes=10)
    test_labels = tf.keras.utils.to_categorical(test_labels, num_classes=10)

    return (train_images, train_labels), (test_images, test_labels)


def build_model(dropout: float, learning_rate: float) -> tf.keras.Model:
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            Flatten(),
            Dropout(dropout),
            Dense(128, activation="relu"),
            Dense(10, activation="softmax"),
        ]
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(args: argparse.Namespace) -> dict[str, float]:
    (train_images, train_labels), (test_images, test_labels) = load_and_preprocess_data()
    model = build_model(dropout=args.dropout, learning_rate=args.learning_rate)

    callbacks: list[tf.keras.callbacks.Callback] = []
    if args.patience > 0 and args.validation_split > 0:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
            )
        )

    model.fit(
        train_images,
        train_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)

    if args.save_model:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.save_model)

    return {"test_loss": float(test_loss), "test_accuracy": float(test_accuracy)}


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)

    metrics = train_and_evaluate(args)
    print(f"Test loss: {metrics['test_loss']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")


if __name__ == "__main__":
    main()
