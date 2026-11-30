"""Read CIFAR-10 stored as four separate local pickle files.

Only open pickle files you trust: the pickle format can execute code when loaded.
The training pipeline reads the two train files; the official test portion is
reserved for final evaluation and is not accessed during model selection.
"""

import pickle
from pathlib import Path

import numpy as np


TRAIN_IMAGES = "cifar10_train_images.pickle"
TRAIN_LABELS = "cifar10_train_labels.pickle"
TEST_IMAGES = "cifar10_test_images.pickle"
TEST_LABELS = "cifar10_test_labels.pickle"


def _unwrap(value, candidate_keys):
    if isinstance(value, dict):
        for key in candidate_keys:
            if key in value:
                return value[key]
        raise ValueError(f"Pickle contains a dictionary; expected one of: {candidate_keys}")
    return value


def normalize_images(value) -> np.ndarray:
    """Convert NHWC, NCHW or flattened CIFAR RGB arrays to uint8 NHWC."""
    value = _unwrap(value, ("images", "data", "x", "X"))
    images = np.asarray(value)
    if images.ndim == 2 and images.shape[1] == 3072:
        images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    elif images.ndim == 4 and images.shape[1:] == (3, 32, 32):
        images = images.transpose(0, 2, 3, 1)
    if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(
            f"Unexpected image shape {images.shape}; expected (N,32,32,3), "
            "(N,3,32,32), or (N,3072)"
        )
    if images.dtype != np.uint8:
        if not np.issubdtype(images.dtype, np.number) or not np.isfinite(images).all():
            raise ValueError(f"Image dtype {images.dtype} cannot be converted safely")
        minimum, maximum = images.min(), images.max()
        if minimum < 0 or maximum > 255:
            raise ValueError(f"Image pixel range [{minimum}, {maximum}] is invalid")
        if np.issubdtype(images.dtype, np.floating) and maximum <= 1:
            images = images * 255
        images = np.rint(images).astype(np.uint8)
    return np.ascontiguousarray(images)


def normalize_labels(value) -> np.ndarray:
    value = _unwrap(value, ("labels", "targets", "y", "Y"))
    labels = np.asarray(value)
    if labels.ndim == 2 and labels.shape[1] == 10:
        if not np.all((labels == 0) | (labels == 1)) or not np.all(labels.sum(axis=1) == 1):
            raise ValueError("Labels have 10 columns but are not valid one-hot vectors")
        labels = labels.argmax(axis=1)
    labels = labels.reshape(-1)
    if not np.issubdtype(labels.dtype, np.number) or not np.isfinite(labels).all():
        raise ValueError("Labels must contain numeric class indices")
    if not np.all(labels == np.floor(labels)) or not np.all((0 <= labels) & (labels < 10)):
        raise ValueError("Expected CIFAR-10 labels with integer values from 0 to 9")
    return labels.astype(np.int64, copy=False)


def load_train_pickles(data_dir: Path):
    data_dir = Path(data_dir)
    image_path = data_dir / TRAIN_IMAGES
    label_path = data_dir / TRAIN_LABELS
    missing = [str(p) for p in (image_path, label_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Local CIFAR-10 files not found: " + ", ".join(missing)
            + ". Place both train pickle files inside --data-dir. No download is attempted."
        )
    with image_path.open("rb") as file:
        raw_images = pickle.load(file)
    with label_path.open("rb") as file:
        raw_labels = pickle.load(file)
    images = normalize_images(raw_images)
    labels = normalize_labels(raw_labels)
    if len(images) != len(labels):
        raise ValueError(f"Images/labels count mismatch: {len(images)} != {len(labels)}")
    if len(images) != 50000:
        raise ValueError(f"Expected 50,000 CIFAR-10 training samples, got {len(images)}")
    return images, labels
