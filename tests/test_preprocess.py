import cv2
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from src.preprocess import load_dataset, load_test


def _make_train(tmp_path, n_classes=3, n_per_class=4):
    train_dir = tmp_path / "Train"
    for cls in range(n_classes):
        cls_dir = train_dir / str(cls)
        cls_dir.mkdir(parents=True)
        for i in range(n_per_class):
            img = np.random.randint(0, 255, (32, 40, 3), dtype=np.uint8)
            cv2.imwrite(str(cls_dir / f"{i:05d}.png"), img)
    return tmp_path


def _make_test(tmp_path, n_samples=6):
    test_dir = tmp_path / "Test"
    test_dir.mkdir(parents=True)
    rows = []
    for i in range(n_samples):
        img = np.random.randint(0, 255, (28, 30, 3), dtype=np.uint8)
        fname = f"{i:05d}.png"
        cv2.imwrite(str(test_dir / fname), img)
        rows.append({
            "Width": 30, "Height": 28,
            "Roi.X1": 0, "Roi.Y1": 0, "Roi.X2": 30, "Roi.Y2": 28,
            "ClassId": i % 3,
            "Path": f"Test/{fname}",
        })
    pd.DataFrame(rows).to_csv(tmp_path / "Test.csv", index=False)
    return tmp_path


def test_load_dataset_shape(tmp_path):
    data_dir = _make_train(tmp_path, n_classes=3, n_per_class=4)
    X, y = load_dataset(data_dir, img_size=(64, 64))
    assert X.shape == (12, 64, 64, 3)
    assert y.shape == (12,)


def test_load_dataset_normalized(tmp_path):
    data_dir = _make_train(tmp_path, n_classes=2, n_per_class=3)
    X, y = load_dataset(data_dir, img_size=(64, 64))
    assert X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0


def test_load_dataset_labels(tmp_path):
    data_dir = _make_train(tmp_path, n_classes=3, n_per_class=2)
    _, y = load_dataset(data_dir, img_size=(64, 64))
    assert set(y.tolist()) == {0, 1, 2}


def test_load_test_shape(tmp_path):
    data_dir = _make_test(tmp_path, n_samples=6)
    X, y = load_test(data_dir, img_size=(64, 64))
    assert X.shape == (6, 64, 64, 3)
    assert y.shape == (6,)


def test_load_test_normalized(tmp_path):
    data_dir = _make_test(tmp_path, n_samples=4)
    X, y = load_test(data_dir, img_size=(64, 64))
    assert X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0
