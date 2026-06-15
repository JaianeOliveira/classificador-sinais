import numpy as np
import pytest
from src.evaluate import evaluate


def _data(n_classes=5, n_per_class=20):
    rng = np.random.RandomState(0)
    n = n_classes * n_per_class
    images = rng.rand(n, 64, 64, 3).astype(np.float32)
    X_feat = rng.rand(n, 200)
    y = np.repeat(np.arange(n_classes), n_per_class)
    return images, X_feat, y


class _FakeSVM:
    def predict(self, X):
        return np.random.RandomState(7).randint(0, 5, X.shape[0])


class _FakePCA:
    def transform(self, X):
        return X


class _FakeScaler:
    def transform(self, X):
        return X


def test_evaluate_accuracy_range(tmp_path):
    images, X, y = _data()
    acc, _ = evaluate(_FakeSVM(), _FakePCA(), _FakeScaler(), X, y, images, output_dir=tmp_path)
    assert 0.0 <= acc <= 1.0


def test_evaluate_pred_shape(tmp_path):
    images, X, y = _data()
    _, y_pred = evaluate(_FakeSVM(), _FakePCA(), _FakeScaler(), X, y, images, output_dir=tmp_path)
    assert y_pred.shape == y.shape


def test_evaluate_saves_confusion_matrix(tmp_path):
    images, X, y = _data()
    evaluate(_FakeSVM(), _FakePCA(), _FakeScaler(), X, y, images, output_dir=tmp_path)
    assert (tmp_path / "confusion_matrix.png").exists()


def test_evaluate_saves_per_class_accuracy(tmp_path):
    images, X, y = _data()
    evaluate(_FakeSVM(), _FakePCA(), _FakeScaler(), X, y, images, output_dir=tmp_path)
    assert (tmp_path / "per_class_accuracy.png").exists()


def test_evaluate_saves_error_analysis(tmp_path):
    images, X, y = _data()
    evaluate(_FakeSVM(), _FakePCA(), _FakeScaler(), X, y, images, output_dir=tmp_path)
    assert (tmp_path / "error_analysis.png").exists()
