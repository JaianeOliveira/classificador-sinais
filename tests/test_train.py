import numpy as np
import pytest
from src.train import train, load_model


def _data(n=60, f=1870, c=3):
    rng = np.random.RandomState(42)
    X = rng.rand(n, f)
    y = np.repeat(np.arange(c), n // c)
    return X, y


def test_train_saves_artifacts(tmp_path):
    train(*_data(), output_dir=tmp_path)
    assert (tmp_path / "svm.joblib").exists()
    assert (tmp_path / "pca.joblib").exists()
    assert (tmp_path / "scaler.joblib").exists()


def test_train_returns_usable_objects(tmp_path):
    X, y = _data()
    svm, pca, scaler = train(X, y, output_dir=tmp_path)
    preds = svm.predict(scaler.transform(pca.transform(X)))
    assert preds.shape == (60,)


def test_load_model_same_predictions(tmp_path):
    X, y = _data()
    svm_o, pca_o, sc_o = train(X, y, output_dir=tmp_path)
    svm_l, pca_l, sc_l = load_model(tmp_path)
    preds_o = svm_o.predict(sc_o.transform(pca_o.transform(X)))
    preds_l = svm_l.predict(sc_l.transform(pca_l.transform(X)))
    np.testing.assert_array_equal(preds_o, preds_l)


def test_pca_reduces_dimensions(tmp_path):
    X, y = _data(f=1870)
    _, pca, _ = train(X, y, output_dir=tmp_path)
    assert pca.n_components_ < 1870
