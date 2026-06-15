import cv2
import numpy as np
import pytest
from src.train import train
from src.predict import predict_image


def _save_model(tmp_path, n_classes=5):
    rng = np.random.RandomState(0)
    X = rng.rand(n_classes * 20, 1870)
    y = np.repeat(np.arange(n_classes), 20)
    train(X, y, output_dir=tmp_path)


def test_predict_returns_class_and_confidence(tmp_path):
    _save_model(tmp_path)
    img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    img_path = tmp_path / "sign.png"
    cv2.imwrite(str(img_path), img)

    cls, conf = predict_image(str(img_path), model_dir=str(tmp_path))
    assert isinstance(cls, int)
    assert 0.0 <= conf <= 1.0


def test_predict_missing_image_raises(tmp_path):
    _save_model(tmp_path)
    with pytest.raises(FileNotFoundError):
        predict_image(str(tmp_path / "ghost.png"), model_dir=str(tmp_path))
