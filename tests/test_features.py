import numpy as np
import pytest
from src.features import extract_hog, extract_color_histogram, extract_lbp, extract_features

HOG_SIZE = 1764    # 7*7 blocks × 2*2 cells × 9 orientations
COLOR_SIZE = 96    # 3 channels × 32 bins
LBP_SIZE = 10      # P+2 uniform patterns for P=8
TOTAL = HOG_SIZE + COLOR_SIZE + LBP_SIZE  # 1870


def _img():
    return np.random.rand(64, 64, 3).astype(np.float32)


def test_hog_shape():
    assert extract_hog(_img()).shape == (HOG_SIZE,)


def test_color_histogram_shape():
    assert extract_color_histogram(_img()).shape == (COLOR_SIZE,)


def test_color_histogram_non_negative():
    feat = extract_color_histogram(_img())
    assert np.all(feat >= 0) and np.all(np.isfinite(feat))


def test_lbp_shape():
    assert extract_lbp(_img()).shape == (LBP_SIZE,)


def test_lbp_sums_to_one():
    feat = extract_lbp(_img())
    assert abs(feat.sum() - 1.0) < 1e-6


def test_extract_features_shape():
    imgs = np.random.rand(5, 64, 64, 3).astype(np.float32)
    assert extract_features(imgs).shape == (5, TOTAL)


def test_extract_features_finite():
    imgs = np.random.rand(3, 64, 64, 3).astype(np.float32)
    assert np.all(np.isfinite(extract_features(imgs)))
