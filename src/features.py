import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern


def extract_hog(image):
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm='L2-Hys')


def extract_color_histogram(image):
    hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    h = cv2.normalize(cv2.calcHist([hsv], [0], None, [32], [0, 180]), None).flatten()
    s = cv2.normalize(cv2.calcHist([hsv], [1], None, [32], [0, 256]), None).flatten()
    v = cv2.normalize(cv2.calcHist([hsv], [2], None, [32], [0, 256]), None).flatten()
    return np.concatenate([h, s, v])


def extract_lbp(image):
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    return hist.astype(np.float64)


def _extract_one(img):
    return np.concatenate([extract_hog(img), extract_color_histogram(img), extract_lbp(img)])


def extract_features(images):
    results = Parallel(n_jobs=-1)(delayed(_extract_one)(img) for img in images)
    return np.array(results)
