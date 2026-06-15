import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from src.features import extract_features


def predict_image(image_path, model_dir="outputs"):
    model_dir = Path(model_dir)
    svm    = joblib.load(model_dir / "svm.joblib")
    pca    = joblib.load(model_dir / "pca.joblib")
    scaler = joblib.load(model_dir / "scaler.joblib")

    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {img_path}")

    img = cv2.imread(str(img_path))
    img_norm = cv2.resize(img, (64, 64)).astype(np.float32) / 255.0

    X_feat   = extract_features([img_norm])
    X_pca    = pca.transform(X_feat)
    X_scaled = scaler.transform(X_pca)

    pred_class = int(svm.predict(X_scaled)[0])
    proba      = svm.predict_proba(X_scaled)[0]
    class_idx  = list(svm.classes_).index(pred_class)
    confidence = float(proba[class_idx])

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(6, 5))
    plt.imshow(img_rgb)
    plt.title(f"Classe: {pred_class}  |  Confiança: {confidence:.2%}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    return pred_class, confidence
