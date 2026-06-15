import cv2
import numpy as np
import pandas as pd
from pathlib import Path


def load_dataset(data_dir, img_size=(64, 64)):
    data_dir = Path(data_dir)
    train_dir = data_dir / "Train"
    images, labels = [], []
    for class_dir in sorted(train_dir.iterdir(), key=lambda p: int(p.name)):
        if not class_dir.is_dir():
            continue
        label = int(class_dir.name)
        for img_path in sorted(class_dir.glob("*.png")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, img_size).astype(np.float32) / 255.0
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)


def load_test(data_dir, img_size=(64, 64)):
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "Test.csv")
    images, labels = [], []
    for _, row in df.iterrows():
        img = cv2.imread(str(data_dir / row["Path"]))
        if img is None:
            continue
        img = cv2.resize(img, img_size).astype(np.float32) / 255.0
        images.append(img)
        labels.append(int(row["ClassId"]))
    return np.array(images), np.array(labels)
