import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score
)


def evaluate(svm, pca, scaler, X_features, y_test, images, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    y_pred = svm.predict(scaler.transform(pca.transform(X_features)))
    acc = accuracy_score(y_test, y_pred)

    print(f"Acurácia geral: {acc:.4f} ({acc * 100:.2f}%)")
    print(classification_report(y_test, y_pred, zero_division=0))

    _confusion_matrix(y_test, y_pred, output_dir)
    _per_class_accuracy(y_test, y_pred, output_dir)
    _error_analysis(images, y_test, y_pred, output_dir)

    return acc, y_pred


def _confusion_matrix(y_test, y_pred, output_dir):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(cm, annot=False, cmap='Blues', ax=ax)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusão")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


def _per_class_accuracy(y_test, y_pred, output_dir):
    classes = np.unique(y_test)
    accs = [(y_pred[y_test == c] == c).mean() for c in classes]
    order = np.argsort(accs)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(range(len(classes)), [accs[i] for i in order])
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([classes[i] for i in order], rotation=90)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Acurácia")
    ax.set_title("Acurácia por Classe (crescente)")
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


def _error_analysis(images, y_test, y_pred, output_dir, n_worst=5, n_examples=5):
    classes = np.unique(y_test)
    f1 = f1_score(y_test, y_pred, average=None, labels=classes, zero_division=0)
    worst = classes[np.argsort(f1)[:n_worst]]

    fig, axes = plt.subplots(n_worst, n_examples, figsize=(n_examples * 3, n_worst * 3))
    for row, cls in enumerate(worst):
        wrong = np.where((y_test == cls) & (y_pred != cls))[0]
        for col in range(n_examples):
            ax = axes[row, col]
            if col < len(wrong):
                idx = wrong[col]
                rgb = cv2.cvtColor(
                    (images[idx] * 255).astype(np.uint8), cv2.COLOR_BGR2RGB
                )
                ax.imshow(rgb)
                ax.set_title(f"Real:{cls}\nPred:{y_pred[idx]}", fontsize=8)
            ax.axis('off')

    plt.suptitle("Análise de Erros — 5 Classes com Menor F1", fontsize=12)
    plt.tight_layout()
    fig.savefig(output_dir / "error_analysis.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
