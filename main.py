import time
from pathlib import Path

import kagglehub

from src.preprocess import load_dataset, load_test
from src.features import extract_features
from src.train import train, load_model
from src.evaluate import evaluate

OUTPUT_DIR = Path("outputs")


def main():
    print("=" * 60)
    print("Classificador de Sinais de Trânsito — HOG + SVM")
    print("=" * 60)

    print("\n[0/5] Baixando dataset (usa cache se já baixou)...")
    data_dir = Path(kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"))
    print(f"  Dataset em: {data_dir}")

    model_exists = (OUTPUT_DIR / "svm.joblib").exists()

    if model_exists:
        print("\n[1-3/5] Modelo já treinado encontrado em outputs/ — pulando treino...")
        svm, pca, scaler = load_model(OUTPUT_DIR)
    else:
        t = time.time()
        print("\n[1/5] Carregando treinamento...")
        X_train, y_train = load_dataset(data_dir)
        print(f"  X_train={X_train.shape}  y_train={y_train.shape}  [{time.time()-t:.1f}s]")

        t = time.time()
        print("\n[2/5] Extraindo características (HOG + Cor + LBP)...")
        X_train_feat = extract_features(X_train)
        print(f"  features={X_train_feat.shape}  [{time.time()-t:.1f}s]")

        t = time.time()
        print("\n[3/5] Treinando SVM com PCA + StandardScaler...")
        svm, pca, scaler = train(X_train_feat, y_train, output_dir=OUTPUT_DIR)
        print(f"  Modelo salvo em {OUTPUT_DIR}/  [{time.time()-t:.1f}s]")

    t = time.time()
    print("\n[4/5] Carregando e processando teste...")
    X_test, y_test = load_test(data_dir)
    X_test_feat = extract_features(X_test)
    print(f"  X_test={X_test.shape}  features={X_test_feat.shape}  [{time.time()-t:.1f}s]")

    t = time.time()
    print("\n[5/5] Avaliando...")
    acc, _ = evaluate(svm, pca, scaler, X_test_feat, y_test, X_test, output_dir=OUTPUT_DIR)
    print(f"  [{time.time()-t:.1f}s]")

    print("\n" + "=" * 60)
    print(f"RESULTADO FINAL: {acc * 100:.2f}% de acurácia")
    print(f"Artefatos em: {OUTPUT_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
