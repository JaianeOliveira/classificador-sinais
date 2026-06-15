import joblib
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train(X_train, y_train, output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_train)
    print(f"  PCA: {X_train.shape[1]} → {X_pca.shape[1]} dimensões")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pca)

    base_svm = SVC(kernel='rbf', C=10, gamma='scale',
                   decision_function_shape='ovr', random_state=42)
    svm = CalibratedClassifierCV(base_svm, ensemble=False)
    svm.fit(X_scaled, y_train)

    joblib.dump(pca,    output_dir / "pca.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(svm,    output_dir / "svm.joblib")

    return svm, pca, scaler


def load_model(output_dir="outputs"):
    output_dir = Path(output_dir)
    return (
        joblib.load(output_dir / "svm.joblib"),
        joblib.load(output_dir / "pca.joblib"),
        joblib.load(output_dir / "scaler.joblib"),
    )
