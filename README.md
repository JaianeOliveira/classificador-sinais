# Classificador de Sinais de Trânsito — HOG + SVM

Classificação de sinais de trânsito usando técnicas clássicas de visão computacional (sem redes neurais). Dataset: GTSRB, 43 classes, ~50.000 imagens.

## Dataset

Baixe o [GTSRB no Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) e extraia em `data/`:

```
data/
  Train/
    0/ ... 42/
  Test/
    *.png
  Test.csv
```

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Execução

```bash
# Pipeline completo (treino + avaliação)
python main.py

# Inferência em imagem avulsa
python -c "from src.predict import predict_image; predict_image('data/Test/00000.png')"

# Testes unitários (sem dataset)
pytest tests/ -v
```

## Descritores de características

| Descritor | Dimensão | O que captura |
|-----------|----------|---------------|
| HOG | 1764 | Bordas e gradientes → discrimina forma geométrica (triângulo, círculo, octógono) |
| Histograma HSV | 96 | Distribuição de cor → discrimina por cor dominante (vermelho, azul, amarelo) |
| LBP | 10 | Textura local → diferencia detalhes internos do símbolo |
| **Total → PCA (95%)** | **~200** | Redução sem perda relevante de informação |

**HOG** é o descritor mais discriminativo: capta bordas orientadas que definem a forma geométrica de cada categoria (triângulos de advertência vs. círculos de proibição vs. octógono de pare).

**Histograma HSV** diferencia sinais que compartilham forma mas têm cor diferente (proibição vermelha vs. obrigação azul).

**LBP** captura a textura e detalhes internos do símbolo impresso na placa.

## Pipeline

```
Imagens RGB (64×64 float32 [0,1])
  → extract_features()          → 1870 features/imagem
  → PCA(n_components=0.95)      → ~200 dimensões
  → StandardScaler              → média 0, variância 1
  → CalibratedClassifierCV(SVC) → kernel RBF, C=10, γ='scale', one-vs-rest
```

## Resultados

| Métrica | Valor esperado |
|---------|---------------|
| Acurácia geral (test set) | > 80% |

Visualizações geradas em `outputs/` após `python main.py`:

- `confusion_matrix.png` — heatmap 43×43
- `per_class_accuracy.png` — barras ordenadas por acurácia crescente
- `error_analysis.png` — grade com as 5 classes de menor F1 e exemplos de erro

Artefatos do modelo: `outputs/pca.joblib`, `outputs/scaler.joblib`, `outputs/svm.joblib`

## Estrutura

```
src/preprocess.py   — carregamento e normalização de imagens
src/features.py     — extração HOG + histograma HSV + LBP
src/train.py        — PCA + StandardScaler + SVM + salvar em joblib
src/evaluate.py     — métricas e visualizações
src/predict.py      — inferência em imagem avulsa
main.py             — pipeline completo com logs de tempo
tests/              — testes unitários (sem necessidade do dataset)
```
