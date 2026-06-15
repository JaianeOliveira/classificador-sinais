# Classificador de Sinais de Trânsito — HOG + SVM

Classificação de sinais de trânsito usando técnicas clássicas de visão computacional (sem redes neurais). Dataset: GTSRB, 43 classes, ~50.000 imagens.

## Dataset

[GTSRB (German Traffic Sign Recognition Benchmark)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) — ~50.000 imagens, 43 classes.

O dataset é baixado automaticamente na primeira execução via `kagglehub`. É necessário ter uma conta no Kaggle e o token configurado:

```bash
# Instale a CLI do Kaggle e configure o token
pip install kaggle
# Coloque seu kaggle.json em ~/.kaggle/kaggle.json
# (baixe em kaggle.com → Account → API → Create New Token)
```

Nas execuções seguintes o dataset é lido do cache local, sem novo download.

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

| Métrica | Valor obtido |
|---------|-------------|
| Acurácia geral (test set) | 90.90% |

### Como interpretar as visualizações

**`per_class_accuracy.png`** — comece aqui. Barras ordenadas da menor para a maior acurácia por classe. As barras à esquerda são as classes que o modelo mais erra. Se alguma barra estiver próxima de zero, essa classe está sendo sistematicamente confundida com outra.

**`confusion_matrix.png`** — heatmap 43×43 onde linhas = classe real e colunas = classe predita. A diagonal principal representa os acertos. Manchas brilhantes *fora* da diagonal indicam pares de classes frequentemente confundidos (ex: uma célula brilhante na linha 0, coluna 1 significa que o modelo confunde classe 0 com classe 1).

**`error_analysis.png`** — grade com as 5 classes de menor F1-score. Cada linha é uma classe problemática; cada coluna é um exemplo que o modelo errou. O título de cada imagem mostra `Real:X / Pred:Y`. Use para entender visualmente o padrão dos erros: imagens ambíguas ou mal iluminadas são erros aceitáveis; imagens óbvias indicam limitação do descritor naquela categoria.

### Como reusar o modelo treinado

```python
from src.predict import predict_image

classe, confianca = predict_image("caminho/para/imagem.png")
print(f"Classe: {classe}  |  Confiança: {confianca:.2%}")
```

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
