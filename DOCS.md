# Documentação Técnica — Classificador de Sinais de Trânsito

## Sumário

1. [Visão Geral](#visão-geral)
2. [Estrutura de Arquivos](#estrutura-de-arquivos)
3. [Arquivos de Código](#arquivos-de-código)
   - [main.py](#mainpy)
   - [src/preprocess.py](#srcpreprocesspy)
   - [src/features.py](#srcfeaturespy)
   - [src/train.py](#srctrainpy)
   - [src/evaluate.py](#srcevaluatepy)
   - [src/predict.py](#srcpredictpy)
4. [Arquivos Gerados](#arquivos-gerados)
   - [outputs/confusion_matrix.png](#outputsconfusion_matrixpng)
   - [outputs/per_class_accuracy.png](#outputsper_class_accuracypng)
   - [outputs/error_analysis.png](#outputserror_analysispng)
   - [outputs/pca.joblib](#outputspcajoblib)
   - [outputs/scaler.joblib](#outputsscalerjoblib)
   - [outputs/svm.joblib](#outputssvmjoblib)
5. [Arquivos de Configuração](#arquivos-de-configuração)
6. [Testes](#testes)

---

## Visão Geral

O projeto implementa um pipeline completo de classificação de sinais de trânsito usando técnicas clássicas de Visão Computacional. Dado uma imagem de um sinal já recortado, o sistema classifica em qual das **43 categorias** do dataset GTSRB ele pertence.

O pipeline segue esta sequência:

```
Imagem (64×64 px)
    ↓ src/preprocess.py   — normalização
    ↓ src/features.py     — extração de 1870 características
    ↓ src/train.py        — PCA → StandardScaler → SVM
    ↓ src/evaluate.py     — métricas e visualizações
    ↓ src/predict.py      — inferência em imagem nova
```

**Resultado obtido:** 90.90% de acurácia no conjunto de teste.

---

## Estrutura de Arquivos

```
classificador-sinais/
│
├── main.py                  ← ponto de entrada, orquestra o pipeline
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py        ← carrega e normaliza imagens
│   ├── features.py          ← extrai HOG + histograma HSV + LBP
│   ├── train.py             ← treina e salva o modelo
│   ├── evaluate.py          ← gera métricas e visualizações
│   └── predict.py           ← classifica uma imagem avulsa
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py
│   ├── test_features.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   └── test_predict.py
│
├── outputs/                 ← gerado automaticamente ao rodar main.py
│   ├── confusion_matrix.png
│   ├── per_class_accuracy.png
│   ├── error_analysis.png
│   ├── pca.joblib
│   ├── scaler.joblib
│   └── svm.joblib
│
├── data/                    ← dataset (baixado automaticamente via kagglehub)
├── conftest.py              ← configuração dos testes
├── requirements.txt         ← dependências do projeto
├── .gitignore
└── README.md
```

---

## Arquivos de Código

### `main.py`

Ponto de entrada do projeto. Orquestra todas as etapas do pipeline com logs de tempo em cada uma.

**O que faz, em ordem:**

1. Baixa o dataset via `kagglehub` (usa cache nas execuções seguintes)
2. Verifica se o modelo já foi treinado em `outputs/`:
   - **Se sim:** carrega o modelo salvo e pula direto para a etapa 4
   - **Se não:** executa o treino completo
3. Carrega as imagens de treinamento (`Train/`)
4. Extrai features de cada imagem
5. Treina o modelo (PCA + StandardScaler + SVM) e salva em `outputs/`
6. Carrega as imagens de teste e extrai suas features
7. Avalia o modelo e gera os arquivos de visualização

**Por que o cache de modelo existe:** o treino completo leva ~40–60 minutos. Nas execuções seguintes (ex: só quer ver a avaliação novamente), o modelo salvo é reutilizado e a execução cai para ~1 minuto e meio.

---

### `src/preprocess.py`

Responsável por carregar as imagens do disco e padronizá-las.

#### `load_dataset(data_dir, img_size=(64, 64))`

Carrega as imagens de **treinamento** a partir das subpastas de `Train/`.

- Percorre `Train/0/`, `Train/1/`, …, `Train/42/` — o nome da pasta é o label da classe
- Lê cada `.png` com `cv2.imread`
- Redimensiona para 64×64 pixels com `cv2.resize`
- Converte de inteiro (0–255) para float32 (0.0–1.0) dividindo por 255
- Retorna dois arrays NumPy: `X` com as imagens e `y` com os labels

**Por que 64×64?** Padroniza todas as imagens para o mesmo tamanho, necessário para que o HOG gere sempre um vetor de tamanho fixo. Imagens menores perdem pouco detalhe; imagens maiores aumentariam o tempo de processamento sem ganho proporcional.

#### `load_test(data_dir, img_size=(64, 64))`

Carrega as imagens de **teste** a partir do arquivo `Test.csv`.

- Lê o CSV com Pandas para obter o caminho de cada imagem e seu label correto
- Aplica o mesmo processamento de `load_dataset`
- Retorna `X_test` e `y_test`

**Por que usar o CSV e não as subpastas?** O conjunto de teste do GTSRB não está organizado em subpastas por classe — todas as imagens estão em uma pasta única, e o `Test.csv` mapeia cada arquivo ao seu label correto.

---

### `src/features.py`

O coração do projeto. Transforma cada imagem 64×64 em um vetor de **1870 números** que representam suas características visuais.

Três descritores são extraídos e concatenados:

```
HOG (1764) + Histograma HSV (96) + LBP (10) = 1870 features
```

#### `extract_hog(image)` → vetor de 1764 números

HOG (Histogram of Oriented Gradients) detecta bordas e gradientes na imagem.

**Como funciona:**
1. Converte a imagem para escala de cinza
2. Divide a imagem em células de 8×8 pixels → 8×8 = 64 células
3. Para cada célula, conta em quais direções os gradientes apontam (9 ângulos possíveis)
4. Agrupa células em blocos de 2×2 → 7×7 = 49 blocos
5. Normaliza cada bloco para eliminar variações de iluminação

**Por que captura bem sinais de trânsito:** cada categoria tem uma forma geométrica distinta. Triângulos de advertência, círculos de proibição e octógonos de pare produzem padrões de gradiente completamente diferentes.

**Cálculo do tamanho:** 7 × 7 blocos × 2 × 2 células × 9 orientações = **1764**

#### `extract_color_histogram(image)` → vetor de 96 números

Calcula a distribuição de cores da imagem no espaço HSV.

**Como funciona:**
1. Converte de BGR para HSV (`cv2.COLOR_BGR2HSV`)
2. Calcula histograma de 32 bins para o canal H (matiz, 0–180°)
3. Calcula histograma de 32 bins para o canal S (saturação, 0–255)
4. Calcula histograma de 32 bins para o canal V (valor/brilho, 0–255)
5. Normaliza cada histograma

**Por que HSV em vez de RGB:** o canal H (matiz) representa a cor pura independentemente de iluminação. Vermelho continua sendo "vermelho" mesmo em condições diferentes de luz. Com RGB, a mesma cor pode ter valores completamente diferentes dependendo da iluminação.

**Por que captura bem sinais:** cor é o discriminador mais forte entre categorias — sinais de proibição são vermelhos, obrigação são azuis, advertência são amarelos.

**Cálculo do tamanho:** 3 canais × 32 bins = **96**

#### `extract_lbp(image)` → vetor de 10 números

LBP (Local Binary Pattern) captura padrões de textura local.

**Como funciona:**
1. Converte para escala de cinza
2. Para cada pixel, compara com seus 8 vizinhos em raio 1
3. Monta um código binário: 1 se o vizinho é mais claro que o centro, 0 se mais escuro
4. Com `method='uniform'`, agrupa em 10 padrões possíveis (P+2 para P=8)
5. Calcula o histograma desses padrões (normalizado para somar 1)

**Por que captura bem sinais:** diferencia a textura interna dos símbolos — o padrão de um "30" é diferente de um "50", mesmo que cor e forma sejam semelhantes.

**Cálculo do tamanho:** 10 padrões uniformes = **10**

#### `_extract_one(img)` e `extract_features(images)`

`_extract_one` extrai os três descritores de uma única imagem e os concatena em um vetor de 1870 elementos.

`extract_features` aplica `_extract_one` em paralelo para todas as imagens usando `joblib.Parallel(n_jobs=-1)`, que utiliza todos os núcleos disponíveis da máquina. Sem paralelismo, 39k imagens levam ~15 minutos; com paralelismo, o tempo cai proporcionalmente ao número de núcleos.

---

### `src/train.py`

Treina o modelo a partir dos vetores de features e salva os artefatos em `outputs/`.

#### `train(X_train, y_train, output_dir)`

Executa três etapas em sequência:

**1. PCA (Análise de Componentes Principais)**
```python
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_train)
```
Reduz os 1870 features para ~150–250 dimensões, mantendo 95% da variância. Elimina redundâncias e ruído dos dados, tornando o SVM mais rápido de treinar sem perda relevante de informação.

**2. StandardScaler**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_pca)
```
Centraliza cada feature com média 0 e desvio padrão 1. O SVM com kernel RBF é sensível à escala — se uma feature varia de 0 a 1000 e outra de 0 a 0.001, a primeira domina o aprendizado. O scaler elimina esse problema.

**3. SVM (Support Vector Machine)**
```python
base_svm = SVC(kernel='rbf', C=10, gamma='scale', decision_function_shape='ovr')
svm = CalibratedClassifierCV(base_svm, ensemble=False)
```
- `kernel='rbf'`: mapeia os dados para um espaço de alta dimensão onde são linearmente separáveis
- `C=10`: penalidade para erros de classificação — valor alto prefere menos erros no treino
- `gamma='scale'`: define o alcance de cada ponto; ajustado automaticamente com base no número de features
- `decision_function_shape='ovr'`: estratégia one-vs-rest — treina 43 classificadores binários (classe X vs. todas as outras) e escolhe o mais confiante
- `CalibratedClassifierCV`: wrapper que permite obter probabilidades (`predict_proba`). O SVM base produz apenas distâncias à margem; a calibração converte essas distâncias em probabilidades interpretáveis

Os três objetos (pca, scaler, svm) são salvos com `joblib.dump` para reutilização sem necessidade de retreinar.

#### `load_model(output_dir)`

Carrega os três artefatos salvos do disco e os retorna na mesma ordem: `(svm, pca, scaler)`.

---

### `src/evaluate.py`

Aplica o modelo no conjunto de teste e gera métricas e visualizações.

#### `evaluate(svm, pca, scaler, X_features, y_test, images, output_dir)`

Função principal. Aplica a mesma sequência de transformações usada no treino (mas apenas `transform`, nunca `fit`) e gera todas as visualizações.

**Sequência de transformações:**
```python
y_pred = svm.predict(scaler.transform(pca.transform(X_features)))
```

Retorna a acurácia geral e o array de predições.

#### `_confusion_matrix(y_test, y_pred, output_dir)`

Gera o heatmap 43×43. Cada célula `[i][j]` representa quantas imagens da classe `i` foram classificadas como classe `j`. A diagonal principal são os acertos. Salvo em `outputs/confusion_matrix.png`.

#### `_per_class_accuracy(y_test, y_pred, output_dir)`

Calcula a acurácia individual de cada uma das 43 classes e plota um gráfico de barras ordenado do pior para o melhor resultado. Salvo em `outputs/per_class_accuracy.png`.

#### `_error_analysis(images, y_test, y_pred, output_dir)`

Identifica as 5 classes com menor F1-score e exibe uma grade com exemplos de imagens que foram classificadas errado. Para cada imagem errada, mostra o label real e o que o modelo predisse. Salvo em `outputs/error_analysis.png`.

---

### `src/predict.py`

#### `predict_image(image_path, model_dir)`

Classifica uma única imagem a partir do caminho no disco.

**O que faz:**
1. Carrega os três artefatos salvos (`svm.joblib`, `pca.joblib`, `scaler.joblib`)
2. Lê a imagem com `cv2.imread`
3. Redimensiona para 64×64 e normaliza para [0, 1]
4. Extrai os 1870 features com `extract_features`
5. Aplica PCA e StandardScaler
6. Prediz a classe e obtém a probabilidade (confiança)
7. Exibe a imagem com o resultado anotado via Matplotlib

**Retorna:** `(classe_predita, confiança)` — ex: `(14, 0.97)` significa "classe 14 com 97% de confiança".

**Uso:**
```python
from src.predict import predict_image
classe, confianca = predict_image("minha_imagem.png")
print(f"Classe: {classe}  |  Confiança: {confianca:.2%}")
```

---

## Arquivos Gerados

Todos os arquivos abaixo são gerados automaticamente em `outputs/` ao executar `python main.py`.

### `outputs/confusion_matrix.png`

**O que é:** heatmap 43×43 onde linhas = classe real e colunas = classe predita.

**Como ler:**
- **Diagonal principal (azul escuro):** acertos — o modelo predisse corretamente
- **Fora da diagonal (manchas claras):** erros — a linha indica a classe real, a coluna indica o que o modelo predisse
- Uma mancha brilhante na posição `[linha=0, coluna=1]` significa que imagens da classe 0 estão sendo confundidas com a classe 1 com frequência

**Para que serve:** identificar pares de classes que o modelo sistematicamente confunde.

---

### `outputs/per_class_accuracy.png`

**O que é:** gráfico de barras com a acurácia de cada uma das 43 classes, ordenado da menor para a maior.

**Como ler:**
- Barras à **esquerda** (menores): classes que o modelo mais erra
- Barras à **direita** (maiores): classes que o modelo acerta consistentemente
- Barras próximas de zero indicam classes praticamente ignoradas pelo modelo

**Para que serve:** identificar rapidamente quais classes são problemáticas sem precisar analisar a matriz de confusão inteira.

---

### `outputs/error_analysis.png`

**O que é:** grade 5×5 com as 5 classes de menor F1-score. Cada linha é uma classe problemática; cada coluna é um exemplo de imagem classificada errado.

**Como ler:**
- O título de cada imagem mostra `Real:X / Pred:Y`
- Se as imagens parecem visivelmente ambíguas (má iluminação, recorte irregular), o erro é justificável
- Se as imagens parecem óbvias para um humano, indica limitação do descritor naquela categoria

**Para que serve:** entender o padrão dos erros — se é problema do dataset, do descritor, ou da categoria em si.

---

### `outputs/pca.joblib`

**O que é:** o objeto PCA treinado, serializado em disco.

**O que contém:** os componentes principais aprendidos a partir dos dados de treino — basicamente as direções de maior variância no espaço de 1870 features.

**Para que serve:** transformar novos vetores de features para o espaço reduzido (~150–250 dimensões) sem precisar retreinar. Usado em `predict_image` e na avaliação do conjunto de teste.

---

### `outputs/scaler.joblib`

**O que é:** o objeto StandardScaler treinado, serializado em disco.

**O que contém:** a média e o desvio padrão de cada feature calculados sobre os dados de treino após a aplicação do PCA.

**Para que serve:** normalizar novos vetores usando os mesmos parâmetros do treino. É fundamental aplicar a **mesma** normalização — se calcular média/desvio sobre os dados de teste, os resultados seriam inconsistentes.

---

### `outputs/svm.joblib`

**O que é:** o modelo SVM treinado (dentro de um `CalibratedClassifierCV`), serializado em disco.

**O que contém:** os vetores de suporte, pesos e parâmetros de calibração de probabilidade aprendidos durante o treino.

**Para que serve:** fazer predições em novas imagens sem retreinar. É o maior arquivo (~160 MB) porque o SVM com kernel RBF armazena todos os vetores de suporte do conjunto de treino.

---

## Arquivos de Configuração

### `requirements.txt`

Lista todas as dependências do projeto com suas versões exatas. Gerado com `pip freeze`. Para instalar tudo:

```bash
pip install -r requirements.txt
```

### `conftest.py`

Arquivo de configuração do pytest. Define o backend `Agg` do Matplotlib antes de qualquer teste rodar, evitando erros de "display não encontrado" em ambientes sem interface gráfica.

### `.gitignore`

Define o que não deve ser versionado no git:
- `.venv/` — ambiente virtual (específico de cada máquina)
- `data/` — dataset (~600 MB, baixado automaticamente via kagglehub)
- `__pycache__/`, `*.pyc` — arquivos compilados do Python
- `.pytest_cache/` — cache dos testes

Os arquivos de `outputs/` (modelo e imagens) também não são versionados pois são artefatos gerados — o modelo pode ser regenerado com `python main.py`.

---

## Testes

Os testes unitários ficam em `tests/` e cobrem cada módulo individualmente. **Não precisam do dataset para rodar** — usam dados sintéticos gerados com NumPy.

```bash
source .venv/bin/activate
pytest tests/ -v
```

| Arquivo | O que testa |
|---------|-------------|
| `test_preprocess.py` | Shape das imagens carregadas, normalização [0,1], dtype float32 |
| `test_features.py` | Shape de cada descritor (HOG=1764, HSV=96, LBP=10), valores finitos |
| `test_train.py` | Arquivos joblib criados, modelo retornado é utilizável, PCA reduz dimensões |
| `test_evaluate.py` | Acurácia entre 0 e 1, três PNGs gerados em `outputs/` |
| `test_predict.py` | Retorna `(int, float)`, lança `FileNotFoundError` para imagem inexistente |
