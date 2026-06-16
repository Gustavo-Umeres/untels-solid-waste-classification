# ♻️ Sistema de Identificación y Clasificación de Residuos Sólidos mediante Deep Learning

Este repositorio contiene la base computacional y el motor algorítmico de un sistema de visión artificial diseñado para la clasificación automatizada de residuos sólidos (12 categorías). El proyecto transiciona metodologías convencionales hacia una solución basada en **Redes Neuronales Convolucionales (CNN)** de estado del arte (SOTA), diseñada para equilibrar una alta capacidad de discriminación visual con eficiencia computacional.

---

## 🔬 Arquitectura y Fundamentos Científicos

El núcleo predictivo del sistema emplea una arquitectura avanzada mediante aprendizaje por transferencia (*Transfer Learning*), superando las limitaciones de las redes convolucionales construidas desde cero.

### 1. Modelo Base (Backbone): EfficientNetV2-B3
Se ha seleccionado **EfficientNetV2-B3** como extractor de características principal. 
* **¿Por qué se usa?** A diferencia de modelos tradicionales (como VGG16 o ResNet), EfficientNetV2 optimiza dinámicamente la profundidad, la anchura y la resolución de la red. Utiliza convoluciones fusionadas (*Fused-MBConv*) que aceleran significativamente el entrenamiento y reducen la carga paramétrica, haciéndolo ideal para entornos con recursos limitados sin sacrificar precisión.
* **Pre-entrenamiento:** El modelo base está inicializado con pesos de **ImageNet**, lo que le otorga un conocimiento visual previo robusto sobre texturas, bordes y formas geométricas.

### 2. Estrategia de Transfer Learning (Entrenamiento en Dos Fases)
Para adaptar el conocimiento generalista de ImageNet al dominio específico de los residuos, se emplea un entrenamiento estratificado:
* **Fase 1 (Feature Extraction):** Se congela el modelo base y solo se entrena la cabeza de clasificación (capas densas nuevas) con un *learning rate* estándar ($10^{-3}$). Esto permite que el clasificador se adapte a las 12 clases sin destruir los pesos pre-entrenados subyacentes.
* **Fase 2 (Fine-Tuning):** Se descongela la red completa y se entrena con un *learning rate* extremadamente bajo ($10^{-5}$). Esto realiza ajustes delicados en los filtros convolucionales profundos para capturar características muy específicas de los residuos (ej. plásticos translúcidos, metales oxidados).

### 3. Diseño de la Cabeza de Clasificación (Top Layers)
La salida del modelo base se procesa a través de una topología personalizada:
* **Global Average Pooling (GAP):** Convierte los mapas de características 2D en vectores 1D unidimensionales, reduciendo drásticamente los parámetros frente a la tradicional capa *Flatten*, lo que ayuda a mitigar el sobreajuste.
* **Batch Normalization (BN):** Normaliza las activaciones en cada lote, reduciendo el *Internal Covariate Shift*. Esto estabiliza y acelera exponencialmente la convergencia del gradiente.
* **Activación Swish:** En lugar de ReLU, se utiliza Swish ($x \cdot \sigma(x)$) en la capa densa. Es una función suave y no monótona que evita el problema de los gradientes muertos, siendo empíricamente superior en arquitecturas de la familia EfficientNet.
* **Regularización Dropout (50%):** Apaga aleatoriamente el 50% de las neuronas durante el entrenamiento, forzando a la red a aprender representaciones redundantes y robustas, previniendo la memorización de los datos de entrenamiento.
* **Activación Softmax:** En la capa final, transforma las salidas (logits) en una distribución de probabilidad que suma 1, permitiendo la clasificación categórica excluyente.

---

## 🛠️ Tecnologías y Librerías Implementadas

El entorno experimental está construido sobre el siguiente ecosistema tecnológico (Python 3.x):

1. **TensorFlow 2.x y Keras:** Framework matemático principal para la construcción, compilación, entrenamiento y evaluación del grafo computacional de la red neuronal.
2. **NumPy:** Procesamiento tensorial subyacente y manejo de arreglos multidimensionales de alta eficiencia.
3. **Scikit-learn:** 
   * `compute_class_weight`: Para calcular matemáticamente el grado de desbalanceo de las clases en el dataset.
   * Módulo `metrics` (Precision, Recall, F1-Score, Confusion Matrix, ROC, AUC): Para el cálculo riguroso e imparcial del desempeño del clasificador.
4. **Matplotlib y Seaborn:** Generación de gráficos científicos de alta resolución aptos para publicación e investigación (matrices de confusión, curvas ROC, curvas Precision-Recall).
5. **Kaggle API:** Descarga automatizada del dataset directamente desde el repositorio remoto, garantizando la reproducibilidad del entorno de datos.
6. **Split-folders:** Partición estocástica pero determinista (mediante semilla aleatoria `seed=42`) del dataset en subconjuntos de Entrenamiento (70%), Validación (20%) y Prueba (10%).

---

## 📊 Tratamiento de Datos y Optimización

### 1. Data Augmentation Dinámico
Debido a la morfología amorfa y caótica de los residuos sólidos (botellas aplastadas, papeles arrugados), la red debe ser invariante a las deformaciones físicas. Mediante `ImageDataGenerator` se aplican mutaciones estocásticas en tiempo real durante el entrenamiento:
* Rotaciones ($\pm40^\circ$), traslaciones espaciales, deformación al corte (*shear*), zoom y variaciones de brillo. Esto simula las condiciones reales de iluminación y posicionamiento en una posible cinta transportadora industrial.

### 2. Compensación del Desbalanceo de Clases
Los datasets de residuos suelen presentar sesgos naturales (ej. mucha abundancia de cartón y escasez de baterías). Se implementó un algoritmo de **Pesos de Clase (Class Weights)** que penaliza severamente a la función de pérdida cuando la red se equivoca en una clase minoritaria, garantizando que el modelo no colapse hacia las clases mayoritarias.

### 3. Callbacks de Optimización Dinámica
Para gobernar el proceso de entrenamiento de forma automatizada, se incluyeron:
* **Early Stopping:** Monitorea la función de pérdida en validación (`val_loss`). Si la red deja de aprender y comienza a sobreajustarse, detiene automáticamente el entrenamiento y restaura los mejores pesos históricos obtenidos.
* **ReduceLROnPlateau:** Si el gradiente se estanca en un mínimo local o meseta, esta función reduce matemáticamente la tasa de aprendizaje (ej. multiplicando por 0.2), permitiendo descensos escalonados y más finos hacia el mínimo global.

---

## 📈 Evaluación y Métricas Científicas

El pipeline de evaluación (`evaluacion_y_resultados.py` y `graficos_investigacion.py`) no se limita a la exactitud global (*Accuracy*), sino que realiza un análisis profundo requerido para investigación:

* **Matriz de Confusión (Confusion Matrix):** Identifica visual y numéricamente la dispersión de falsos positivos y falsos negativos, permitiendo observar qué residuos confunde la red entre sí.
* **Curvas ROC (Receiver Operating Characteristic) y AUC:** Miden la capacidad intrínseca de la red para distinguir entre cada clase frente al resto a diferentes umbrales de decisión probabilística.
* **Curvas Precision-Recall (PR):** Fundamentales en presencia de desbalanceo de clases. Evalúan el equilibrio entre la precisión (qué proporción de lo clasificado es correcto) y el recall/exhaustividad (qué proporción de los objetos reales se logró detectar).
* **F1-Score Ponderado:** La media armónica entre Precision y Recall, ofreciendo una métrica consolidada para evaluar el comportamiento robusto del modelo.

---

## 🔁 Reproducibilidad

Para garantizar la **reproducibilidad completa**, se detallan explícitamente los parámetros del modelo, el código y la semilla experimental. Todo el código fuente es de versión libre (open source) en GitHub. Adicionalmente, se incluye el notebook experimental (`src/Experimento_EfficientNetV2.ipynb`).

### Parámetros del Modelo y Configuración:
* **Semilla Experimental (Seed):** `42` (Garantiza el determinismo en TensorFlow, NumPy, inicialización de pesos, división de datos, augmentation y orden de batches).
* **Learning Rate (Tasa de Aprendizaje):** 
  * Fase 1 (Feature Extraction): `0.001` ($10^{-3}$)
  * Fase 2 (Fine-Tuning): `0.00001` ($10^{-5}$)
* **Épocas de Entrenamiento:** 
  * Fase 1: `10` épocas
  * Fase 2: `25` épocas (Total: 35 épocas)
* **Función de Activación:** `Swish` en la capa densa intermedia y `Softmax` en la capa de salida de clasificación.
* **Número de Capas (Top Layers agregadas al backbone):** `6` capas en el bloque de clasificación (Global Average Pooling 2D $\rightarrow$ Batch Normalization $\rightarrow$ Dropout 50\% $\rightarrow$ Dense 256 $\rightarrow$ Batch Normalization $\rightarrow$ Dropout 50\% $\rightarrow$ Dense 12).
* **Optimizador:** `Adam`

### Librerías Utilizadas y Versiones:
* `Python` 3.10
* `TensorFlow` 2.10.0
* `Scikit-learn` 1.2.2
* `NumPy` 1.23.5
* `Matplotlib` 3.7.1
* `Seaborn` 0.12.2
