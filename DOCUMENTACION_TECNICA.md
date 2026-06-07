# Documentación Técnica

## Sistema de Clasificación de Defectos Industriales

---

## 1. Introducción

Este documento describe el diseño, implementación y validación de un sistema de inteligencia artificial para la clasificación de defectos en productos industriales. El sistema utiliza una red neuronal profunda implementada en PyTorch, un dashboard interactivo en Dash para visualización de resultados y monitoreo con TensorBoard.

### 1.1 Propósito

Automatizar la detección y clasificación de defectos en piezas manufacturadas mediante el análisis de variables técnicas del proceso de producción, permitiendo reducir costos operativos y mejorar la consistencia en el control de calidad.

### 1.2 Alcance

- Clasificación de 5 tipos de condiciones: sin defecto, grieta superficial, deformación, corrosión e impureza de material.
- Procesamiento de 10 variables técnicas provenientes de sensores industriales.
- Visualización interactiva de métricas y resultados.
- Monitoreo del entrenamiento en tiempo real.

---

## 2. Arquitectura del Sistema

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Generación  │───▶│   Modelo     │───▶│  Evaluación  │───▶│  Dashboard   │
│  de Datos    │    │  PyTorch     │    │  y Métricas  │    │  Dash        │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
       │                   │                   │                    │
       ▼                   ▼                   ▼                    ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ defect_      │    │ best_model   │    │ figures/     │    │ Tabs         │
│ dataset.csv  │    │ .pth         │    │ *.png        │    │ Interactivas │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
       │                                        │
       ▼                                        ▼
┌──────────────┐                        ┌──────────────┐
│ processed_   │                        │ TensorBoard  │
│ data.npz     │                        │ Logs         │
└──────────────┘                        └──────────────┘
```

---

## 3. Dataset

### 3.1 Generación

Se implementó un generador de datos sintéticos (`data/generate_dataset.py`) que modela perfiles estadísticos para cada tipo de defecto basados en parámetros del mundo real.

### 3.2 Variables

| # | Variable | Unidad | Distribución base |
|---|----------|--------|-------------------|
| 1 | Temperatura | °C | Normal(85, 15) |
| 2 | Vibración | mm/s | Exponencial(2.0) |
| 3 | Presión | kPa | Normal(100, 20) |
| 4 | Humedad | % | Uniforme(30, 80) |
| 5 | Velocidad (RPM) | rpm | Normal(1500, 300) |
| 6 | Espesor material | mm | Normal(5.0, 1.5) |
| 7 | Rugosidad superficial | μm | Exponencial(1.0) |
| 8 | Uniformidad color | - | Uniforme(0.7, 1.0) |
| 9 | Desviación longitud | mm | Normal(0, 0.5) |
| 10 | Desviación ancho | mm | Normal(0, 0.3) |

### 3.3 Distribución de clases

| Clase | ID | Muestras | Proporción |
|-------|----|----------|------------|
| Sin defecto | 0 | 2000 | 40% |
| Corrosión | 3 | 900 | 18% |
| Grieta superficial | 1 | 750 | 15% |
| Impureza material | 4 | 750 | 15% |
| Deformación | 2 | 600 | 12% |

### 3.4 Partición

- **Entrenamiento**: 3500 muestras (70%)
- **Validación**: 750 muestras (15%)
- **Prueba**: 750 muestras (15%)

Se utilizó muestreo estratificado para mantener la proporción de clases en cada partición.

### 3.5 Preprocesamiento

- Estandarización con `StandardScaler` (media=0, desviación=1) ajustado solo con datos de entrenamiento.
- Transformación aplicada por separado a validación y prueba para evitar data leakage.

---

## 4. Modelo

### 4.1 Arquitectura

```
Capa de entrada (10 features)
        │
        ▼
┌─────────────────────┐
│  Linear(10 → 128)   │
│  BatchNorm1d(128)   │
│  ReLU               │
│  Dropout(0.30)      │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Linear(128 → 64)   │
│  BatchNorm1d(64)    │
│  ReLU               │
│  Dropout(0.30)      │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Linear(64 → 32)    │
│  BatchNorm1d(32)    │
│  ReLU               │
│  Dropout(0.15)      │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Linear(32 → 5)     │
└─────────────────────┘
        │
        ▼
   Softmax (salida)
```

### 4.2 Hiperparámetros

| Parámetro | Valor |
|-----------|-------|
| Optimizador | Adam |
| Tasa de aprendizaje inicial | 0.001 |
| Weight decay (L2) | 1×10⁻⁴ |
| Batch size | 32 |
| Épocas máximas | 200 |
| Función de pérdida | CrossEntropyLoss |
| Dropout capa 1 y 2 | 0.30 |
| Dropout capa 3 | 0.15 |

### 4.3 Regularización

Se aplicaron las siguientes técnicas para prevenir sobreajuste:

1. **Batch Normalization**: Normaliza las activaciones de cada capa, acelerando la convergencia y proporcionando regularización.
2. **Dropout**: Apaga neuronas aleatoriamente durante el entrenamiento, previniendo la co-adaptación.
3. **Weight Decay (L2)**: Penaliza pesos grandes, favoreciendo modelos más simples.
4. **Early Stopping**: Detiene el entrenamiento si la pérdida de validación no mejora tras 20 épocas consecutivas.
5. **Learning Rate Scheduling**: Reduce la tasa de aprendizaje en un 50% si la pérdida de validación no mejora tras 7 épocas.

---

## 5. Entrenamiento

### 5.1 Flujo

```
Para cada época:
    1. Modo entrenamiento:
       - Forward pass → calcular loss
       - Backward pass → gradientes
       - Optimizer.step() → actualizar pesos
       - Registrar loss y accuracy de entrenamiento
    
    2. Modo evaluación (sin gradientes):
       - Forward pass sobre validación
       - Calcular loss y accuracy de validación
    
    3. LR scheduler step (basado en val_loss)
    
    4. Si val_loss mejoró:
       - Guardar mejor modelo
       - Resetear contador de early stopping
       Sino:
       - Incrementar contador
    
    5. Si contador ≥ 20: detener (early stopping)
```

### 5.2 Monitoreo

Las siguientes métricas se registran en TensorBoard durante el entrenamiento:

- `Loss/train` — Pérdida en entrenamiento por época
- `Loss/val` — Pérdida en validación por época
- `Accuracy/train` — Precisión en entrenamiento
- `Accuracy/val` — Precisión en validación
- `LR` — Tasa de aprendizaje actual

### 5.3 Resultados del entrenamiento

El entrenamiento se detuvo en la época 98 por early stopping. Se observó convergencia estable sin sobreajuste significativo (brecha mínima entre curvas de entrenamiento y validación).

---

## 6. Evaluación

### 6.1 Métricas globales (conjunto de prueba)

| Métrica | Valor |
|---------|-------|
| Accuracy | 0.9413 |
| Precision (macro avg) | 0.9261 |
| Recall (macro avg) | 0.9242 |
| F1-Score (macro avg) | 0.9249 |
| Precision (weighted avg) | 0.9412 |
| Recall (weighted avg) | 0.9413 |
| F1-Score (weighted avg) | 0.9411 |

### 6.2 Rendimiento por clase

| Clase | Precisión | Recall | F1-Score | Soporte |
|-------|-----------|--------|----------|---------|
| Sin defecto | 0.997 | 1.000 | 0.998 | 300 |
| Grieta superficial | 0.887 | 0.832 | 0.858 | 113 |
| Deformación | 1.000 | 1.000 | 1.000 | 90 |
| Corrosión | 0.914 | 0.941 | 0.927 | 135 |
| Impureza material | 0.833 | 0.848 | 0.841 | 112 |

### 6.3 Matriz de Confusión

```
                Predicho
                S.G. G.D. C. I.M.
Real: Sin def.  300   0  0  0   0
      Grieta      1  94  0  4  14
      Deformac.   0   0 90  0   0
      Corrosión   0   3  0 127  5
      Impureza    0   9  0  8  95
```

### 6.4 Análisis de errores

- **Grieta superficial ↔ Impureza material**: 14 falsos negativos de "grieta superficial" clasificados como "impureza material". Ambos defectos afectan la rugosidad superficial y la uniformidad de color, generando confusión.
- **Sin defecto**: Clasificación perfecta (300/300 aciertos), la clase mayoritaria es la mejor discriminada.
- **Deformación**: Clasificación perfecta (90/90), posiblemente porque la desviación dimensional es un predictor muy específico.

---

## 7. Dashboard Dash

### 7.1 Tecnología

- **Framework**: Dash 2.14+ (Plotly)
- **Visualización**: Plotly.graph_objs, Plotly Express
- **Estilo**: CSS personalizado + tema plotly_white

### 7.2 Estructura de pestañas

| Pestaña | Funcionalidad |
|---------|---------------|
| **Resumen del Modelo** | Tarjetas con 4 métricas globales + tabla de rendimiento por clase con resaltado condicional (F1 < 0.80) |
| **Curvas de Aprendizaje** | Gráfico interactivo con selección mediante checklist (Loss, Accuracy, LR). Tooltip unificado en hover |
| **Matriz de Confusión** | Heatmap interactivo con toggle entre valores absolutos y normalizados. Anotaciones de texto con color adaptativo |
| **Curvas ROC** | Curvas one-vs-rest para cada clase con valores AUC. Línea de referencia del clasificador aleatorio |
| **Datos de Entrada** | DataTable paginada (15 filas/página) con filtro por tipo de defecto y resaltado de filas alternas |
| **Distribución de Clases** | Barplot de frecuencias + histogramas apilados por clase para cada característica (configuración dinámica de subplots) |

### 7.3 Callbacks principales

| ID | Trigger | Output | Función |
|----|---------|--------|---------|
| `metric-cards` | Carga de pestaña | Tarjetas HTML | Mostrar accuracy, precision, recall, F1 |
| `class-performance-table` | Carga de pestaña | DataTable | Rendimiento por clase con color condicional |
| `learning-curves-plot` | `metric-selector` | Figure | Curvas según selección (loss/acc/lr) |
| `confusion-matrix-plot` | `cm-mode` | Figure | Matriz con anotaciones según modo |
| `roc-plot` | Carga de pestaña | Figure | Curvas ROC con AUC |
| `data-table-container` | `class-filter` | DataTable | Dataset filtrado paginado |
| `class-distribution-plot` | Carga de pestaña | Figure | Distribución de clases |
| `feature-distribution-plot` | Carga de pestaña | Figure | Histogramas por característica y clase |

---

## 8. Monitoreo con TensorBoard

### 8.1 Configuración

Se utiliza `torch.utils.tensorboard.SummaryWriter` para registrar métricas escalares en cada época.

### 8.2 Métricas registradas

- **Loss/train**: Pérdida en entrenamiento
- **Loss/val**: Pérdida en validación  
- **Accuracy/train**: Precisión en entrenamiento
- **Accuracy/val**: Precisión en validación
- **LR**: Tasa de aprendizaje (útil para verificar el scheduler)

### 8.3 Ejecución

```bash
tensorboard --logdir monitoring/tensorboard_logs
```

---

## 9. Resultados y Discusión

### 9.1 Interpretación

El modelo alcanzó un F1-score global de 0.9411, demostrando alta capacidad de clasificación. Las clases con mejor rendimiento son "sin defecto" (F1=0.998) y "deformación" (F1=1.000), mientras que las clases con características solapadas ("grieta superficial" e "impureza material") presentan F1 menores (0.858 y 0.841 respectivamente).

### 9.2 Limitaciones

1. **Datos sintéticos**: El modelo se entrenó con datos generados artificialmente que pueden no capturar toda la complejidad de procesos reales.
2. **Desbalance**: La clase "deformación" (12%) tiene menor representación, aunque su rendimiento fue perfecto en este caso.
3. **Solapamiento de features**: Las clases "grieta superficial" e "impureza material" comparten perfiles similares en rugosidad y color, generando confusión.
4. **Validación externa**: No se realizó validación con datos de campo reales.

### 9.3 Mejoras propuestas

1. Incorporar datos reales de líneas de producción industrial.
2. Implementar aumento de datos (SMOTE) para clases minoritarias.
3. Explorar arquitecturas CNN para procesamiento de imágenes de defectos.
4. Implementar técnicas de explicabilidad (SHAP, LIME).
5. Desplegar como API REST para integración en tiempo real.

---

## 10. Guía de Uso

### 10.1 Instalación

```bash
pip install -r requirements.txt
```

### 10.2 Pipeline completo

```bash
python run_all.py
```

### 10.3 Componentes individuales

```bash
# Generar datos
python data/generate_dataset.py

# Entrenar
python model/train.py

# Evaluar y generar figuras
python model/evaluate.py

# Dashboard
python dashboard/app.py
# Abrir http://localhost:8050

# TensorBoard
tensorboard --logdir monitoring/tensorboard_logs
# Abrir http://localhost:6006
```

### 10.4 Compilación del informe LaTeX

```bash
cd report
pdflatex report.tex
pdflatex report.tex  # segunda pasada
```

---

## 11. Referencias

1. Stevens, E., Antiga, L., & Viehmann, T. (2021). *Deep Learning with PyTorch*. Manning Publications.
2. Géron, A. (2023). *Aprendizaje automático con Scikit-Learn, Keras y TensorFlow* (3ra ed.). O'Reilly Media.
3. Sharda, R., Delen, D., & Turban, E. (2021). *Analytics, Data Science, Artificial Intelligence: Systems for Decision Support* (11va ed.). Pearson.
4. PyTorch Foundation. (2024). *PyTorch Documentation*. https://pytorch.org/docs/
5. Plotly Technologies Inc. (2024). *Dash User Guide*. https://dash.plotly.com/
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
