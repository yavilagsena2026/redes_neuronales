# Sistema de Clasificación de Defectos Industriales

Proyecto integrador que implementa una red neuronal en PyTorch para clasificar defectos en productos industriales, con dashboard interactivo en Dash y monitoreo con TensorBoard.

## Requisitos

- Python 3.10+
- pip

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución rápida (pipeline completo)

```bash
python run_all.py
```

Esto ejecuta en orden: generación de datos → entrenamiento → evaluación.

## Ejecución paso a paso

### 1. Generar dataset sintético

```bash
python data/generate_dataset.py
```

Genera 5000 muestras con 10 características técnicas y 5 clases de defecto. Los archivos se guardan en `data/`.

### 2. Entrenar el modelo

```bash
python model/train.py
```

Arquitectura: red fully-connected con 3 capas ocultas (128→64→32), BatchNorm, Dropout, optimizador Adam con LR scheduling y early stopping. El mejor modelo se guarda en `model/best_model.pth`.

### 3. Evaluar y generar figuras

```bash
python model/evaluate.py
```

Produce curvas de aprendizaje, matriz de confusión y curvas ROC en `report/figures/`.

### 4. Iniciar el dashboard

```bash
python dashboard/app.py
```

Abrir en el navegador: http://localhost:8050

El dashboard incluye 6 pestañas interactivas:
- Resumen del modelo (métricas globales + tabla por clase)
- Curvas de aprendizaje (con filtros interactivos)
- Matriz de confusión (absoluta o normalizada)
- Curvas ROC por clase
- Datos de entrada (con filtros)
- Distribución del dataset

### 5. Monitoreo con TensorBoard

```bash
tensorboard --logdir monitoring/tensorboard_logs
```

Abrir en: http://localhost:6006

## Compilar el informe LaTeX

Requiere MiKTeX, TeX Live o similar:

```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

El informe está en formato IEEE conference. Antes de compilar, tomar una captura del dashboard y guardarla en `report/figures/dashboard_screenshot.png`.

## Estructura del proyecto

```
defect-classification-project/
├── data/                    # Datos y preprocesamiento
│   ├── generate_dataset.py
│   ├── defect_dataset.csv
│   └── processed_data.npz
├── model/                   # Modelo PyTorch
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── best_model.pth
├── dashboard/               # Dashboard Dash
│   ├── app.py
│   └── assets/style.css
├── monitoring/              # Logs TensorBoard
│   └── tensorboard_logs/
├── report/                  # Informe LaTeX
│   ├── report.tex
│   └── figures/
├── reports/                 # Resultados serializados
├── run_all.py               # Orquestador
└── requirements.txt
```

## Resultados obtenidos

| Métrica | Valor |
|---------|-------|
| Accuracy | 94.13% |
| Precision | 94.12% |
| Recall | 94.13% |
| F1-Score | 0.9411 |
