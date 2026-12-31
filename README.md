# Detector de DeepFakes de Audio

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

Detector binario de audio sintético (*deepfakes* de voz) implementado en **PyTorch** mediante una **Red Neuronal Convolucional (CNN) 2D** sobre espectrogramas **Log-Mel**, diseñado para entrenarse y evaluarse con el corpus **ASVspoof 2019 (Logical Access - LA)**.

## Arquitectura y Flujo

```text
Audio (.flac/.ogg/.wav, 16 kHz mono)
  │
  ▼  Normalización de amplitud + Log-Mel (128 bandas, n_fft=2048, hop=512)
Tensor estandarizado (1, 128, 128)
  │
  ▼  3 bloques Conv2D (1→16→32→64) + BatchNorm + ReLU + MaxPool2D
  ▼  Flatten + Linear(16384→128) + Dropout(0.5) + Linear(128→1)
Probabilidad de Deepfake (Sigmoid)
```

## Estructura del Proyecto

```text
├── .github/workflows/ci.yml        # Linter (ruff) y tests automáticos (pytest)
├── configs/default.yaml            # Configuración por defecto de rutas e hiperparámetros
├── samples/                        # Audios de muestra (prueba1.ogg, prueba2.ogg)
├── scripts/
│   └── generate_spectrograms.py    # Generación de espectrogramas Mel y Log-Mel (.png)
├── src/
│   ├── dataset.py                  # Loader ASVspoofDataset para protocolos LA
│   ├── evaluate.py                 # Evaluación de checkpoints sobre split eval
│   ├── features.py                 # Extracción unificada de Log-Mel y padding/recorte
│   ├── metrics.py                  # Accuracy, ROC-AUC, EER y matriz de confusión
│   ├── model.py                    # Arquitectura DeepFakeVoiceDetector
│   ├── predict.py                  # CLI de inferencia para archivos o carpetas
│   └── train.py                    # Entrenamiento y validación configurable
├── tests/                          # Pruebas unitarias
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Instalación

```bash
git clone https://github.com/javreyes71/Detector-de-DeepFakes-de-Audio.git
cd Detector-de-DeepFakes-de-Audio
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Preparación del Dataset (ASVspoof 2019 LA)

1. Descarga el conjunto **ASVspoof 2019 Logical Access (LA)** desde el [sitio oficial de ASVspoof](https://www.asvspoof.org/index2019.html).
2. Coloca o enlaza los archivos bajo `./LA/` siguiendo la estructura esperada por `configs/default.yaml`:
   ```text
   LA/
   ├── ASVspoof2019_LA_train/flac/
   ├── ASVspoof2019_LA_dev/flac/       # Opcional (recomendado para evitar fuga de hablantes)
   ├── ASVspoof2019_LA_eval/flac/
   └── ASVspoof2019_LA_cm_protocols/
       ├── ASVspoof2019.LA.cm.train.trn.txt
       ├── ASVspoof2019.LA.cm.dev.trl.txt
       └── ASVspoof2019.LA.cm.eval.trl.txt
   ```

## Uso

### Entrenamiento
Con configuración por defecto (`configs/default.yaml`):
```bash
python -m src.train
```

Especificando split dedicado de validación (`dev`) e hiperparámetros por CLI:
```bash
python -m src.train \
  --train-audio-dir ./LA/ASVspoof2019_LA_train/flac \
  --train-protocol ./LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt \
  --val-audio-dir ./LA/ASVspoof2019_LA_dev/flac \
  --val-protocol ./LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
  --epochs 15 \
  --batch-size 32
```
El mejor modelo (priorizando menor **EER** en validación) se guarda en `best_model_deepfake.pth`.

### Evaluación
Evaluar el checkpoint sobre el conjunto oficial `eval` de ASVspoof 2019 LA:
```bash
python -m src.evaluate --checkpoint best_model_deepfake.pth
```

### Inferencia
Clasificar un archivo o una carpeta completa de audios:
```bash
python -m src.predict samples/prueba1.ogg --checkpoint best_model_deepfake.pth
python -m src.predict samples/ --checkpoint best_model_deepfake.pth
```

### Visualización de espectrogramas
```bash
python -m scripts.generate_spectrograms samples/prueba1.ogg samples/prueba2.ogg
```

## Resultados (ASVspoof 2019 LA)

Entrenado durante 15 épocas sobre `train` (25,380 audios) seleccionando el mejor checkpoint por menor **EER** en `dev` (época 13):

| Conjunto | Muestras | Accuracy | EER | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Validación (`dev`) | 24,844 | 99.77% | 0.19% | 1.0000 |
| Evaluación (`eval`) | 71,237 | 84.11% | 9.50% | 0.9605 |

Matriz de confusión en `eval` (`Bonafide = 0`, `Deepfake = 1`):
```text
[[ 7238,   117],
 [11200, 52682]]
```

## Pruebas

```bash
pip install pytest ruff
ruff check .
pytest
```
