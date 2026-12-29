# Automated Plant Disease Detection

A deep learning web app that detects plant diseases from leaf photos.

## Features
- Upload a JPG or PNG leaf photo (up to 8 MB)
- Predicted disease with the top 3 confidence scores
- Grad-CAM heatmap showing where the model looked
- Suggested action for the detected disease
- EfficientNetB0 transfer learning, with CNN, ResNet50 and VGG16 options

## Dataset
[PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease): 15 classes of pepper, potato and tomato leaves. The dataset is not included in this repository.

## Project structure
| File | Purpose |
|---|---|
| `preprocess.py` | Data split and augmentation |
| `common.py` | Image loading and model input preparation |
| `train.py` | Model training and fine-tuning |
| `evaluate.py` | Metrics, confusion matrix and Grad-CAM samples |
| `gradcam.py` | Heatmap generation |
| `recommend.py` | Treatment suggestions |
| `app.py` | Flask backend |
| `templates/index.html` | Web page |
| `Dockerfile` | Container for deployment |
| `docs/REPORT.md` | Project report |

## Setup
```bash
pip install -r requirements.txt
```

## Train and evaluate
```bash
python train.py --data path/to/PlantVillage --epochs 10 --fine-tune 5
python evaluate.py --data path/to/PlantVillage
```
A GPU, such as the one in Google Colab, is recommended.

## Run the app
```bash
python app.py
```
Open http://localhost:5000. The app needs `models/model.keras` and `models/classes.json`, which training creates.

## Results
| Metric | Score |
|---|---|
| Accuracy | To be added |
| Precision (macro) | To be added |
| Recall (macro) | To be added |
| F1-score (macro) | To be added |

## Limitations
- The training images have plain backgrounds, so field photos may be less accurate.
- The app cannot reject non-leaf photos or unsupported crops.
- Predictions are a screening aid. Confirm with a local expert before treating crops.
