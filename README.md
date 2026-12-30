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

## Leaf conditions covered
These comparison graphics are AI-generated illustrations for reference. They are not dataset samples or model outputs.

### Tomato
![Tomato leaf disease comparison](images/tomato_diseases.png)

### Potato
![Potato leaf disease comparison](images/potato_diseases.png)

### Bell pepper
![Bell pepper leaf comparison](images/bell_pepper_diseases.png)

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
Measured on 3,101 test images.

| Metric | Score |
|---|---|
| Accuracy | 95.03% |
| Precision (macro) | 94.68% |
| Recall (macro) | 95.02% |
| F1-score (macro) | 94.70% |

## Limitations
- The training images have plain backgrounds, so field photos may be less accurate.
- The app cannot reject non-leaf photos or unsupported crops.
- Predictions are a screening aid. Confirm with a local expert before treating crops.
