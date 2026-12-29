# Project report

## Problem and users
Manual crop inspection is slow and error prone. This web app detects disease from a leaf photo for farmers, agri-tech startups, students and rural communities.

## Dataset
PlantVillage, kaggle.com/datasets/emmarex/plantdisease. This copy covers pepper, potato and tomato (15 classes), not the 38 classes / ~54,000 images stated in the brief.

## Method
224x224 resize, 0-1 normalisation; flip, rotation, zoom and brightness augmentation; 70/15/15 stratified split. Baseline CNN, then EfficientNetB0 transfer learning with fine-tuning of the last layers. Grad-CAM for explanation.

## Results (fill in after running)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline CNN | | | | |
| EfficientNetB0 | | | | |

Prediction latency: ___ ms. Usability feedback: ___
Attach outputs/confusion_matrix.png and Grad-CAM images.

## Limitations
Images have plain backgrounds, so field photos will likely score lower. The app cannot reject non-leaf or unsupported-crop photos.

## Timeline (suggested)
Week 1 data; week 2 baseline; week 3 transfer learning and evaluation; week 4 web app; week 5 deployment and report.
