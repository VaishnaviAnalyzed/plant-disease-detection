# Automated Plant Disease Detection

## Run (Python 3.11)
    pip install -r requirements.txt
    python -c "import kagglehub; print(kagglehub.dataset_download('emmarex/plantdisease'))"
    python train.py --data <printed path>        # use a GPU, e.g. Colab
    python evaluate.py --data <printed path>
    python app.py                                # http://localhost:5000

Baseline and alternatives: `--arch cnn|resnet50|vgg16|efficientnet`.
Each run overwrites models/model.keras, so copy it between experiments.

## Deploy
Train first so models/ is filled, then deploy the folder with the Dockerfile
(Google Cloud Run, Render, etc.). Give it at least 2 GB of memory.
