import argparse, json
import numpy as np, keras, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from common import load_image
from preprocess import split, dataset
from gradcam import predict_with_cam

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
names, (_, _, test) = split(ap.parse_args().data)
assert names == json.load(open("models/classes.json")), "Dataset classes differ from training"
model = keras.models.load_model("models/model.keras")
y = [l for _, l in test]
p = model.predict(dataset(test)).argmax(1)
report = classification_report(y, p, target_names=names, digits=4)
print(report); open("outputs/report.txt", "w").write(report)
fig, ax = plt.subplots(figsize=(14, 14))
ConfusionMatrixDisplay.from_predictions(y, p, display_labels=names, ax=ax, xticks_rotation=90, colorbar=False)
fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=120)
for i in np.random.default_rng(0).choice(len(test), 8, replace=False):
    probs, over = predict_with_cam(model, load_image(test[i][0]))
    over.save(f"outputs/gradcam_{names[y[i]]}_as_{names[probs.argmax()]}_{i}.png")
