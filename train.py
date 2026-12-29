import argparse, json
import keras
from keras import layers
from common import Prep, SIZE
from preprocess import split, dataset

BACKBONES = {"efficientnet": keras.applications.EfficientNetB0,
             "resnet50": keras.applications.ResNet50, "vgg16": keras.applications.VGG16}

def build(arch, n):
    inp = keras.Input((*SIZE, 3))
    x, base = Prep(arch)(inp), None
    if arch == "cnn":
        for f in (32, 64, 128, 256):
            x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
    else:
        base = BACKBONES[arch](include_top=False, weights="imagenet", input_tensor=x)
        for l in base.layers: l.trainable = False
        x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(.3)(x)
    return keras.Model(inp, layers.Dense(n, activation="softmax")(x)), base

def fit(model, lr, epochs, tr, va):
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", ["accuracy"])
    model.fit(tr, validation_data=va, epochs=epochs, callbacks=[
        keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint("models/model.keras", save_best_only=True)])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="efficientnet", choices=["cnn", *BACKBONES])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--fine-tune", type=int, default=5)
    a = ap.parse_args()
    names, (train, val, _) = split(a.data)
    json.dump(names, open("models/classes.json", "w"), indent=2)
    tr, va = dataset(train, True), dataset(val)
    model, base = build(a.arch, len(names))
    fit(model, 1e-3, a.epochs, tr, va)
    if base and a.fine_tune:
        for l in base.layers[-30:]:
            l.trainable = not isinstance(l, layers.BatchNormalization)
        fit(model, 1e-5, a.fine_tune, tr, va)
    model.save("models/model.keras")
