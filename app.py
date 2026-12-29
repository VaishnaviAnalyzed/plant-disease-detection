import base64, io, json, time
import keras, numpy as np, tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image
from common import SIZE
from gradcam import predict_with_cam
from recommend import advise

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
try:
    model = keras.models.load_model("models/model.keras")
    names = json.load(open("models/classes.json"))
except (OSError, ValueError) as e:
    model, names = None, []
    print("Model not loaded. Run train.py first.", e)

def pretty(n): return " ".join(n.replace("_", " ").split())

@app.get("/")
def home(): return render_template("index.html")

@app.post("/api/predict")
def predict():
    if model is None: return jsonify(error="No trained model yet. Run train.py, then restart."), 503
    try:
        pic = Image.open(request.files["image"].stream).convert("RGB")
    except Exception:
        return jsonify(error="Choose a JPG or PNG leaf photo."), 400
    start = time.time()
    img = tf.image.resize(np.asarray(pic, "float32"), SIZE) / 255.0
    probs, over = predict_with_cam(model, img)
    top = probs.argsort()[::-1][:3]
    buf = io.BytesIO(); over.save(buf, "PNG")
    return jsonify(label=pretty(names[top[0]]), advice=advise(names[top[0]]),
        top=[{"label": pretty(names[i]), "score": float(probs[i])} for i in top],
        heatmap="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        ms=round((time.time() - start) * 1000))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
