import numpy as np, tensorflow as tf, keras, matplotlib
from PIL import Image

def predict_with_cam(model, img):
    """img: float tensor (224,224,3) in 0-1. Returns probabilities and overlay."""
    gm = keras.Model(model.inputs, [model.get_layer("gap").input, model.output])
    with tf.GradientTape() as tape:
        conv, preds = gm(img[None], training=False)
        score = preds[:, int(tf.argmax(preds[0]))]
    weights = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], img.shape[:2])[..., 0].numpy()
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    over = np.clip(.6 * img.numpy() + .4 * heat, 0, 1)
    return preds[0].numpy(), Image.fromarray((over * 255).astype("uint8"))
