import tensorflow as tf, keras
from keras import layers
SIZE = (224, 224)

@keras.saving.register_keras_serializable()
class Prep(layers.Layer):
    """Turns 0-1 pixels into what each backbone expects."""
    def __init__(self, arch, **kw):
        super().__init__(**kw); self.arch = arch
    def call(self, x):
        if self.arch == "cnn": return x
        x = x * 255.0
        if self.arch == "efficientnet": return x  # rescales internally
        return x[..., ::-1] - tf.constant([103.939, 116.779, 123.68])
    def get_config(self):
        return {**super().get_config(), "arch": self.arch}

def load_image(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, SIZE) / 255.0
