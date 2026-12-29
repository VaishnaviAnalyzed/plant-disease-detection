import random
from pathlib import Path
import tensorflow as tf
from keras import layers, Sequential
from common import load_image

EXT = {".jpg", ".jpeg", ".png"}

def is_img(p): return p.suffix.lower() in EXT

def class_dirs(root):
    """Pick the one folder holding the most class folders (avoids duplicate copies)."""
    dirs = [Path(root), *[p for p in Path(root).rglob("*") if p.is_dir()]]
    subs = lambda d: sorted(c for c in d.iterdir() if c.is_dir() and any(map(is_img, c.iterdir())))
    return max((subs(d) for d in dirs), key=len)

def split(root, seed=42):
    classes = class_dirs(root)
    parts = [[], [], []]  # 70/15/15, stratified
    for label, d in enumerate(classes):
        files = sorted(str(p) for p in d.iterdir() if is_img(p))
        random.Random(seed).shuffle(files)
        a, b = int(.7 * len(files)), int(.85 * len(files))
        for part, chunk in zip(parts, (files[:a], files[a:b], files[b:])):
            part += [(f, label) for f in chunk]
    return [c.name for c in classes], parts

augment = Sequential([
    layers.RandomFlip(), layers.RandomRotation(.15), layers.RandomZoom(.15),
    layers.RandomBrightness(.15, value_range=(0, 1))])

def dataset(items, train=False, batch=32):
    paths, labels = zip(*items)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if train: ds = ds.shuffle(len(paths))
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if train: ds = ds.map(lambda x, y: (augment(x, training=True), y))
    return ds.prefetch(tf.data.AUTOTUNE)
