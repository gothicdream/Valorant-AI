"""
Minimal training script to run outside Jupyter. Run from project root:
  python train_standalone.py
If this crashes, note the exit code or any error in the terminal.
"""
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import load_img, img_to_array

DATASET_PATH = "dataset"
IMG_SIZE = (64, 64)
BATCH_SIZE = 2
num_classes = 3

# Load data from disk (same as notebook)
_folders = [f for f in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, f))]
_folders.sort()
_paths = []
for lb, name in enumerate(_folders):
    d = os.path.join(DATASET_PATH, name)
    for f in os.listdir(d):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            _paths.append((os.path.join(d, f), lb))
import random
random.seed(42)
random.shuffle(_paths)
_split = int(0.8 * len(_paths))
_train_paths, _val_paths = _paths[:_split], _paths[_split:]

def load_batch(path_label_list):
    x, y = [], []
    for p, l in path_label_list:
        img = load_img(p, target_size=IMG_SIZE, color_mode='rgb')
        x.append(img_to_array(img))
        y.append(l)
    return np.array(x, dtype=np.float32), np.array(y, dtype=np.int32)

train_x, train_y = load_batch(_train_paths[:20])  # minimal
val_x, val_y = load_batch(_val_paths[:10])
print("Data shapes:", train_x.shape, train_y.shape)

# Same small model as notebook (CNN with GlobalAveragePooling2D)
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(64, 64, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.35),
    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax'),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

print("Running one train_on_batch...")
loss, acc = model.train_on_batch(train_x[:BATCH_SIZE], train_y[:BATCH_SIZE])
print("OK - loss:", loss, "acc:", acc)
print("Done.")
