"""
Valorant Image Classifier — Training Script
=============================================
Trains a deep CNN to classify Valorant images into 3 categories:
  Agents | Weapons | Maps

Uses TensorFlow with GPU acceleration.
Saves: valorant_model.h5, accuracy_graph.png, classes.json
"""
import os
import sys
import time
import json

# ──────────────────────────────────────────────
# GPU CONFIGURATION — must be set BEFORE importing TensorFlow
# ──────────────────────────────────────────────
# Allow TensorFlow to see GPU devices (comment the line below to force CPU)
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # Uncomment this to force CPU only
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"       # Suppress TF info/warning logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"      # Prevent DLL crashes on Windows
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"      # Fix CuDNN Profiling OOM crash

import tensorflow as tf
import ctypes
import os

# ──────────────────────────────────────────────
# Force load zlibwapi.dll before TF initializes
# ──────────────────────────────────────────────
# We copied the dll into the Scripts folder, let's load it from there explicitly
dll_path = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "Scripts", "zlibwapi.dll")
if os.path.exists(dll_path):
    try:
        ctypes.CDLL(dll_path)
        print(f"[INFO] Successfully loaded {dll_path} via ctypes.")
    except Exception as e:
        print(f"[WARN] Failed to load {dll_path} via ctypes: {e}")
else:
    print(f"[WARN] {dll_path} not found.")

from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, BatchNormalization, Rescaling
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no GUI window needed)
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────
# PATHS & HYPERPARAMETERS
# ──────────────────────────────────────────────
# Folder where this script lives: "Trained model with streamlit/"
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
# Project root: "AI based recommendation system/"
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
# Dataset with 3 class-subfolders: agents/, maps/, weapons/
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset_clean")

# Output files (all saved alongside this script)
MODEL_PATH  = os.path.join(SCRIPT_DIR, "valorant_model.h5")
GRAPH_PATH  = os.path.join(SCRIPT_DIR, "accuracy_graph.png")
CLASSES_PATH = os.path.join(SCRIPT_DIR, "classes.json")
HISTORY_PATH = os.path.join(SCRIPT_DIR, "history.json")

IMG_SIZE   = (64, 64)     # Resize all images to 64x64
BATCH_SIZE = 16           # Images per training step (halved for MobileNetV2 VRAM constraints)
EPOCHS     = 40           # Max epochs (EarlyStopping may halt sooner)
NUM_CLASSES = 3           # agents, maps, weapons


def setup_gpu():
    """
    Configure TensorFlow to use GPU memory dynamically.
    Prevents the common "out of memory" crash on Windows.
    """
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[INFO] TensorFlow {tf.__version__}")
    print(f"[INFO] GPUs detected: {len(gpus)}")
    for gpu in gpus:
        try:
            # Let TF allocate VRAM incrementally instead of grabbing it all at once
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  → Memory growth enabled on {gpu.name}")
        except RuntimeError as e:
            print(f"  → Could not set memory growth: {e}")
    if not gpus:
        print("[WARN] No GPU found — training will use CPU (much slower).")
    sys.stdout.flush()


def load_datasets():
    """
    Load images from the dataset/ directory.
    Automatically splits 80% for training, 20% for validation.
    Returns (train_ds, val_ds, class_names).
    """
    print(f"[INFO] Loading images from: {DATASET_DIR}")
    sys.stdout.flush()

    # Training split (80%)
    train_ds = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"     # Labels as integers: 0, 1, 2
    )

    # Validation split (20%)
    val_ds = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    class_names = train_ds.class_names     # e.g. ['agents', 'maps', 'weapons']
    print(f"[INFO] Classes: {class_names}")
    print(f"[INFO] Training batches : {tf.data.experimental.cardinality(train_ds).numpy()}")
    print(f"[INFO] Validation batches: {tf.data.experimental.cardinality(val_ds).numpy()}")
    sys.stdout.flush()

    # Performance: prefetch data while GPU trains on the current batch
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


from tensorflow.keras.applications import MobileNetV2

def build_model():
    """
    Build a Transfer Learning CNN using MobileNetV2.
    """
    # 1. Load the pre-trained MobileNetV2 model (without its top classifier)
    # MobileNet expects inputs in [-1, 1], so we don't need Rescaling(1./255).
    base_model = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model
    base_model.trainable = False

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
    ])

    # 2. Build the Model
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # Augment images
    x = data_augmentation(inputs)
    
    # Preprocess images to [-1, 1] for MobileNet
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Extract features using pre-trained weights
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    
    # Classifier Head
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    # Compile with Adam
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def plot_history(history):
    """
    Plot training & validation accuracy and loss side by side.
    Saves the figure as accuracy_graph.png.
    """
    acc     = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss    = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs  = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy subplot
    ax1.plot(epochs, acc,     "b-o", label="Training Accuracy")
    ax1.plot(epochs, val_acc, "r-o", label="Validation Accuracy")
    ax1.set_title("Accuracy Over Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    # Loss subplot
    ax2.plot(epochs, loss,     "b-o", label="Training Loss")
    ax2.plot(epochs, val_loss, "r-o", label="Validation Loss")
    ax2.set_title("Loss Over Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(GRAPH_PATH, dpi=150)
    print(f"[INFO] Saved accuracy graph → {GRAPH_PATH}")


def main():
    """
    Entry point:
      1) Configure GPU
      2) Load dataset
      3) Build CNN
      4) Train with EarlyStopping + Checkpointing
      5) Save model, graph, class names, and raw history
    """
    setup_gpu()

    train_ds, val_ds, class_names = load_datasets()

    # Persist class names so the Streamlit app can read them
    with open(CLASSES_PATH, "w") as f:
        json.dump(class_names, f)
    print(f"[INFO] Saved class names → {CLASSES_PATH}")
    sys.stdout.flush()

    model = build_model()
    model.summary()
    sys.stdout.flush()

    # Callbacks
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,                   # Stop if val_loss doesn't improve for 5 epochs
        restore_best_weights=True     # Roll back to the best epoch
    )
    checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,          # Only overwrite when val_accuracy improves
        verbose=1,
        save_format="h5"              # Explicit H5 format for TF 2.13+ compat
    )

    print(f"\n{'='*60}")
    print(f"  TRAINING START — {EPOCHS} max epochs, batch={BATCH_SIZE}")
    print(f"{'='*60}\n")
    sys.stdout.flush()

    t0 = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stop, checkpoint]
    )

    elapsed = time.time() - t0
    print(f"\n[INFO] Training finished in {elapsed:.1f}s")

    # Save the full training history as JSON (Streamlit can load it for interactive charts)
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HISTORY_PATH, "w") as f:
        json.dump(hist_dict, f, indent=2)
    print(f"[INFO] Saved training history → {HISTORY_PATH}")

    # Plot and save graphs
    plot_history(history)

    print("[DONE] All outputs saved. You can now launch the Streamlit dashboard.")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
