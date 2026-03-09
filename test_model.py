import os
import sys

# Windows GPU fix
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CUDNN_USE_AUTOTUNE"] = "0"

import ctypes
dll_path = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "Scripts", "zlibwapi.dll")
if os.path.exists(dll_path):
    try:
        ctypes.CDLL(dll_path)
    except Exception:
        pass

import tensorflow as tf

model_path = r"F:\Programming\Artificial intelligence projects\AI based recommendation system\valorant_agent_classifier.h5"
try:
    model = tf.keras.models.load_model(model_path)
    print("SUCCESS")
    print("OUTPUT SHAPE:", model.output_shape)
    print("NUM LAYERS:", len(model.layers))
except Exception as e:
    print("ERROR:", e)
