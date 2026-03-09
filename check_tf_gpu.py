import json
import os
import time
import platform

import numpy as np
import tensorflow as tf


def main() -> None:
    """Small runtime probe to check TensorFlow GPU visibility."""
    #region agent log
    log_entry = {
        "id": f"log_{int(time.time() * 1000)}",
        "timestamp": int(time.time() * 1000),
        "location": "check_tf_gpu.py:main",
        "message": "TensorFlow GPU environment check",
        "data": {
            "python_version": platform.python_version(),
            "tf_version": tf.__version__,
            "numpy_version": np.__version__,
            "physical_devices": [str(d) for d in tf.config.list_physical_devices()],
            "gpus": [str(d) for d in tf.config.list_physical_devices('GPU')],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "runId": "initial",
        "hypothesisId": "H1-H5",
    }

    log_path = r"f:\Programming\Artificial intelligence projects\AI based recommendation system\.cursor\debug.log"
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except OSError:
        # If we cannot write logs, we still want the script to complete.
        pass
    #endregion

    print("TensorFlow version:", tf.__version__)
    print("Num GPUs:", len(tf.config.list_physical_devices("GPU")))
    print("GPUs:", tf.config.list_physical_devices("GPU"))


if __name__ == "__main__":
    main()

