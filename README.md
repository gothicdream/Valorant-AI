<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F1923,100:FF4655&height=210&section=header&text=VALORANT%20AI&fontSize=62&fontColor=FFFFFF&fontAlignY=39&animation=fadeIn&desc=COMPUTER%20VISION%20%2F%20DEEP%20LEARNING&descSize=15&descAlignY=63" width="100%" alt="VALORANT AI — Computer Vision / Deep Learning" />

# VALORANT AI

### See the game differently.

**A computer vision research project that explores how neural networks can recognize the visual world of VALORANT.**

[![Python](https://img.shields.io/badge/Python-0F1923?style=for-the-badge&logo=python&logoColor=FFD43B)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-0F1923?style=for-the-badge&logo=tensorflow&logoColor=FF6F00)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-0F1923?style=for-the-badge&logo=keras&logoColor=FF4655)](https://keras.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-0F1923?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-0F1923?style=for-the-badge&logo=streamlit&logoColor=FF4655)](https://streamlit.io/)

[![Stars](https://img.shields.io/github/stars/gothicdream/Valorant-AI?style=flat-square&color=FF4655&labelColor=0F1923)](https://github.com/gothicdream/Valorant-AI/stargazers)
[![Forks](https://img.shields.io/github/forks/gothicdream/Valorant-AI?style=flat-square&color=FF4655&labelColor=0F1923)](https://github.com/gothicdream/Valorant-AI/forks)
[![Last commit](https://img.shields.io/github/last-commit/gothicdream/Valorant-AI?style=flat-square&color=FF4655&labelColor=0F1923)](https://github.com/gothicdream/Valorant-AI/commits/main/)
![Scope](https://img.shields.io/badge/scope-image%20classification-FF4655?style=flat-square&labelColor=0F1923)

[Overview](#01--overview) · [Architecture](#03--architecture) · [Getting started](#06--getting-started) · [Roadmap](#08--roadmap)

</div>

---

## 01 / Overview

What if a neural network could learn to recognize the visual identity of a game?

**VALORANT AI** brings together data engineering, computer vision and deep learning in a project centered on the VALORANT universe. Its main model approach is a customized **MobileNetV2** using transfer learning, supported by utilities for dataset preparation, exploratory analysis, model experimentation and application prototyping.

This repository is designed around a practical machine learning challenge: turning unstructured game imagery into clean, categorized data that a model can learn from.

<div align="center">

| `22` | `17` | `10` | `49` |
| :---: | :---: | :---: | :---: |
| Agent labels | In-game weapon labels | Map labels | Configured classes |

<sub>Counts refer to the class configuration in <code>pipeline.py</code>, not verified trained-model coverage or evaluation results.</sub>

</div>

## 02 / Core capabilities

| Module | What it brings to the project |
| :--- | :--- |
| 🧠 **Transfer learning** | MobileNetV2-based image classification, as described in the project overview. |
| 🧹 **Dataset quality** | Image integrity and resolution validation, plus SHA-256 exact-file duplicate detection. |
| 🗂️ **Data organization** | Normalized class labels and category-based training, validation and test directories. |
| 📊 **Data intelligence** | Dataset summaries, distribution plots, logs and a cleaned CSV manifest. |
| 🔬 **Model experiments** | A standalone TensorFlow CNN smoke test and a saved-model loading test. |
| ⚙️ **PyTorch compatibility** | Custom dataset class with standard preprocessing and optional augmentation. |
| 🖥️ **Application prototype** | A dedicated directory for the trained model and Streamlit work. |
| ✨ **Gemini exploration** | A separate image-prompt API connectivity experiment. |

## 03 / Architecture

### From raw pixels to structured intelligence

```mermaid
flowchart TD
    A[Raw game images + CSV manifest] --> B[Image validation]
    B --> C[SHA-256 deduplication]
    C --> D[Label normalization]
    D --> E[Category-wise dataset]
    E --> F[Train / validation / test splits]
    F --> G[Dataset reports]
    F -. Model-ready data .-> H[Preprocessing and training experiments]
    H -. Project model approach .-> I[MobileNetV2 transfer learning]
    I -. Application layer .-> J[Streamlit prototype]

    classDef input fill:#0F1923,stroke:#FF4655,color:#FFFFFF,stroke-width:2px;
    classDef process fill:#202D39,stroke:#64748B,color:#FFFFFF;
    classDef output fill:#FF4655,stroke:#FF4655,color:#FFFFFF;
    class A input;
    class B,C,D,E,F,G,H,I process;
    class J output;
```

Solid arrows represent the inspected data pipeline. Dashed arrows describe the broader project direction rather than a verified, single-command integration.

### Model design concept

```mermaid
flowchart LR
    A[Input image] --> B[Model-specific preprocessing]
    B --> C[MobileNetV2 feature extractor]
    C --> D[Task-specific classifier]
    D --> E[Predicted class]
    classDef dark fill:#0F1923,stroke:#FF4655,color:#FFFFFF;
    classDef accent fill:#FF4655,stroke:#FF4655,color:#FFFFFF;
    class A,B,C,D dark;
    class E accent;
```

MobileNetV2 uses inverted residual blocks and depthwise separable convolutions to extract features efficiently. Transfer learning starts from pretrained visual representations rather than learning every feature from scratch.

The diagram is conceptual; exact layer settings, input shape and fine-tuning configuration of the saved MobileNetV2 model are not established by the inspected root scripts. The standalone CNN experiment is a **separate** model, not the MobileNetV2 training pipeline.

## 04 / Dataset engineering

The data pipeline has a configured minimum image size of **128 × 128 pixels** and produces a structured dataset grouped by category and split.

| Split | Configured proportion | Purpose |
| :--- | ---: | :--- |
| Training | 70% | Learn visual patterns |
| Validation | 15% | Tune model choices |
| Testing | 15% | Evaluate on held-out data |

```text
DATASET SPLIT  /  TARGET PROPORTIONS

TRAIN   ██████████████░░░░░░  70%
VAL     ███░░░░░░░░░░░░░░░░░  15%
TEST    ███░░░░░░░░░░░░░░░░░  15%
```

Actual proportions can vary with class counts and splitting behavior. The separate standalone CNN test uses its own 80/20 split and tiny sample.

## 05 / Repository structure

```text
Valorant-AI/
├── Trained model with streamlit/   # Model and application directory
├── Gun.png                        # Repository image asset
├── cleaner.py                     # Image validation and deduplication
├── restructure.py                 # Label normalization and dataset splitting
├── pipeline.py                    # Dataset preparation orchestrator
├── dataset_loader.py              # PyTorch Dataset and transforms
├── stats_viz.py                   # Dataset statistics and plots
├── train_standalone.py            # Small TensorFlow CNN smoke test
├── check_tf_gpu.py                # TensorFlow GPU diagnostics
├── test_model.py                  # Saved Keras model loading test
├── test_gemini.py                 # Gemini API experiment
└── .gitignore
```

<details>
<summary><strong>Generated data and report layout</strong></summary>

```text
Data/                              # Supply locally
├── valorant_images/
└── valorant_dataset.csv

dataset_clean/                     # Generated by pipeline.py
├── agents/
│   ├── train/<class>/
│   ├── val/<class>/
│   └── test/<class>/
├── weapons/
└── maps/

reports/                           # Generated by pipeline.py
├── pipeline.log
├── dataset_summary.json
├── clean_manifest.csv
└── distribution plots
```

</details>

## 06 / Getting started

### 1. Clone the repository

```bash
git clone https://github.com/gothicdream/Valorant-AI.git
cd Valorant-AI
```

### 2. Create a Python environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

No root dependency lockfile was visible in the inspected repository. The following is a starting set inferred from the scripts; choose Python and framework versions compatible with your operating system and accelerator.

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas pillow scikit-learn matplotlib seaborn tqdm
python -m pip install tensorflow torch torchvision streamlit
```

For the optional legacy Gemini experiment:

```bash
python -m pip install google-generativeai
```

The Gemini test references an older model and SDK; it may need updating before it will work. Consult the current [Gemini API documentation](https://ai.google.dev/gemini-api/docs). Never commit API keys.

### 4. Prepare your dataset

Supply your own appropriately licensed images under `Data/valorant_images/` and a CSV at `Data/valorant_dataset.csv` containing at least the columns `image_path` and `tag`. Paths must resolve relative to `Data/`.

Example manifest:

```csv
image_path,tag
valorant_images/jett_001.jpg,Jett
valorant_images/ascent_001.jpg,Ascent
```

Run the preparation workflow from the project root:

```bash
python pipeline.py
```

Inspect `dataset_clean/` and `reports/` for the generated data and quality reports. Use a fresh output directory when changing datasets to avoid mixing old and new files.

### 5. Explore the training and inference experiments

| Command / location | Purpose and prerequisites |
| :--- | :--- |
| `python check_tf_gpu.py` | Inspect the local TensorFlow GPU environment. |
| `python train_standalone.py` | Run a small three-class CNN smoke test; expects a separate `dataset/<class>/` layout with enough images. |
| `python test_model.py` | Load a Keras model; edit the hard-coded Windows model path to point to your local artifact first. |
| `python test_gemini.py` | Try the legacy Gemini image-prompt experiment with your own API key and a supported model/SDK. |
| [`Trained model with streamlit/`](https://github.com/gothicdream/Valorant-AI/tree/main/Trained%20model%20with%20streamlit) | Inspect the model/application files for the correct Streamlit entry point and model path. |

To launch a Streamlit application once you identify its actual entry point:

```bash
streamlit run <path-to-app.py>
```

The command is a template, not a verified filename. The root smoke test is not a full training command for the MobileNetV2 model.

<details>
<summary><strong>Optional: load the cleaned dataset in PyTorch</strong></summary>

```python
from dataset_loader import ValorantDataset, get_default_transform

images = ValorantDataset(
    root_dir="dataset_clean",
    category="agents",
    split="train",
    transform=get_default_transform(),
)

print("Images:", len(images))
print("Classes:", images.classes)
```

The provided default transform resizes images to 224 × 224 and applies ImageNet-style normalization. This is the PyTorch utility's preprocessing, not a verified requirement of the saved Keras model.

</details>

## 07 / Technology stack

| Layer | Technology |
| :--- | :--- |
| Language | Python |
| Deep learning | TensorFlow, Keras |
| Model approach | MobileNetV2, transfer learning |
| Dataset utilities | PyTorch, torchvision, Pillow |
| Data processing | NumPy, pandas, scikit-learn |
| Visualization | Matplotlib, seaborn |
| App prototyping | Streamlit |
| Optional AI experiment | Google Gemini API |

## 08 / Roadmap

Suggested next steps to turn the research prototype into a reproducible ML showcase:

- [x] Image validation and exact-file duplicate removal
- [x] Category-based dataset restructuring
- [x] Dataset statistics and reporting
- [x] PyTorch dataset and augmentation utilities
- [x] TensorFlow CNN and saved-model test scripts
- [ ] Publish reproducible MobileNetV2 training configuration and dependency lockfile
- [ ] Document the exact Streamlit launch command and add application screenshots
- [ ] Publish held-out accuracy, macro F1 and confusion matrices by category
- [ ] Evaluate class imbalance, near-duplicate leakage and prediction calibration
- [ ] Add automated tests and model artifact versioning
- [ ] Document an explicit project license

No accuracy, latency, dataset-size or GPU benchmark is claimed without a reproducible evaluation report.

## 09 / Contributing

Ideas, bug reports and improvements are welcome. If you find a problem in the pipeline or have a better approach to preprocessing, evaluation or offline image classification, start a conversation in [Issues](https://github.com/gothicdream/Valorant-AI/issues) or submit a [pull request](https://github.com/gothicdream/Valorant-AI/pulls).

Please include reproducible details and avoid uploading credentials, unlicensed datasets or large model artifacts without an appropriate storage strategy.

## 10 / Credits & responsible use

Created by **[gothicdream](https://github.com/gothicdream)**.

VALORANT and its game assets belong to Riot Games and their respective rights holders. This is an independent educational project, not affiliated with or endorsed by Riot Games. Use appropriately licensed imagery and keep experiments to permitted offline analysis; do not use the project to gain an unfair advantage in live matches.

No license file was visible at the repository root during review. Check with the repository owner before redistributing or reusing the code or model artifacts.

---

<div align="center">

### Built for curiosity. Engineered to learn.

**COMPUTER VISION · DEEP LEARNING · ESPORTS**

If this project interests you, consider giving it a ⭐ on [GitHub](https://github.com/gothicdream/Valorant-AI).

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F1923,100:FF4655&height=110&section=footer" width="100%" alt="Decorative red and navy footer" />

</div>
