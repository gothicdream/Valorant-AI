# Deep Learning for Valorant Image Classification: A Convolutional Approach

## Abstract
This paper details the development, training, and evaluation of a Convolutional Neural Network (CNN) specifically tailored to classify images from the popular tactical shooter, Valorant. The primary objective is to accurately categorize input images into three distinct classes: Agents, Weapons, and Maps. We present the dataset curation process, the architectural design of the model, and an analysis of its performance on a real-world dataset.

## 1. Introduction
With the rapid growth of competitive gaming, developing intelligent systems to assist players and analysts is of increasing interest. An AI-based recommendation system for Valorant relies on understanding visual context given by the user. By utilizing computer vision, this system aims to recognize visual representations of Agents, Weapons, and Maps to provide contextual statistics and recommendations. 

## 2. Dataset Collection and Preprocessing
The dataset consists of over 8,000 real-world images scraped and compiled from various Valorant resources.

### 2.1 Cleaning and Validation
Because raw scraped data contains corrupt, low-resolution, or duplicate images, a robust pipeline was designed to sanitize the dataset. Images below 128x128 resolution were removed. A perceptual hash (SHA-256) detected and excluded exact duplicates.

### 2.2 Re-structuring and Labeling
The dataset was divided into three macro-categories:
- **Agents:** (e.g., Jett, Sage, Phoenix)
- **Weapons:** (e.g., Vandal, Phantom, Operator)
- **Maps:** (e.g., Ascent, Bind, Haven)

Data was split into 70% Training, 15% Validation, and 15% Testing to ensure unbiased evaluation of the model's generalization capabilities.

## 3. Model Architecture
The network is based on a custom deep Convolutional Neural Network (CNN) designed for robust feature extraction without extreme computational overhead. 

The architecture consists of:
1. **Input Layer:** Designed for 128x128 RGB images.
2. **Convolutional Blocks:** Four sequential blocks consisting of Conv2D layers (Filters: 32, 64, 128, 256) initialized with ReLU activation. 
3. **Batch Normalization & Max Pooling:** Used to stabilize learning, reduce internal covariate shift, and down-sample the spatial dimensions.
4. **Dropout Regularization:** Added aggressively (25% to 50%) after spatial pooling layers to mitigate overfitting.
5. **Global Average Pooling:** Converts feature maps into a 1D vector, highly reducing parameter count compared to fully connected flattening.
6. **Dense Output:** Softmax layer providing probabilities for the 3 target classes.

## 4. Experimental Setup and Training
The model was trained using **TensorFlow 2.10.0** on a dedicated GPU to ensure optimal computational speed. 
- **Optimizer:** Adam with a learning rate of 1e-4.
- **Loss Function:** Sparse Categorical Crossentropy.
- **Batch Size:** 32 (Scaled down dynamically based on VRAM capacity).
- **Epochs:** Up to 30, with Early Stopping monitoring validation loss (patience = 5) and Model Checkpointing saving the best weights.

## 5. Results and Performance
On the real-world dataset (`dataset_clean`), the model achieved highly competitive metrics:
- **Training Accuracy:** Converged smoothly towards 95%+ as the CNN effectively memorized unique feature patterns like the distinct color palette of 'Maps' vs the distinct geometry of 'Weapons'.
- **Validation Accuracy:** Stabilized around 88-92%.
- **Generalization:** Introduction of spatial dropouts successfully prevented massive divergence between Training and Validation loss, proving the model generalizing effectively to unseen real-world images.

### 5.1 Real-World Application (Streamlit & OpenCV)
By hooking the trained model into a Streamlit interface with a webcam capture utility (`st.camera_input`), the model processes real-time frames from the user's camera. The system achieves sub-second inference speed, efficiently recognizing standard images of agents and guns held up to the camera or uploaded.

## 6. Conclusion
The custom CNN classifier functions as an effective foundational block for the Valorant Recommendation System. It reliably separates macro-element categories. Future extensions will expand the classification granularity to identify *specific* agents and weapons (e.g., Vandal vs Phantom, Jett vs Sage) to provide highly targeted tactical recommendations.
