# 🍃 Betel Leaf Disease Classification using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.0-red.svg)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **state-of-the-art** deep learning system for multi-class betel leaf disease classification using transfer learning with EfficientNetV2B3, achieving **98.44% test accuracy** with comprehensive evaluation metrics and model interpretability features.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Performance](#-results--performance)
- [Project Structure](#-project-structure)
- [Advanced Features](#-advanced-features)
- [Model Export](#-model-export)
- [Future Improvements](#-future-improvements)
- [Citation](#-citation)
- [License](#-license)

---

## 🎯 Overview

**Project Name:** BetelNet - Intelligent Betel Leaf Disease Classification System

Betel leaf (*Piper betle*) is an economically important crop in South and Southeast Asia, used in traditional medicine, religious ceremonies, and cultural practices. Early detection of diseases is crucial for:

- 🌱 **Reducing crop loss** and improving yield
- 💰 **Maximizing farmer income** through timely intervention
- 🔬 **Enabling precision agriculture** with automated monitoring
- 📊 **Disease pattern analysis** for agricultural research

### Problem Statement

Manual inspection of betel leaves for disease detection is:
- Time-consuming and labor-intensive
- Requires expert knowledge
- Prone to human error
- Not scalable for large plantations

### Solution

**BetelNet** is a research-grade, production-ready deep learning model that:
- ✅ Automatically classifies betel leaves into **4 disease categories**
- ✅ Achieves **98.44% accuracy** on unseen test data
- ✅ Provides **interpretable predictions** using Grad-CAM visualization
- ✅ Supports **real-time inference** with GPU acceleration
- ✅ Includes **Test Time Augmentation (TTA)** for robust predictions

---

## ⭐ Key Features

### 🔬 Research-Grade Implementation
- **Transfer Learning** with ImageNet pre-trained EfficientNetV2B3
- **Mixed Precision Training** (FP16) for faster training and reduced memory
- **Advanced Data Augmentation** pipeline with multiple techniques
- **Cosine Learning Rate Schedule** with warmup for optimal convergence
- **Class Weighting** to handle imbalanced datasets
- **Comprehensive Metrics**: Accuracy, Precision, Recall, AUC, Top-K Accuracy

### 🎨 Model Interpretability
- **Grad-CAM Visualizations** showing what the model focuses on
- **Confusion Matrices** for detailed error analysis
- **ROC Curves** for multi-class performance evaluation
- **Per-Class Metrics** for understanding disease-specific performance

### 🚀 Production-Ready Features
- **Multiple Model Export Formats** (Keras, H5, Weights-only)
- **Test Time Augmentation (TTA)** for robust inference
- **Versioned Model Saving** with automatic versioning
- **Comprehensive Logging** with TensorBoard and CSV
- **Easy Model Loading** with clear instructions

---

## 📊 Dataset

### Dataset Overview

The dataset consists of **betel leaf images** organized into **4 disease classes**:

```
Betel_Leaf_Image/
├── Class 1/    # Disease type 1
├── Class 2/    # Disease type 2
├── Class 3/    # Disease type 3
└── Class 4/    # Disease type 4
```

> **Note:** The `Betel_Leaf_Image/` dataset folder is excluded from the Git repository via `.gitignore` due to its large size. If you're cloning this repository, you'll need to obtain the dataset separately or use your own betel leaf images.

### Dataset Statistics

| Split | Batches | Images (approx) | Percentage |
|-------|---------|-----------------|------------|
| **Training** | Variable | ~70% | 70% |
| **Validation** | Variable | ~15% | 15% |
| **Testing** | Variable | ~15% | 15% |

### Image Specifications

- **Resolution**: 384×384 pixels (high resolution for better feature extraction)
- **Color Space**: RGB (3 channels)
- **Format**: Standard image formats (JPG, PNG)
- **Batch Size**: 16 (optimized for mixed precision training)

### Data Preprocessing

1. **Resizing**: All images resized to 384×384
2. **Normalization**: Pixel values normalized using ImageNet statistics
   - Mean: [0.485, 0.456, 0.406]
   - Std: [0.229, 0.224, 0.225]
3. **Augmentation**: Applied only during training (see below)
4. **Batching**: Grouped into batches of 16
5. **Caching & Prefetching**: Optimized for performance

### Data Augmentation Pipeline

**Training Augmentations** (Applied randomly):
- Geometric: Random rotation (90°), flips, transpose, shift-scale-rotate
- Advanced Geometric: Elastic transforms, grid distortion, optical distortion
- Color: Hue-saturation-value shifts, color jitter, RGB shifts
- Blur & Noise: Motion blur, Gaussian blur, Gaussian noise
- Lighting: Random brightness/contrast, gamma correction, CLAHE
- Regularization: Coarse dropout (cutout)

**Validation/Test**: Normalization only (no augmentation)

---

## 🏗️ Model Architecture

### Overview

**BetelNet** uses a **transfer learning** approach with state-of-the-art architecture:

```
Input Image (384×384×3)
        ↓
EfficientNetV2B3 Backbone (ImageNet Pre-trained)
        ↓
Global Average Pooling
        ↓
Dense(512) + BatchNorm + ReLU + Dropout(0.3)
        ↓
Dense(256) + BatchNorm + ReLU + Dropout(0.15)
        ↓
Dense(4, softmax, dtype=float32)
        ↓
Output (4 classes)
```

### Architecture Details

#### 1. **Backbone: EfficientNetV2B3**
- Pre-trained on ImageNet (1.4M images, 1000 classes)
- Efficient architecture with compound scaling
- **Fine-tuning**: Last 40 layers trainable
- Frozen early layers preserve low-level features

#### 2. **Classification Head**
- **Global Average Pooling**: Reduces spatial dimensions
- **Dense Layer 1**: 512 units with L2 regularization (1e-4)
- **Dense Layer 2**: 256 units with L2 regularization (1e-4)
- **Batch Normalization**: After each dense layer for stability
- **Dropout**: 0.3 → 0.15 for regularization
- **Output Layer**: 4 units with softmax (float32 for numerical stability)

### Model Parameters

- **Total Parameters**: ~10-12M (depends on backbone)
- **Trainable Parameters**: ~40% (last layers + classification head)
- **Model Size**: ~45-50 MB
- **Inference Time**: ~50-100ms per image (GPU)

### Training Configuration

| Hyperparameter | Value | Description |
|----------------|-------|-------------|
| **Image Size** | 384×384 | High resolution for detail |
| **Batch Size** | 16 | Optimized for mixed precision |
| **Epochs** | 100 | With early stopping |
| **Initial LR** | 1e-4 | Starting learning rate |
| **Min LR** | 1e-7 | Minimum learning rate |
| **Warmup Epochs** | 5 | Gradual LR increase |
| **Optimizer** | AdamW | With weight decay (1e-4) |
| **Loss** | CategoricalCrossentropy | With label smoothing (0.1) |
| **Gradient Clipping** | 1.0 | clipnorm for stability |
| **Mixed Precision** | Enabled | FP16 compute, FP32 output |

---

## 💻 Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM
- 5GB+ free disk space

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Betel-Leaf-disease-CNN-model.git
cd Betel-Leaf-disease-CNN-model
```

### Step 2: Create Virtual Environment (Recommended)

**Using Conda:**
```bash
conda create -n betel python=3.10
conda activate betel
```

**Using venv:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Core Dependencies:**
- `tensorflow>=2.20.0`
- `keras>=3.0.0`
- `numpy>=1.24.0`
- `pandas>=2.0.0`
- `matplotlib>=3.7.0`
- `seaborn>=0.12.0`
- `scikit-learn>=1.3.0`
- `albumentations>=1.3.0` (for advanced augmentation)
- `jupyter>=1.0.0`

### Step 4: Verify GPU Setup (Optional but Recommended)

```python
import tensorflow as tf
print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
```

---

## 🚀 Usage

### 1. Training the Model

#### Option A: Using Jupyter Notebook (Recommended)

```bash
jupyter notebook training.ipynb
```

Run all cells sequentially to:
1. ✅ Load and explore the dataset
2. ✅ Visualize class distribution
3. ✅ Split data into train/val/test sets
4. ✅ Build the model architecture
5. ✅ Configure callbacks and learning rate schedule
6. ✅ Train the model with all advanced techniques
7. ✅ Evaluate on test set
8. ✅ Generate visualizations (confusion matrix, ROC curves, Grad-CAM)
9. ✅ Export the trained model

#### Option B: Using Python Script

```python
# Load the trained model
import tensorflow as tf
from tensorflow import keras

model = keras.models.load_model('models/betel_disease_<timestamp>_best.keras')
```

### 2. Making Predictions

#### Single Image Prediction

```python
from tensorflow import keras
import tensorflow as tf
import numpy as np

# Load model
model = keras.models.load_model('model/1/saved_model.keras')

# Load and preprocess image
img = tf.keras.preprocessing.image.load_img(
    'path/to/betel_leaf.jpg',
    target_size=(384, 384)
)
img_array = tf.keras.preprocessing.image.img_to_array(img)
img_array = tf.expand_dims(img_array, 0)  # Create batch

# Predict
predictions = model.predict(img_array)
predicted_class_idx = np.argmax(predictions[0])
confidence = predictions[0][predicted_class_idx]

print(f"Predicted Class: {class_names[predicted_class_idx]}")
print(f"Confidence: {confidence*100:.2f}%")
```

#### Batch Prediction with TTA

```python
# Use Test Time Augmentation for more robust predictions
predictions_tta = predict_with_tta(model, img_array, n_augments=10)
predicted_class_idx = np.argmax(predictions_tta)
confidence = predictions_tta[predicted_class_idx]
```

### 3. Visualizing Predictions

```python
import matplotlib.pyplot as plt

# Display image with prediction
plt.figure(figsize=(8, 8))
plt.imshow(img)
plt.title(f"Prediction: {class_names[predicted_class_idx]}\nConfidence: {confidence*100:.2f}%")
plt.axis('off')
plt.show()
```

### 4. Model Evaluation

```python
# Evaluate on test set
test_results = model.evaluate(test_ds, verbose=1)

print("\nTest Set Results:")
for metric_name, value in zip(model.metrics_names, test_results):
    print(f"{metric_name}: {value:.4f}")
```

---

## 📈 Results & Performance

### Test Set Performance

| Metric | Value | Description |
|--------|-------|-------------|
| **Test Accuracy** | **98.44%** | Overall classification accuracy |
| **Test Loss** | **0.0590** | Categorical cross-entropy loss |
| **Precision** | **98.44%** | Positive prediction accuracy |
| **Recall** | **98.44%** | True positive rate |
| **AUC Score** | **99.90%** | Area under ROC curve |
| **Top-2 Accuracy** | **100.0%** | Correct class in top 2 predictions |

### Training History

The model shows excellent learning progression with steady improvement across all metrics:

![Training History](assets/training_history.png)

**Key Observations:**
- **Smooth convergence**: No signs of overfitting or instability
- **Consistent improvement**: Validation metrics track training metrics closely
- **Optimal stopping**: Early stopping prevents overtraining

### Training Progress

- **Initial Accuracy**: ~20-30% (epoch 1)
- **Mid Training**: ~85-90% (epoch 20-30)
- **Final Accuracy**: ~98% (convergence)
- **Best Validation Accuracy**: Achieved around epoch 40-60
- **Early Stopping**: Activates if no improvement for 15 epochs

### Confusion Matrix

Detailed analysis of model predictions showing excellent classification performance:

![Confusion Matrix](assets/confusion_matrix.png)

**Analysis:**
- **Diagonal dominance**: High accuracy across all classes
- **Minimal confusion**: Very few misclassifications
- **Balanced performance**: No class is significantly worse

### Per-Class Performance

![Per-Class Metrics](assets/per_class_metrics.png)

Detailed metrics showing:
- **High precision and recall** across all disease classes
- **Minimal confusion** between disease types
- **Balanced performance** - no class significantly worse than others
- **F1-scores** consistently above 95% for all classes

### ROC Curves

Multi-class ROC analysis demonstrating excellent discrimination capability:

![ROC Curves](assets/roc_curves.png)

**Highlights:**
- **AUC ≈ 0.99-1.00** for all classes
- **Near-perfect discrimination** between classes
- **Micro-average AUC**: 99.90%

### Model Interpretability - Grad-CAM Visualizations

Understanding what the model focuses on during classification:

![Grad-CAM Visualizations](assets/gradcam_visualizations.png)

**Insights:**
- Model focuses on **disease-affected regions** of leaves
- Attention maps highlight **relevant symptoms**
- Consistent focus patterns across similar diseases
- Green borders = Correct predictions | Red borders = Incorrect predictions

### Sample Predictions with Test Time Augmentation

Real-world prediction examples showing robust performance:

![Sample Predictions](assets/sample_predictions_tta.png)

**Key Features:**
- High confidence predictions (>90%)
- Correct classification across diverse leaf samples
- Robust to various imaging conditions
- TTA improves prediction stability

### Model Characteristics

✅ **Strengths:**
- Excellent generalization to unseen data (98.44% test accuracy)
- Low false positive/negative rates
- Robust to various imaging conditions
- Fast inference time (~50-100ms per image)
- Interpretable predictions with Grad-CAM
- High confidence in correct predictions

⚠️ **Considerations:**
- Requires good quality images (clear, well-lit)
- Performance may vary with significantly different leaf orientations
- Dataset-specific (trained on specific betel leaf varieties)
- Works best with images similar to training distribution

---

## 📁 Project Structure

```
Betel-Leaf-disease-CNN-model/
│
├── training.ipynb              # Main training notebook (fully documented)
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
│
├── assets/                     # Images for README (included in repo)
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── per_class_metrics.png
│   ├── roc_curves.png
│   ├── gradcam_visualizations.png
│   └── sample_predictions_tta.png
│
├── Betel_Leaf_Image/          # Dataset directory (excluded from Git)
│   ├── Class_1/               # Disease category 1
│   ├── Class_2/               # Disease category 2
│   ├── Class_3/               # Disease category 3
│   └── Class_4/               # Disease category 4
│
├── model/                      # Exported models (excluded from Git)
│   ├── 1/
│   │   └── saved_model.keras
│   ├── 2/
│   │   └── saved_model.keras
│   └── ...
│
├── models/                     # Training checkpoints (excluded from Git)
│   └── betel_disease_<timestamp>_best.keras
│
├── outputs/                    # Training outputs
│   └── betel_disease_<timestamp>/
│       ├── config.json
│       ├── training_log.csv
│       ├── training_history.png
│       ├── confusion_matrix.png
│       ├── classification_report.csv
│       ├── per_class_metrics.png
│       ├── roc_curves.png
│       ├── gradcam_visualizations.png
│       └── sample_predictions_tta.png
│
├── logs/                       # TensorBoard logs (excluded from Git)
│   └── betel_disease_<timestamp>/
│       └── (tensorboard files)
│
├── QUICK_START.md             # Quick start guide
├── TRAINING_GUIDE.md          # Detailed training guide
└── WSL_SETUP_GUIDE.md         # WSL setup instructions
```

**Note:** Folders marked as "excluded from Git" are listed in `.gitignore` to keep the repository size manageable.

---

## 🔬 Advanced Features

### 1. **Transfer Learning**
- Pre-trained EfficientNetV2B3 on ImageNet
- Fine-tuned last 40 layers for betel leaf domain
- Preserves low-level visual features while learning domain-specific patterns

### 2. **Mixed Precision Training**
- Uses FP16 for computation (2x faster)
- Uses FP32 for weights and gradients (numerical stability)
- Reduces memory usage by ~50%
- Output layer forced to FP32 for accuracy

### 3. **Advanced Optimization**
- **AdamW Optimizer** with weight decay regularization
- **Cosine Learning Rate Schedule** with warmup
  - Warmup: 5 epochs (gradual LR increase)
  - Cosine Decay: 95 epochs (smooth LR decrease)
- **Gradient Clipping** (clipnorm=1.0) prevents exploding gradients

### 4. **Regularization Techniques**
- **L2 Regularization** (1e-4) on dense layers
- **Dropout** (0.3 → 0.15) progressively reduced
- **Batch Normalization** for internal covariate shift
- **Label Smoothing** (0.1) prevents overconfidence
- **Class Weighting** handles imbalanced classes

### 5. **Callbacks & Monitoring**
- **ModelCheckpoint**: Saves best model based on validation accuracy
- **EarlyStopping**: Stops training if no improvement (patience=15)
- **ReduceLROnPlateau**: Backup LR reduction (patience=5)
- **TensorBoard**: Real-time training visualization
- **CSVLogger**: Training history in CSV format
- **LearningRateScheduler**: Custom cosine schedule

### 6. **Model Interpretability**
- **Grad-CAM**: Visualizes what the model focuses on
- **Confusion Matrix**: Detailed error analysis
- **ROC Curves**: Per-class performance curves
- **Classification Report**: Precision, recall, F1-score per class

### 7. **Test Time Augmentation (TTA)**
- Applies multiple augmentations during inference
- Averages predictions for robustness
- Improves accuracy by ~1-2%
- Configurable number of augmentations

---

## 💾 Model Export

The training notebook automatically exports models in multiple formats:

### Export Formats

1. **model.keras** (Recommended)
   - Keras 3 native format
   - Best for loading in Keras 3
   - Smallest file size

2. **model.h5**
   - Legacy H5 format
   - Compatible with older TensorFlow/Keras versions
   - Widely supported

3. **model.weights.h5**
   - Weights only (no architecture)
   - Useful for transfer learning
   - Requires architecture definition

4. **architecture.json**
   - Model structure in JSON
   - Human-readable
   - Can be used to recreate model

5. **class_names.json**
   - Disease class labels
   - Maps indices to class names

6. **training_config.json**
   - All hyperparameters
   - Training settings
   - Performance metrics

### Loading Saved Models

**Keras 3 Format (Recommended):**
```python
model = keras.models.load_model('model/1/saved_model.keras')
```

**H5 Format (Legacy):**
```python
model = keras.models.load_model('models/betel_disease_<timestamp>_best.h5')
```

**Weights Only:**
```python
# First create model architecture
model = create_advanced_model(...)
# Then load weights
model.load_weights('model/1/model.weights.h5')
```

---

## 🔮 Future Improvements

### Short-term Enhancements
1. **Dataset Expansion**
   - Collect more images for each class (target: 1000+ per class)
   - Include more disease types
   - Capture images in various lighting conditions

2. **Model Ensemble**
   - Train multiple architectures (EfficientNet, ResNet, ConvNeXt)
   - Combine predictions for better accuracy
   - Reduce model variance

3. **Hyperparameter Optimization**
   - Use Optuna or Ray Tune for automated tuning
   - Optimize learning rate, batch size, dropout rates
   - Find optimal augmentation parameters

### Medium-term Enhancements
4. **Multi-Task Learning**
   - Disease classification + severity estimation
   - Disease localization (bounding boxes)
   - Multiple diseases per leaf

5. **Model Compression**
   - Quantization (INT8) for mobile deployment
   - Knowledge distillation to smaller models
   - Pruning for faster inference

6. **Web/Mobile Deployment**
   - Flask/FastAPI REST API
   - React/Vue.js web interface
   - TensorFlow Lite for mobile apps
   - Edge deployment (Raspberry Pi)

### Long-term Research
7. **Advanced Architectures**
   - Vision Transformers (ViT, Swin Transformer)
   - Self-supervised pre-training on unlabeled betel leaves
   - Few-shot learning for rare diseases

8. **Explainable AI**
   - LIME, SHAP for model explanations
   - Attention visualizations
   - Disease symptom highlighting

9. **Real-time Monitoring System**
   - Integration with IoT sensors
   - Automated disease alerts
   - Crop health dashboard
   - Historical trend analysis

10. **Cross-domain Adaptation**
    - Transfer to other leaf diseases
    - Multi-crop disease detection
    - Generalized plant health assessment

---

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{betelnet2026,
  title={BetelNet: State-of-the-Art Betel Leaf Disease Classification},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/Betel-Leaf-disease-CNN-model},
  note={Research-grade deep learning model achieving 98.44\% accuracy}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **EfficientNetV2** architecture by Google Research
- **TensorFlow** and **Keras** teams for the excellent frameworks
- **ImageNet** dataset for pre-training
- Betel leaf farmers and agricultural researchers for domain knowledge
- Open-source community for various tools and libraries

---

## 📧 Contact

For questions, suggestions, or collaborations:

- **Email**: your.email@example.com
- **GitHub Issues**: [Create an issue](https://github.com/yourusername/Betel-Leaf-disease-CNN-model/issues)
- **LinkedIn**: [Your Profile](https://linkedin.com/in/yourprofile)

---

## 🌟 Star History

If you find this project helpful, please consider giving it a star ⭐

---

**Built with ❤️ for agricultural innovation and plant health monitoring**

*Last Updated: January 2026*
