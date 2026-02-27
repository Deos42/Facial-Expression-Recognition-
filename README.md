# Facial Expression Recognition (FER) using CNN with Transfer Learning(Full Fine-Tuning)

## Project Summary

This project implements a Facial Expression Recognition system using the **FER2013** dataset. The goal is to classify 48x48 grayscale images of faces into 7 emotional categories: Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise.

Instead of training a CNN from scratch, a pretrained **ResNet18 (ImageNet weights)** model is fully fine-tuned to leverage learned visual representations, improving convergence speed and performance.

This project demonstrates:

- Practical deep learning pipeline design
- Transfer learning & full fine-tuning
- Data augmentation strategies
- Model evaluation using classification metrics
- Confusion matrix analysis

---

## Dataset

- **Dataset:** FER2013 (Kaggle – msambare version)
- Images: 48×48 grayscale facial images
- Train/Test split provided in dataset
- 7 emotion classes

---

## Data Preprocessing

FER2013 images are grayscale (48×48), while ResNet18 expects 224×224 RGB inputs.

The following preprocessing steps were applied:

### Training Transforms

- Convert grayscale → 3 channels
- Resize to 224×224
- Random Horizontal Flip (augmentation)
- Random Rotation (±10°)
- Convert to Tensor
- Normalize using ImageNet mean & std

### Test Transforms

- Grayscale → 3 channels
- Resize to 224×224
- Convert to Tensor
- ImageNet normalization

### DataLoader Configuration

- Batch size: 64
- Shuffle: Enabled (train)
- Optimizer-friendly pipeline with GPU support

---

## Model Architecture

- **Base Model:** **ResNet18** (Pre-trained on ImageNet).
- **Transfer Learning Strategy:** **Full Fine-Tuning**.
  - All layers of the ResNet18 model were unfrozen (`requires_grad = True`) to allow the model to adapt to face-specific features.
  - The input images were converted from 1-channel grayscale to 3-channel RGB and resized to $224 \times 224$ to match ResNet's input requirements.
- **Head:** A final linear layer mapping 512 features to 7 classes.
- **Optimizer:** Adam
- **Learning Rate:** 1e-4
- **TRaining Epochs:** 15
- **Device:** CUDA(GPU)

---

## Model Choice Justification

- **ResNet18:** Since FER2013 images are low resolution, a shallower ResNet (18 instead of 50 or 101) was chosen to provide high performance without excessive parameter counts that would lead to immediate overfitting.
- **Full Fine-Tuning:** Emotion recognition relies on very specific facial landmarks (the curve of a lip or crinkle of an eye). Unfreezing the entire network allows the model to repurpose general edge-detection filters into specific facial-feature detectors.

---

## Results

- **Training Accuracy:** 94.87%.

```
Test Accuracy  : 0.6722
Precision      : 0.6770
Recall         : 0.6722
F1-score       : 0.6736
```

- **Key Observations:** The large gap between training and test accuracy suggests significant overfitting, a common issue with FER2013 due to noisy labels and varying lighting conditions.

## Performance Analysis

- Strong training convergence (94.87% train accuracy)
- Moderate generalization (67.22% test accuracy)
- Some class confusion observed between:
  - Fear ↔ Sad
  - Angry ↔ Sad
- Happy and Surprise show stronger separability

The performance gap indicates potential improvements via:

- Stronger augmentation
- Class balancing
- Learning rate scheduling
- Regularization techniques
- Deeper architectures (ResNet34 / EfficientNet)

---

## Key Takeaways

- Demonstrates practical transfer learning workflow
- Full fine-tuning improves feature adaptation
- Proper preprocessing is critical when adapting grayscale data to RGB CNNs
- Confusion matrix reveals emotion overlap patterns
- Strong applied deep learning project for ML / Quant / AI-focused roles

---

## Tech Stack

- Python
- PyTorch
- Torchvision
- CUDA
- Kaggle API
