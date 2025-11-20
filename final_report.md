# Crop Disease Classification - Final Report

## 1. Overview

This project builds a deep learning system for identifying crop diseases from leaf images.  
The solution is designed for **Syngenta’s farmer-facing mobile application**, where classification needs to be fast, accurate, and lightweight enough for offline or low-connectivity environments.

We trained multiple models, compared performance across accuracy and inference efficiency, and recommended the best model for deployment.

---

## 2. Dataset Summary

- Source: **PlantVillage Dataset**
- Classes Used: **15 crop disease categories** across Tomato, Potato, and Pepper
- Dataset split:

| Split | Count |
|-------|-------|
| Train | 13516 |
| Validation | 2386 |
| Test | 2807 |

### Key Observations

- Dataset is **well structured and balanced**, except a few classes with comparatively smaller sample size.
- Images are **lab-quality**, meaning generalization to real field images requires augmentation or domain adaptation.
- Diseases with visually similar symptoms (Early vs Late blight) are harder to distinguish.

---

## 3. Experimental Setup

| Component | Choice |
|----------|--------|
| Framework | TensorFlow 2.20 |
| Hardware | GTX 1650 (VRAM 4GB), CPU fallback |
| Image Size | 160 × 160 |
| Batch Size | 8 |
| Deployment Format | TFLite & Keras H5 |

Two training pipelines were developed:

1. **Baseline CNN** → Built from scratch  
2. **MobileNetV2** → Transfer learning + fine-tuning

---

## 4. Models Compared

### **Baseline CNN (from scratch)**

- Lightweight
- Few convolution blocks
- Good starting benchmark

### **MobileNetV2 (Fine-Tuned)**

- Pretrained on ImageNet
- Depthwise-separable convolutions
- Optimized for mobile inference

---

## 5. Results Summary

### **Quantitative Metrics**

| Model | Accuracy | Loss | Inference Time (sec/batch) |
|-------|----------|------|-----------------------------|
| Baseline CNN | **0.8721** | 0.3710 | 0.0570 |
| MobileNetV2 Fine-Tuned | **0.9580** | 0.1405 | 0.0589 |

> **MobileNetV2 outperforms baseline by ~9% accuracy while maintaining nearly identical latency.**

---

### **Class-Level Insights**

- MobileNetV2 achieves **near-perfect precision** for several classes including viral and bacterial tomato diseases.
- Most confusions occur in **fungal tomato diseases** with overlapping symptoms.
- Baseline struggles on visually ambiguous classes due to limited representational power.

---

## 6. Sample Predictions

### Correct Predictions

- Mostly viral diseases + healthy classes
- Distinct texture patterns help classification

### Incorrect Predictions

- Early vs Late blight misclassified due to similar lesions
- Leaf Mold misclassified as spots under low contrast

> These insights support adding more diverse augmentations and real field samples.

---

## 7. Business Recommendation

### **Recommended Model for Syngenta**

> **Deploy MobileNetV2 Fine-Tuned (converted to TFLite).**

#### Justification

| Factor | Reason |
|--------|--------|
| **Accuracy** | 96% test accuracy, significantly better than baseline |
| **Speed** | Near real-time inference on edge devices |
| **Model Size** | Lightweight after TFLite conversion |
| **Deployment Suitability** | Designed for mobile and embedded systems |

### When to Use Baseline Model

- Fully offline deployments on extremely low-power devices
- Scenarios with no hardware acceleration support

---

## 8. Future Work

| Area | Recommendation |
|------|--------------|
| Domain Generalization | Train on real field images |
| Model Optimization | Quantization-aware training |
| UX | Provide treatment suggestions + confidence feedback |
| Scaling | Deploy cloud API fallback when uncertain |

---

## 9. Deliverables Status

| Item | Status |
|------|--------|
| EDA Notebook | ✔ Completed |
| Baseline Notebook | ✔ Completed |
| MobileNet Notebook | ✔ Completed |
| Evaluation Notebook | ✔ Completed |
| Models Saved | ✔ `.h5` + `.tflite` |
| Final Report | ✔ This document |
| Presentation | Pending (to prepare next) |

---

### **End of Report**
