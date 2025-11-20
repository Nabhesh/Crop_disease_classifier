# Crop Disease Classification - Syngenta Take-Home

This contains an end-to-end machine learning workflow to detect crop diseases from leaf images, optimized for deployment in farmer-facing mobile applications.

The project includes dataset preprocessing, model training, evaluation, deployment-ready artifacts, and a demo UI.

---

## 1. Project Structure

```

crop_disease_classifier/
│
├── data/
│   ├── raw/               # Original PlantVillage images
│   └── processed/         # Metadata CSV + label map
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_training.ipynb
│   ├── 03_mobilenet_training.ipynb
│   └── 04_evaluation.ipynb
│
├── models/
│   ├── baseline_cnn_160x160.h5
│   ├── mobilenet_v2_finetuned_cpu.h5
│   └── mobilenet_v2_finetuned.tflite
│
├── app/
│   └── streamlit_app.py
│
└── reports/
└── final_report.md

````

---

## 2. Setup Instructions

### **Clone & Create Environment**

```bash
git clone <repo>
cd crop_disease_classifier
python3 -m venv venv
source venv/bin/activate
````

### **Install Dependencies (No Cache)**

```bash
pip install -r requirements.txt --no-cache-dir
```

If running Streamlit UI:

```bash
pip install streamlit pillow
```

---

## 3. Dataset

* Source: PlantVillage Dataset
* Classes used: **15 disease + healthy categories**
* Total images after split:

  * Train: **13,516**
  * Val: **2,386**
  * Test: **2,807**

A stratified split was applied, and metadata stored in:

```
data/processed/dataset_metadata.csv
data/processed/label_map.json
```

---

## 4. Models

Two models were trained:

| Model        | Type              | Purpose    | File                            |
| ------------ | ----------------- | ---------- | ------------------------------- |
| Baseline CNN | From scratch      | Benchmark  | `baseline_cnn_160x160.h5`       |
| MobileNetV2  | Transfer Learning | Deployment | `mobilenet_v2_finetuned_cpu.h5` |

Mobile-optimized export:

```
models/mobilenet_v2_finetuned.tflite
```

---

## 5. Results Summary

| Model                  | Accuracy  | Loss  | Inference Time |
| ---------------------- | --------- | ----- | -------------- |
| Baseline CNN           | **0.872** | 0.371 | 0.057s         |
| MobileNetV2 Fine-Tuned | **0.958** | 0.140 | 0.059s         |

MobileNetV2 significantly outperforms the baseline with no latency penalty.

---

## 6. Sample Predictions

Both correct + incorrect samples included in `04_evaluation.ipynb`.

Key Observations:

* MobileNetV2 handles viral infections extremely well
* Confusion mainly in visually similar fungal tomato diseases
* Baseline struggles in low-contrast disease classes

---

## 7. Business Recommendation

> **Deploy MobileNetV2 (TensorFlow Lite) in the farmer mobile app.**

Reasons:

* High accuracy (~96%)
* Lightweight + mobile-optimized architecture
* Works offline
* Low inference latency even on CPU

Baseline model recommended only for extremely constrained devices.

---

## 8. Streamlit Demo (Bonus)

Run local inference UI:

```bash
streamlit run app/streamlit_app.py
```

Upload any leaf image to classify disease category.

---

## 9. How to Reproduce Training

Run notebooks in order:

```bash
jupyter notebook
```

1️⃣ `01_eda.ipynb` – Dataset exploration
2️⃣ `02_baseline_training.ipynb` – Baseline CNN training
3️⃣ `03_mobilenet_training.ipynb` – Transfer learning
4️⃣ `04_evaluation.ipynb` – Comparison, confusion, predictions

---

## 10. Future Improvements

| Category   | Suggestion                                           |
| ---------- | ---------------------------------------------------- |
| Data       | Add field images for real-world generalization       |
| Deployment | Quantization-aware training, ONNX export             |
| UX         | Suggest treatment + severity scoring                 |
| Cloud      | Hybrid cloud fallback for low-confidence predictions |

---

## 11. Contact

Prepared by: **Nabhesh Somkuwar**
Role: AI Solutions Architect
Project Type: Technical Take-Home Assessment for Syngenta

```

---
