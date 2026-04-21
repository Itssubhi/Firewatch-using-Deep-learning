# 🔥 FireWatch – Deep Learning Wildfire Detection System

An end-to-end deep learning system that detects wildfires from satellite images using ConvNeXt-Tiny architecture.  
The system provides real-time predictions, risk classification, and Grad-CAM heatmaps to highlight fire regions.

---

## 📌 Project Overview

Wildfires are one of the fastest-spreading natural disasters capable of destroying thousands of acres within hours. Traditional detection methods rely on manual monitoring, which is slow and error-prone.

This project introduces an automated wildfire detection system using deep learning and satellite imagery to provide fast, accurate, and interpretable predictions.

---

## 🚀 Features

- 🔍 Wildfire detection from satellite images
- 🧠 Uses **ConvNeXt-Tiny** deep learning architecture
- ⚡ FastAPI-based web application
- 🖥️ Real-time inference on CPU
- 🎯 Risk classification:
  - Low Risk
  - Elevated Risk
  - Critical Risk
- 🔥 Grad-CAM heatmaps to visualize fire regions
- 📊 Model comparison across 4 CNN architectures

---

## 🏗️ System Architecture

The system includes:

1. Satellite Image Input  
2. CNN Backbone (ConvNeXt-Tiny)  
3. Classification Head  
4. Risk Prediction  
5. Grad-CAM Visualization  
6. Web Interface (FastAPI)

---

## 🧠 Models Used

The following deep learning models were evaluated:

- ResNet50
- EfficientNetV2
- MobileNetV3
- ConvNeXt-Tiny (Best Performing Model)

---

## 📊 Model Performance

| Model | Accuracy | Recall | AUC-ROC |
|------|----------|--------|---------|
| ResNet50 | >99% | >99% | ~99% |
| EfficientNetV2 | >99% | >99% | ~100% |
| MobileNetV3 | >99% | >99% | ~99% |
| **ConvNeXt-Tiny** | **99.6%** | **99.7%** | **99.9%** |

**Inference Time:** 6.37 ms  
**Model Size:** 111 MB  

---

## 📷 Grad-CAM Visualization

Grad-CAM heatmaps are used to:

- Highlight fire regions
- Detect smoke plumes
- Improve interpretability
- Build model trust

---

## ⚠️ Challenges Addressed

- Class imbalance in wildfire datasets
- Prioritizing recall over accuracy
- Avoiding false negatives
- Temperature scaling to improve prediction confidence

---

## 🛠️ Tech Stack

- Python
- PyTorch
- FastAPI
- OpenCV
- NumPy
- Matplotlib
- Deep Learning (CNNs)
- Grad-CAM

---

## 📂 Project Structure

```
FireWatch/
│
├── dataset/
├── models/
│   ├── convnext_model.pth
│
├── app/
│   ├── main.py
│   ├── inference.py
│
├── utils/
│   ├── gradcam.py
│
├── static/
├── templates/
│
├── requirements.txt
├── README.md
└── poster.png
```

---

## ▶️ How to Run the Project

### Step 1 — Clone Repository

```bash
git clone https://github.com/your-username/firewatch-wildfire-detection.git
cd firewatch-wildfire-detection
```

---

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 3 — Run FastAPI Server

```bash
uvicorn app.main:app --reload
```

---

### Step 4 — Open in Browser

```
http://127.0.0.1:8000
```

Upload a satellite image to get wildfire prediction and heatmap.

---

## 📈 Results

- ConvNeXt-Tiny achieved **99.6% accuracy**
- Achieved **99.7% recall**
- AUC-ROC score of **99.9%**
- Grad-CAM consistently highlighted wildfire regions

---

## 🔮 Future Scope

- Live satellite feed integration
- Edge deployment on drones
- Mobile application support
- Real-time disaster alert system

---

## 🎓 Authors

**Sharleen Anthea S**  
**Subhiksha Lakshmi V**

St. Joseph’s Institute of Technology  
OMR, Chennai

---

## 📜 License

This project is for academic and research purposes.

---

## ⭐ Acknowledgment

This project was developed as part of AI/ML learning and research to support automated wildfire detection systems.
