# 🛰️ LandSat: Satellite Land Classification using CNN-ViT Hybrid

A Deep Learning and Computer Vision project for satellite image classification using the EuroSAT dataset.

This project explores and compares multiple architectures, including Convolutional Neural Networks (CNNs), Vision Transformers (ViTs), and a CNN-ViT Hybrid model for multi-class land-use classification from satellite imagery.

---

## 🚀 Project Highlights

- Satellite Image Classification
- CNN Architecture (TensorFlow/Keras)
- Vision Transformer (ViT)
- CNN-ViT Hybrid Architecture
- TensorFlow & PyTorch Implementations
- Model Performance Comparison
- Interactive Streamlit Web Application
- Real-Time Image Classification

---

## 🌍 Problem Statement

Land-use classification from satellite imagery is a fundamental task in remote sensing and environmental analysis.

This project aims to automatically classify satellite images into one of ten land-cover categories using Deep Learning techniques.

Applications include:

- Environmental Monitoring
- Urban Planning
- Agricultural Analysis
- Land Management
- Remote Sensing Research

---

## 📂 Dataset

### EuroSAT Dataset

The EuroSAT dataset consists of Sentinel-2 satellite images covering 10 land-use and land-cover classes.

### Classes

- Annual Crop
- Forest
- Herbaceous Vegetation
- Highway
- Industrial
- Pasture
- Permanent Crop
- Residential
- River
- SeaLake

---

## 🧠 Models Implemented

### Keras CNN

A traditional Convolutional Neural Network implemented using TensorFlow/Keras.

### CNN-ViT Hybrid

A hybrid architecture that combines:

- CNN-based feature extraction
- Transformer-based attention mechanisms

### PyTorch CNN

CNN implementation using PyTorch.

### PyTorch Vision Transformer

Pure Vision Transformer implementation.

---

## 📊 Performance Comparison

| Model | Accuracy | Macro F1 Score |
|---------|---------|---------|
| Keras CNN | 88.3% | 88.1% |
| CNN-ViT Hybrid | **90.2%** | **90.0%** |
| PyTorch CNN | 90.0% | 89.8% |
| PyTorch ViT | 88.3% | 88.0% |

### Best Performing Model

The CNN-ViT Hybrid model achieved the highest overall performance, demonstrating the effectiveness of combining convolutional feature extraction with transformer-based attention mechanisms.

---

## 📈 Training Results

### Accuracy Curve

![Accuracy](assets/accuracy_curve.png)

### Loss Curve

![Loss](assets/loss_curve.png)

---

## 🖥️ Streamlit Application

The project includes an interactive Streamlit web application that allows users to:

- Upload satellite images
- Classify land-use categories
- View confidence scores
- Explore probability distributions across classes

### Application Preview

![Application Home](assets/app_home.png)

### Prediction Example

![Prediction Result](assets/prediction_result.png)

---

## 🛠️ Tech Stack

### Deep Learning

- TensorFlow
- Keras
- PyTorch

### Computer Vision

- NumPy
- Pillow

### Visualization

- Matplotlib

### Deployment

- Streamlit

### Development Tools

- Python
- Jupyter Notebook
- VS Code

---

## 📁 Project Structure

```text
eurosat-cnn-vit-classifier/
│
├── app.py
├── README.md
├── requirements.txt
├── saved_keras_cnn_vit_eurosat.keras
│
├── assets/
│   ├── app_home.png
│   ├── prediction_result.png
│   ├── accuracy_curve.png
│   └── loss_curve.png
│
└── notebooks/
```

---

## 🔮 Future Improvements

- Advanced Data Augmentation
- Explainable AI using Grad-CAM
- Fine-Tuning Larger Vision Transformer Models
- Cloud Deployment
- Real-Time Satellite Monitoring Systems

---

## 👩‍💻 Author

**Fatma Shrife**

Computer Science Student

Interests:
- Artificial Intelligence
- Deep Learning
- Computer Vision
- Data Science

---

⭐ If you found this project useful, consider giving it a star.
