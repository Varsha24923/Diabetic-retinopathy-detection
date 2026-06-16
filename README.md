# Diabetic Retinopathy Detection

A semi-supervised deep learning web app that detects diabetic retinopathy from retinal images, comparing three architectures: **Basic CNN**, **ResNet**, and **DenseNet**.

## Features
- Flask web app with login, detector, and model parameter pages
- Upload a retinal image and get predictions from 3 different models
- Severity classes: Mild, Moderate, No_DR, Proliferate_DR, Severe
- Model performance visualized via classification reports and confusion matrices

## Tech Stack
- Python, Flask
- TensorFlow / Keras (CNN, ResNet50, DenseNet)
- HTML, CSS, JavaScript

## Project Structure
```
app.py
templates/
    login.html
    index.html
    detector.html
    model_parameter.html
static/
    style.css
    model_parameter/   (classification reports & confusion matrices)
```

## Note
This was built as an academic project. Trained model files (`.keras`) and dataset are not included due to size — only the application code is shared here.
