# Object Detection Web Application

This project implements a web-based object detection system that identifies phones and bottles using a YOLOv8 model. The application allows users to upload an image and view detection results directly in the browser.

---

## Overview

The system combines a trained YOLOv8 model with a Flask web application. When a user uploads an image, the model processes it and returns bounding boxes, labels, and confidence scores for detected objects.

---

## Model

- Model: YOLOv8 (Ultralytics)
- Type: Object Detection
- Classes:
  - Phone
  - Bottle
- Trained on a custom dataset

---

## How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/abeerelamin/object-detection.git
cd object-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
python app.py
```

### 4. Open in browser
```
http://127.0.0.1:5000
```

---

## Running with Docker

### Build the image
```bash
docker build -t object-detection-app .
```

### Run the container
```bash
docker run -p 5000:5000 object-detection-app
```

---

## Live Deployment

The application is deployed online and accessible here:

https://object-detection-wxxo.onrender.com

## Demo
<img width="1553" height="808" alt="Screenshot 2026-03-29 224739" src="https://github.com/user-attachments/assets/b524646e-d9f2-47d8-b0b8-7596a1a740d6" />


---

## Usage

1. Open the web application  
2. Upload an image (JPG or PNG)  
3. Click "Detect Objects"  
4. View the detection results  

---

## Limitations

- The model only detects two classes (phone and bottle)  
- Performance may be limited on free hosting environments  
- Large images may slow down inference  

---

## Tech Stack

- Flask (backend)  
- HTML/CSS (frontend)  
- YOLOv8 (Ultralytics)  
- OpenCV / Pillow  
- Docker  
- Render (deployment)  

---

## Author

Abeer Elamin
