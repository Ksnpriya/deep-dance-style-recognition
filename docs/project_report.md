# 🎯 Project Summary

## **AI-Based Dance Style Recognition and Pose Analysis from Video Using Deep Learning**

This project aims to automatically recognize different dance styles from video and analyze body poses using deep learning techniques.

The system processes input dance videos, extracts human body keypoints using **MediaPipe Pose**, and converts them into structured numerical features. Each frame generates 33 body landmarks (x, y, z coordinates), resulting in 99 features per frame.

Since dance involves motion over time, the extracted pose features are grouped into fixed-length sequences (30 frames per sequence). These sequences are fed into a Long Short-Term Memory (LSTM) neural network, which learns temporal movement patterns and classifies the dance style.

The trained model predicts dance categories such as Bharatanatyam, Kathak, HipHop, and Contemporary based on motion patterns rather than static poses.

A web-based user interface is developed using Gradio, allowing users to upload dance videos and receive real-time predictions.

---

# 🧠 Key Technologies Used

* Python
* OpenCV (video processing)
* MediaPipe (pose detection)
* TensorFlow / Keras (LSTM deep learning model)
* Gradio (deployment interface)

---

# ⚙️ System Workflow

1. Video Input
2. Frame Extraction
3. Pose Landmark Detection
4. Feature Vector Creation (99 features)
5. Sequence Generation (30-frame sequences)
6. LSTM Model Training
7. Dance Style Prediction
8. Web Deployment with Gradio

---

# 📊 Model Evaluation

The model performance is evaluated using:

* Accuracy
* Confusion Matrix
* Training & Validation Accuracy Graphs
* Classification Report (Precision, Recall, F1-Score)

---

# 🚀 Outcome

The system successfully recognizes dance styles based on motion patterns and demonstrates the effective use of pose estimation combined with sequence-based deep learning.

This project showcases skills in:

* Computer Vision
* Deep Learning
* Sequence Modeling (LSTM)
* Model Evaluation
* Web Deployment
