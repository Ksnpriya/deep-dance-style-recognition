
import os
import cv2
import numpy as np
import joblib
import tensorflow as tf
from keras.models import load_model
from src.feature_extractor import PoseExtractor

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "dance_dense_model.h5")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.npy")

class DancePredictor:
    def __init__(self):
        self.model = None
        self.classes = []
        self.extractor = PoseExtractor()
        self.load_resources()

    def load_resources(self):
        if os.path.exists(MODEL_PATH):
            self.model = load_model(MODEL_PATH)
            print("Model loaded.")
        else:
            print(f"Model not found at {MODEL_PATH}")

        if os.path.exists(CLASSES_PATH):
            self.classes = np.load(CLASSES_PATH, allow_pickle=True)
            print(f"Classes loaded: {self.classes}")
        else:
            print(f"Classes not found at {CLASSES_PATH}")

    def predict_image(self, image_path):
        if not self.model:
            return "Error: Model not loaded."
            
        keypoints = self.extractor.extract_from_image(image_path)
        if not keypoints:
            return "Error: No pose detected."
            
        input_data = np.array([keypoints]) # (1, 99)
        prediction = self.model.predict(input_data)
        class_index = np.argmax(prediction)
        confidence = prediction[0][class_index]
        
        return self._format_result(class_index, confidence)

    def predict_video(self, video_path):
        if not self.model:
            return "Error: Model not loaded."

        cap = cv2.VideoCapture(video_path)
        predictions = []
        
        frame_count = 0
        processed_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 5th frame to speed up
            if frame_count % 5 != 0:
                continue

            # Extract pose from frame
            keypoints = self.extractor.extract_from_frame(frame)
            if keypoints:
                input_data = np.array([keypoints]) # (1, 99)
                pred = self.model.predict(input_data, verbose=0)
                predictions.append(pred[0])
                processed_count += 1
        
        cap.release()

        if processed_count == 0:
            return "Error: No valid poses detected in video."

        # Average probabilities across all frames
        avg_prediction = np.mean(predictions, axis=0)
        class_index = np.argmax(avg_prediction)
        confidence = avg_prediction[class_index]

        return self._format_result(class_index, confidence)

    def _format_result(self, class_index, confidence):
        if len(self.classes) > 0:
            return f"Predicted Style: {self.classes[class_index]} ({confidence:.2f})"
        else:
            return f"Predicted Class Index: {class_index} ({confidence:.2f})"
