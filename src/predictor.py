
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from src.feature_extractor import PoseExtractor

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "dance_lstm_model.h5")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.npy")

class DancePredictor:
    def __init__(self):
        self.model = None
        self.classes = []
        self.extractor = PoseExtractor()
        self.sequence_length = 30
        self.load_resources()

    def load_resources(self):
        if os.path.exists(MODEL_PATH):
            self.model = load_model(MODEL_PATH)
            print("Model loaded.")
        else:
            print(f"Model not found at {MODEL_PATH}")

        if os.path.exists(CLASSES_PATH):
            self.classes = np.load(CLASSES_PATH)
            print(f"Classes loaded: {self.classes}")
        else:
            print(f"Classes not found at {CLASSES_PATH}")

    def predict_video(self, video_path):
        if not self.model:
            return "Error: Model not loaded."

        cap = cv2.VideoCapture(video_path)
        sequence = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract pose from frame
            keypoints = self.extractor.extract_from_frame(frame)
            if keypoints:
                sequence.append(keypoints)
            
            # Optimization: Stop if we have enough frames? 
            # No, we want the whole sequence or a sliding window. 
            # The original code just took the *first* 30 frames.
            # Let's stick to that for now to match original logic, 
            # but maybe we should take the middle?
            if len(sequence) >= self.sequence_length:
                break 
        
        cap.release()

        if len(sequence) < self.sequence_length:
            return "Error: Not enough motion/pose detected in video."

        # Prepare input
        # Take the first 30 frames found
        input_sequence = np.array(sequence[:self.sequence_length])
        input_data = np.expand_dims(input_sequence, axis=0) # (1, 30, 99)

        prediction = self.model.predict(input_data)
        class_index = np.argmax(prediction)
        
        confidence = prediction[0][class_index]

        if len(self.classes) > 0:
            result = f"Predicted Style: {self.classes[class_index]} ({confidence:.2f})"
        else:
            result = f"Predicted Class Index: {class_index} ({confidence:.2f})"
            
        return result
