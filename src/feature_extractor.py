
import mediapipe as mp
import cv2
import os
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class PoseExtractor:
    def __init__(self, model_path="models/pose_landmarker_heavy.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False)
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def extract_from_image(self, image_path):
        """
        Extracts pose landmarks from a single image file.
        Returns a list of 99 features (x, y, z for 33 landmarks) or None if no pose detected.
        """
        try:
            image = mp.Image.create_from_file(image_path)
            detection_result = self.detector.detect(image)
            return self._process_result(detection_result)
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None

    def extract_from_frame(self, frame):
        """
        Extracts pose landmarks from a CV2 frame (numpy array).
        Expects BGR frame (standard OpenCV format).
        """
        try:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            detection_result = self.detector.detect(image)
            return self._process_result(detection_result)
        except Exception as e:
            print(f"Error processing frame: {e}")
            return None

    def _process_result(self, detection_result):
        pose_landmarks_list = detection_result.pose_landmarks
        
        # If no landmarks detected, return None
        if not pose_landmarks_list:
            return None
            
        # We take the first detected pose
        pose_landmarks = pose_landmarks_list[0]
        
        keypoints = []
        for lm in pose_landmarks:
            keypoints.extend([lm.x, lm.y, lm.z])
            
        return keypoints

    def process_folder(self, folder_path, label):
        """
        Processes all images in a folder and returns a list of rows for the CSV.
        Each row is [x1, y1, z1, ... label].
        """
        data = []
        # Sort to ensure order
        for img_name in sorted(os.listdir(folder_path)):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            path = os.path.join(folder_path, img_name)
            keypoints = self.extract_from_image(path)
            
            if keypoints:
                row = keypoints + [label]
                data.append(row)
                
        return data
