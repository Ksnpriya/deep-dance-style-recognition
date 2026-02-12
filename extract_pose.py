import mediapipe as mp
import cv2
import os
import pandas as pd

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def extract_pose(folder_path, label, output_csv):
    data = []

    for img in os.listdir(folder_path):
        path = os.path.join(folder_path, img)
        image = cv2.imread(path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = pose.process(image_rgb)

        if results.pose_landmarks:
            row = []
            for lm in results.pose_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])
            row.append(label)
            data.append(row)

    df = pd.DataFrame(data)
    df.to_csv(output_csv, mode='a', index=False, header=False)