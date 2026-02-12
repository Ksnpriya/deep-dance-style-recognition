import gradio as gr
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

model = load_model("dance_lstm_model.h5")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

sequence_length = 30

def predict_video(video):

    cap = cv2.VideoCapture(video)
    sequence = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            keypoints = []
            for lm in results.pose_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            sequence.append(keypoints)

    cap.release()

    if len(sequence) >= sequence_length:
        sequence = sequence[:sequence_length]
        input_data = np.expand_dims(sequence, axis=0)
        prediction = model.predict(input_data)
        class_index = np.argmax(prediction)
        return f"Predicted Dance Class: {class_index}"

    return "Not enough motion detected"

interface = gr.Interface(
    fn=predict_video,
    inputs=gr.Video(),
    outputs="text",
    title="AI Dance Style Recognition",
    description="Upload a dance video and detect dance style using LSTM"
)

interface.launch()