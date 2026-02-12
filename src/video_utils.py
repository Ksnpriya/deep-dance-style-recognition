import cv2
import os

def extract_frames(video_path, output_folder, interval=5):
    """
    Extracts frames from a video at a specified interval.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    cap = cv2.VideoCapture(video_path)
    count = 0
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if count % interval == 0:
            frame_name = os.path.join(output_folder, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_name, frame)
            frame_count += 1
        count += 1

    cap.release()
    print(f"Extracted {frame_count} frames from {video_path} to {output_folder}")
