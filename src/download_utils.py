import requests
import os

def download_pose_landmarker():
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
    model_path = os.path.join("models", "pose_landmarker_heavy.task")

    os.makedirs("models", exist_ok=True)

    if os.path.exists(model_path):
        print(f"Model already exists at {model_path}")
        return

    print(f"Downloading model from {url}...")
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(model_path, "wb") as f:
                f.write(response.content)
            print(f"Model saved to {model_path}")
        else:
            print(f"Failed to download model. Status code: {response.status_code}")
    except Exception as e:
        print(f"Download error: {e}")

if __name__ == "__main__":
    download_pose_landmarker()
