
import gradio as gr
from src.predictor import DancePredictor

predictor = DancePredictor()

def predict(video):
    if video is None:
        return "Please upload a video."
    return predictor.predict_video(video)

def create_app():
    interface = gr.Interface(
        fn=predict,
        inputs=gr.Video(),
        outputs="text",
        title="AI Dance Style Recognition",
        description="Upload a dance video to detect the style (e.g., Mohiniyattam, Kathak, etc.) using LSTM + MediaPipe Pose.",
        theme="default"
    )
    return interface

if __name__ == "__main__":
    app = create_app()
    app.launch()
