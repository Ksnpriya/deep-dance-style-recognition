
import argparse
import sys
from src.data_processor import process_data
from src.trainer import train_model

from src.download_utils import download_pose_landmarker

def main():
    parser = argparse.ArgumentParser(description="Dance Style Recognition Pipeline")
    parser.add_argument("--process-data", action="store_true", help="Run data processing pipeline")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--run-app", action="store_true", help="Run the Gradio web UI")
    parser.add_argument("--download-model", action="store_true", help="Download MediaPipe model")
    
    args = parser.parse_args()

    # If no arguments, default to running the app
    if not (args.process_data or args.train or args.run_app):
        print("No arguments provided. Launching app...")
        args.run_app = True

    if args.process_data:
        # Check model first
        download_pose_landmarker()
        print("Starting data processing...")
        process_data()
        
    if args.train:
        print("Starting model training...")
        train_model()
        
    if args.run_app:
        print("Launching application...")
        from app.ui import create_app
        app = create_app()
        app.launch()
        
    if args.download_model:
        download_pose_landmarker()

if __name__ == "__main__":
    main()
