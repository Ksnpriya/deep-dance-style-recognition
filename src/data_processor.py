
import os
import shutil
import glob
from src.video_utils import extract_frames
from src.feature_extractor import PoseExtractor
import pandas as pd

import sys

DATASET_DIR = "dataset"
TEMP_FRAMES_DIR = "temp_frames"
OUTPUT_CSV = os.path.join("data", "processed", "dance_data.csv")

def get_label_from_filename(filename):
    # Simple heuristic to get label from filename
    # e.g., "Mohiniyattam_video.mp4" -> "Mohiniyattam"
    base = os.path.basename(filename)
    return base.split('_')[0]

def process_data():
    if os.path.exists(OUTPUT_CSV):
        os.remove(OUTPUT_CSV)
    
    # Ensure processed data directory exists
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # Initialize CSV with headers
    header = []
    for i in range(1, 34):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    
    # Create empty CSV with header
    pd.DataFrame(columns=header).to_csv(OUTPUT_CSV, index=False)
    
    extractor = PoseExtractor()
    
    video_files = glob.glob(os.path.join(DATASET_DIR, "*.mp4")) + \
                  glob.glob(os.path.join(DATASET_DIR, "*.avi")) + \
                  glob.glob(os.path.join(DATASET_DIR, "*.mov"))

    print(f"Found {len(video_files)} videos.")

    for video_path in video_files:
        print(f"Processing {video_path}...")
        
        # 1. Extract Frames
        if os.path.exists(TEMP_FRAMES_DIR):
            shutil.rmtree(TEMP_FRAMES_DIR)
        os.makedirs(TEMP_FRAMES_DIR, exist_ok=True)
        
        try:
            extract_frames(video_path, TEMP_FRAMES_DIR)
            
            # 2. Extract Pose & Append to CSV
            label = get_label_from_filename(video_path)
            rows = extractor.process_folder(TEMP_FRAMES_DIR, label)
            
            if rows:
                df = pd.DataFrame(rows) # No header here, just data
                df.to_csv(OUTPUT_CSV, mode='a', index=False, header=False)
                print(f"  Added {len(rows)} frames for label: {label}")
            
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
        
        finally:
            if os.path.exists(TEMP_FRAMES_DIR):
                shutil.rmtree(TEMP_FRAMES_DIR)

if __name__ == "__main__":
    process_data()
