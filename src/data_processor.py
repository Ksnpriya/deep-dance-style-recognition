
import os
import shutil
import glob
from src.feature_extractor import PoseExtractor
import pandas as pd
import sys

DATASET_DIR = "dataset"
OUTPUT_CSV = os.path.join("data", "processed", "dance_data.csv")

def process_data(limit_per_class=None):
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
    
    # Get all subdirectories (classes)
    classes = [d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))]
    
    print(f"Found {len(classes)} classes: {classes}")

    for class_name in classes:
        class_dir = os.path.join(DATASET_DIR, class_name)
        print(f"Processing class: {class_name}...")
        
        image_files = sorted([
            f for f in os.listdir(class_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        
        if limit_per_class:
            image_files = image_files[:limit_per_class]
            print(f"  Limiting to first {limit_per_class} images.")
            
        count = 0
        batch_data = []
        
        for img_name in image_files:
            img_path = os.path.join(class_dir, img_name)
            
            try:
                # Extract landmarks
                keypoints = extractor.extract_from_image(img_path)
                
                if keypoints:
                    row = keypoints + [class_name]
                    batch_data.append(row)
                    count += 1
                    
                # Write batch every 10 images
                if len(batch_data) >= 10:
                    df = pd.DataFrame(batch_data)
                    df.to_csv(OUTPUT_CSV, mode='a', index=False, header=False)
                    batch_data = []
                    print(f"  Processed {count} images...", end='\r')
                    
            except Exception as e:
                print(f"Error processing {img_name}: {e}")
        
        # Write remaining
        if batch_data:
            df = pd.DataFrame(batch_data)
            df.to_csv(OUTPUT_CSV, mode='a', index=False, header=False)
            
        print(f"  Finished class {class_name}. Total valid: {count}")

if __name__ == "__main__":
    process_data()
