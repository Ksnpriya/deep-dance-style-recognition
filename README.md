# AI-Based Dance Style Recognition

This project uses Deep Learning (Dense Neural Network) and MediaPipe Pose to recognize dance styles from images and videos.

## Project Structure

- `src/`: Core source code.
    - `data_processor.py`: Data pipeline orchestration.
    - `feature_extractor.py`: Pose estimation logic (MediaPipe).
    - `model.py`: Neural Network model definition.
    - `trainer.py`: Training loop.
    - `predictor.py`: Inference logic.
    - `download_utils.py`: Model downloader.
- `app/`: Frontend code (Gradio).
- `data/`: Data storage.
- `models/`: Model storage.
- `dataset/`: Image dataset (structured by class folders).

## Setup (Python 3.10 Recommended)

1.  **Environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Data Preparation**:
    - Organize your dataset as follows:
      ```
      dataset/
        ├── Bharatanatyam/
        ├── Kathak/
        ├── Mohiniyattam/
        └── ... (other styles)
      ```
    - Place images (.jpg, .png) inside the corresponding style folders.

## Usage

### 1. Process Data
Extract landmarks from your images. This creates `data/processed/dance_data.csv`.
```bash
python main.py --process-data
```
> **Note**: To switch between processing a subset (for testing) vs. the full dataset, modify `process_data(limit_per_class=...)` in `src/data_processor.py`.

### 2. Train Model
Train the Neural Network on the processed data.
```bash
python main.py --train
```

### 3. Run Application
Launch the web interface (Gradio).
```bash
python main.py --run-app
```
- Open the local URL provided in the terminal (usually `http://127.0.0.1:7860`).
- Upload a video to classify its dance style!

### 4. (Optional) Download Pre-trained Pose Model
If you encounter errors related to `pose_landmarker_heavy.task`, run:
```bash
python main.py --download-model
```
