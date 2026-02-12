# AI-Based Dance Style Recognition

This project uses Deep Learning (LSTM) and MediaPipe Pose to recognize dance styles from video.

## Project Structure

- `src/`: Core source code.
    - `data_processor.py`: Data pipeline orchestration.
    - `feature_extractor.py`: Pose estimation logic (MediaPipe).
    - `model.py`: LSTM model definition.
    - `trainer.py`: Training loop.
    - `predictor.py`: Inference logic.
    - `download_utils.py`: Model downloader.
- `app/`: Frontend code (Gradio).
- `data/`: Data storage.
- `models/`: Model storage.
- `dataset/`: Raw video dataset.

## Setup (Python 3.10 Recommended)

1.  **Environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

2.  **Install**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Data**:
    Place videos in `dataset/`. Filenames should start with the style (e.g., `Kathak_01.mp4`).

## Usage

1.  **Setup Model**:
    ```bash
    python main.py --download-model
    ```

2.  **Process Data**:
    ```bash
    python main.py --process-data
    ```

3.  **Train**:
    ```bash
    python main.py --train
    ```

4.  **Run App**:
    ```bash
    python main.py --run-app
    ```
