import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from src.model import create_model

MODELS_DIR = "models"
DATA_PATH = os.path.join("data", "processed", "dance_data.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "dance_lstm_model.h5")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.npy")

def create_sequences(df, sequence_length=30):
    """
    Creates sequences from the dataframe.
    Assumes dataframe is sorted by video/time (which it roughly is by append order).
    Ideally we should group by video, but we don't have video IDs in CSV.
    We'll assume continuous streams.
    """
    X = []
    y = []

    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values

    # basic sliding window
    # Warning: this mixes data between videos if not careful.
    # Given the previous implementation did this, we stick to it for now.
    # A better approach would be to process by video during data creation.
    
    for i in range(len(features) - sequence_length):
        X.append(features[i:i+sequence_length])
        y.append(labels[i+sequence_length]) # Label of the last frame in sequence

    return np.array(X), np.array(y)

def train_model():
    if not os.path.exists(DATA_PATH):
        print(f"Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    if df.empty:
        print("Dataset is empty.")
        return

    print("Creating sequences...")
    X, y = create_sequences(df)
    
    if len(X) == 0:
        print("Not enough data to create sequences.")
        return

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save classes
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.save(CLASSES_PATH, le.classes_)
    print(f"Saved classes: {le.classes_}")

    y_categorical = to_categorical(y_encoded)

    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    model = create_model(input_shape=(X.shape[1], X.shape[2]), num_classes=y_categorical.shape[1])
    
    print("Starting training...")
    model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))
    
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
