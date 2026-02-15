import numpy as np
import pandas as pd
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from src.model import create_model

MODELS_DIR = "models"
DATA_PATH = os.path.join("data", "processed", "dance_data.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "dance_dense_model.h5") # Renamed model
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.npy")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

def train_model():
    if not os.path.exists(DATA_PATH):
        print(f"Data file not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    if df.empty:
        print("Dataset is empty.")
        return

    print("Loading data...")
    
    # X is all columns except the last ONE (label)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    print(f"Features shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save classes and encoder
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.save(CLASSES_PATH, le.classes_)
    joblib.dump(le, ENCODER_PATH)
    print(f"Saved classes: {le.classes_}")

    y_categorical = to_categorical(y_encoded)

    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    # Input shape is (99,)
    model = create_model(input_shape=(X.shape[1],), num_classes=y_categorical.shape[1])
    
    print("Starting training...")
    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))
    
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
