import numpy as np
import pandas as pd

def create_sequences(csv_path, sequence_length=30):
    df = pd.read_csv(csv_path)

    X = []
    y = []

    features = df.iloc[:, :-1].values
    labels = df.iloc[:, -1].values

    for i in range(len(features) - sequence_length):
        X.append(features[i:i+sequence_length])
        y.append(labels[i+sequence_length])

    return np.array(X), np.array(y)