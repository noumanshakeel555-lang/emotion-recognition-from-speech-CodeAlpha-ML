import os
import numpy as np
from features import extract_features

# Emotion mapping
emotion_map = {
    "03": "happy",
    "04": "sad",
    "05": "angry"
}

def load_data(data_path):
    X, y = [], []

    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)

                parts = file.split("-")
                emotion_code = parts[2]

                if emotion_code in emotion_map:
                    feature = extract_features(file_path)

                    if feature is not None:
                        X.append(feature)
                        y.append(emotion_map[emotion_code])

    return np.array(X), np.array(y)