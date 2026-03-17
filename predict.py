import joblib
import numpy as np
from features import extract_features

# Load model
model = joblib.load("models/emotion_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

def predict_emotion(file_path):
    features = extract_features(file_path)

    if features is None:
        return "Error processing audio"

    features = features.reshape(1, -1)

    prediction = model.predict(features)
    emotion = encoder.inverse_transform(prediction)

    return emotion[0]


# TEST FILE
file_path = "test.wav"  # change this
result = predict_emotion(file_path)

print("Predicted Emotion:", result)