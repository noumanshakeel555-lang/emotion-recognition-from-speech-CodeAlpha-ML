import numpy as np
from preprocess import load_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import joblib

# Load data
X, y = load_data("data/ravdess")

print("Data loaded:", X.shape)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# Model
model = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/emotion_model.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

print("Model saved!")