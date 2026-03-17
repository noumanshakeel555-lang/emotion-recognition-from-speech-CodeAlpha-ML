🎧 Emotion Recognition from Speech using Machine Learning

## 🚀 Overview
This project focuses on recognizing human emotions (Happy, Sad, Angry) from speech audio using machine learning and speech signal processing techniques.

The system extracts audio features such as MFCCs, Chroma, and Mel Spectrograms, and uses a neural network model to classify emotions from voice data.

---

## 🎯 Features
- 🎤 Emotion detection from speech audio
- 📊 Feature extraction using MFCC, Chroma, Mel Spectrogram
- 🤖 Machine Learning model (MLP Classifier)
- 📁 Support for real audio prediction
- 💾 Model saving and loading
- 📈 Evaluation using classification metrics

---

## 📂 Dataset
This project uses the:
- RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

Emotions used:
- Happy
- Sad
- Angry

---

## 🧠 Tech Stack
- Python
- Librosa (audio processing)
- NumPy, Pandas
- Scikit-learn
- TensorFlow (optional for future improvements)

---

## 📁 Project Structure

emotion-recognition/
│
├── data/
│ └── ravdess/
│
├── src/
│ ├── features.py
│ ├── preprocess.py
│ ├── train.py
│ ├── predict.py
│ └── utils.py
│
├── models/
│ ├── emotion_model.pkl
│ └── label_encoder.pkl
│
├── requirements.txt
└── README.md


---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/emotion-recognition.git
cd emotion-recognition
pip install -r requirements.txt
▶️ Usage
Train the model
python src/train.py
Predict emotion from audio
python src/predict.py
🎤 Example

Input: Speech audio file
Output:

Predicted Emotion: happy
⚠️ Limitations

Model trained on acted emotions (RAVDESS)

Real-world accuracy may vary

Limited to 3 emotions

🚀 Future Improvements

🔥 CNN / LSTM models

🎤 Real-time emotion detection

🌐 Web app deployment (Flask / Streamlit)

📊 Data augmentation for better generalization

🙌 Acknowledgements

RAVDESS dataset creators

Librosa for audio processing

📌 Author

Muhammad Nouman Shakeel