
# This script loads a pre-trained model and prints its input and output shapes.
from tensorflow.keras.models import load_model

model = load_model("ser_model.h5", compile=False)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# This function preprocesses an audio file by extracting its MFCC features and reshaping them for model input.
import librosa
import numpy as np

def preprocess_audio(file_path):
    # Load audio
    audio, sr = librosa.load(file_path, sr=22050)

    # Extract 40 MFCCs
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

    # Take mean across time axis
    mfcc_mean = np.mean(mfcc.T, axis=0)

    # Reshape to match model input (1, 40, 1)
    mfcc_mean = mfcc_mean.reshape(1, 40, 1)

    return mfcc_mean


# Example usage: Preprocess an audio file and print the shape of the extracted features.

features = preprocess_audio("03-01-07-02-02-02-10.wav")

print("Feature shape:", features.shape)

# This function takes the file path of an audio file, preprocesses it to extract features, and then uses the loaded model to predict the emotion.

def predict_emotion(file_path):
    features = preprocess_audio(file_path)
    
    prediction = model.predict(features)
    
    return prediction


# Example usage: Predict the emotion of an audio file and print the raw prediction and its shape.

prediction = predict_emotion("sad.wav")
print("Raw prediction:", prediction)
print("Shape:", prediction.shape)


# This code defines the emotion labels corresponding to the model's output, finds the index of the highest predicted probability, and prints the detected emotion along with its confidence score.

emotion_labels = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised"
]

probabilities = prediction[0]

max_index = np.argmax(probabilities)
emotion = emotion_labels[max_index]
confidence = probabilities[max_index]

print("Detected Emotion:", emotion)
print("Confidence:", round(float(confidence), 3))


# This code creates a structured output dictionary containing the detected emotion, its confidence score, and the probabilities for all emotions, rounded to three and four decimal places respectively.

output = {
    "emotion": emotion,
    "confidence": round(float(confidence), 3),
    "all_probabilities": {
        emotion_labels[i]: round(float(probabilities[i]), 4)
        for i in range(len(emotion_labels))
    }
}

output








