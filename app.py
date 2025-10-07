from fastapi import FastAPI, Request
import numpy as np
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware

# === Initialisation ===
app = FastAPI(title="SignSpeak+ Backend", version="1.0")

# Autoriser l’accès depuis Flutter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # à restreindre plus tard si besoin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Chargement du modèle ===
interpreter = tf.lite.Interpreter(model_path="sign_language_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# === Labels du modèle ===
labels = ["Bonjour", "Merci", "Je t aime", "AU revoir", "Oui", "Non", "S il te plait", "Desole", "Bonne nuit", "Comment ça va?"]

@app.get("/")
def home():
    return {"message": "SignSpeak+ backend is running 🚀"}

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    keypoints = np.array(data["sequence"], dtype=np.float32)  # [30, 1662]

    # Normalisation
    keypoints = (keypoints - np.mean(keypoints)) / np.std(keypoints)
    keypoints = np.expand_dims(keypoints, axis=0)  # [1, 30, 1662]

    # Inférence
    interpreter.set_tensor(input_details[0]['index'], keypoints)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    # Résultat
    index = int(np.argmax(output))
    confidence = float(np.max(output))
    prediction = labels[index]

    return {"prediction": prediction, "confidence": confidence}