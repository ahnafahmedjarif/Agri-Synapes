import tensorflow as tf
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
# Path to: project/models/tomato_cnn.h5
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "tomato_cnn.h5")

IMG_SIZE = 224
CLASS_NAMES = [
    "Bacterial_spot", "Early_blight", "Late_blight", "Leaf_Mold",
    "Septoria_leaf_spot", "Spider_mites", "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus", "Tomato_mosaic_virus", "Healthy"
]

# Load model once when the script starts
model = tf.keras.models.load_model(MODEL_PATH)

def predict_disease(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)
    idx = np.argmax(preds)
    confidence = float(np.max(preds)) * 100

    return {
        "plant": "Tomato",
        "disease": CLASS_NAMES[idx],
        "confidence": round(confidence, 2)
    }