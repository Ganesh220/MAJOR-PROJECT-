from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# ===============================
# LOAD TRAINED MODEL
# ===============================
model = load_model("plantvillage_efficientnet_model.h5")

# ===============================
# DATASET PATH (FOR CLASS NAMES)
# ===============================
DATASET_DIR = r"D:\rice leaf disease  detection\plantvillage dataset\color"

# Automatically get class names (same order as training)
class_names = sorted(os.listdir(DATASET_DIR))

print("Classes:", class_names)

# ===============================
# IMAGE PATH (CHANGE THIS)
# ===============================
img_path = r"D:\rice leaf disease  detection\plantvillage dataset\color\Tomato___Early_blight\0a8d1b1e-3c56-4c0a-9c76.jpg"

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found at: {img_path}")

# ===============================
# LOAD & PREPROCESS IMAGE
# ===============================
img = image.load_img(img_path, target_size=(224, 224))  # EfficientNet size
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# ===============================
# PREDICTION
# ===============================
predictions = model.predict(img_array)
class_index = np.argmax(predictions)
predicted_class = class_names[class_index]
confidence = np.max(predictions)

# ===============================
# OUTPUT
# ===============================
print(f"Predicted Class: {predicted_class}")
print(f"Confidence: {confidence * 100:.2f}%")
