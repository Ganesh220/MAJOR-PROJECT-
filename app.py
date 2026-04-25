import streamlit as st
import numpy as np
import pickle
import os

from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input


# ======================================================
# CONFIGURATION (MATCHES train.py EXACTLY)
# ======================================================
IMG_SIZE = 128                     # MUST match training
MODEL_PATH = "tomato_resnet50.h5"
CLASS_NAMES_PATH = "class_names.pkl"


# ======================================================
# SESSION STATE INIT
# ======================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "page" not in st.session_state:
    st.session_state.page = "upload" if st.session_state.logged_in else "login"

if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None


# ======================================================
# LOAD CLASS NAMES
# ======================================================
with open(CLASS_NAMES_PATH, "rb") as f:
    class_names = pickle.load(f)

NUM_CLASSES = len(class_names)


# ======================================================
# LOAD FULL MODEL (SAFE & RECOMMENDED)
# ======================================================
@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

model = load_trained_model()


# ======================================================
# DISEASE INFORMATION
# ======================================================
DISEASE_INFO = {

    "Tomato___Bacterial_spot": (
        "Bacterial spot causes dark, water-soaked lesions on tomato leaves and fruits.",
        "Use disease-free seeds and apply copper-based bactericides if required."
    ),

    "Tomato___Early_blight": (
        "Early blight is a fungal disease showing brown concentric rings on leaves.",
        "Remove infected leaves and apply recommended fungicides."
    ),

    "Tomato___healthy": (
        "The tomato leaf is healthy with no visible symptoms of disease or infection.",
        "No treatment required. Maintain proper irrigation and nutrition."
    ),

    "Tomato___Late_blight": (
        "Late blight causes dark lesions on leaves and spreads rapidly in moist conditions.",
        "Apply fungicide immediately and reduce excess moisture."
    ),

    "Tomato___Leaf_Mold": (
        "Leaf mold appears as yellow spots on upper leaf surfaces with mold growth below.",
        "Improve ventilation, reduce humidity, and apply fungicides if needed."
    ),

    "Tomato___Septoria_leaf_spot": (
        "Septoria leaf spot causes small circular spots leading to premature leaf drop.",
        "Remove infected foliage and maintain good field hygiene."
    ),

    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Spider mites cause yellow speckling and fine webbing on leaves.",
        "Spray water regularly and use miticides for severe infestations."
    ),

    "Tomato___Target_Spot": (
        "Target spot produces dark brown lesions with concentric rings.",
        "Remove infected parts and apply suitable fungicides."
    ),

    "Tomato___Tomato_mosaic_virus": (
        "Tomato mosaic virus causes mottled green patterns and stunted growth.",
        "Remove infected plants and disinfect farming tools."
    ),

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "This viral disease causes yellowing and upward curling of leaves.",
        "Control whiteflies and remove infected plants promptly."
    )
}


# ======================================================
# PAGE 1 — LOGIN
# ======================================================
if st.session_state.page == "login":
    st.title("🌱 Plant Leaf Disease Detection System")
    st.subheader("🎓 Student Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "student" and password == "student123":
            st.session_state.logged_in = True
            st.session_state.page = "upload"
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")


# ======================================================
# PAGE 2 — IMAGE UPLOAD
# ======================================================
elif st.session_state.page == "upload":
    st.title("📤 Upload Leaf Image")

    uploaded_file = st.file_uploader(
        "Upload plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        st.session_state.uploaded_file = uploaded_file
        st.success("Image uploaded successfully")

    if st.button("➡️ Go to Prediction"):
        if st.session_state.uploaded_file is None:
            st.warning("Please upload an image first")
        else:
            st.session_state.page = "predict"
            st.rerun()


# ======================================================
# PAGE 3 — PREDICTION
# ======================================================
elif st.session_state.page == "predict":
    st.title("🔍 Disease Prediction")

    st.image(
        st.session_state.uploaded_file,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    img = image.load_img(
        st.session_state.uploaded_file,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)[0]
    top3 = np.argsort(preds)[::-1][:3]

    disease = class_names[top3[0]]
    confidence = preds[top3[0]] * 100

    # Reliability
    if confidence > 75:
        reliability = "High confidence 🟢"
    elif confidence > 50:
        reliability = "Medium confidence 🟡"
    else:
        reliability = "Low confidence 🔴"

    about, action = DISEASE_INFO.get(
        disease,
        ("Information not available.", "Consult an agricultural expert.")
    )

    st.success(f"🦠 **Predicted Disease:** {disease}")
    st.info(f"📊 **Confidence:** {confidence:.2f}%")
    st.write(f"**Reliability:** {reliability}")

    if confidence < 50:
        st.warning("⚠️ Low confidence prediction. Image may be visually ambiguous.")

    st.markdown("### 📋 About Disease")
    st.write(about)

    st.markdown("### 🧪 Suggested Action")
    st.write(action)

    st.markdown("### 📈 Top-3 Predictions")
    for i in top3:
        st.write(f"• {class_names[i]} — {preds[i]*100:.2f}%")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("⬅️ Back to Upload"):
            st.session_state.page = "upload"
            st.rerun()

    with col2:
        if st.button("📊 Research Metrics"):
            st.session_state.page = "metrics"
            st.rerun()


# ======================================================
# PAGE 4 — METRICS
# ======================================================
elif st.session_state.page == "metrics":
    st.title("📈 Research Metrics & Evaluation")

    if os.path.exists("training_curves.png"):
        st.image("training_curves.png", caption="Training Accuracy & Loss")

    if os.path.exists("confusion_matrix_normalized.png"):
        st.image("confusion_matrix_normalized.png", caption="Normalized Confusion Matrix")

    if os.path.exists("roc_curve.png"):
        st.image("roc_curve.png", caption="ROC Curve")

    st.markdown("---")
    if st.button("🏠 Home"):
        st.session_state.page = "upload"
        st.rerun()
