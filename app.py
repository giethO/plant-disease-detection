import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model

from huggingface_hub import hf_hub_download

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="srini768/plant_disease_model",
        filename="plant_disease_model.h5"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )

model = load_model()


# Class names
class_names = [
    "Pepper - Bacterial Spot",
    "Pepper - Healthy",
    "Potato - Early Blight",
    "Potato - Late Blight",
    "Potato - Healthy",
    "Tomato - Bacterial Spot",
    "Tomato - Early Blight",
    "Tomato - Late Blight",
    "Tomato - Leaf Mold",
    "Tomato - Septoria Leaf Spot",
    "Tomato - Spider Mites",
    "Tomato - Target Spot",
    "Tomato - Mosaic Virus",
    "Tomato - Yellow Leaf Curl Virus",
    "Tomato - Healthy"
]

    # Disease management information
disease_info = {

    "Pepper - Bacterial Spot": {
        "organic": "Remove badly affected leaves and keep the plant area clean. Avoid overhead watering, keep foliage dry, and provide good air circulation.",
        "chemical": "If chemical control is needed, use only a locally approved treatment specifically labeled for bacterial diseases of pepper. Follow the product label.",
        "prevention": "Use healthy planting material, avoid working with plants when they are wet, maintain spacing, and clean gardening tools."
    },

    "Pepper - Healthy": {
        "organic": "No disease treatment is needed. Continue normal watering, nutrition, sunlight, and plant care.",
        "chemical": "No chemical disease treatment is needed for a healthy plant.",
        "prevention": "Continue regular monitoring and maintain good airflow and clean planting conditions."
    },

    "Potato - Early Blight": {
        "organic": "Remove affected leaves and plant debris. Keep leaves dry, improve airflow, and use mulch to reduce soil from splashing onto leaves.",
        "chemical": "If needed, use a locally approved fungicide labeled for early blight of potato. Follow the product label.",
        "prevention": "Use healthy planting material, maintain good spacing, rotate crops, and remove infected plant debris."
    },

    "Potato - Late Blight": {
        "organic": "Remove severely affected plant material and keep foliage as dry as possible. Improve airflow and avoid unnecessary wetting of leaves.",
        "chemical": "Late blight requires a treatment specifically labeled for late blight/water-mold diseases of potato. Follow the product label.",
        "prevention": "Use healthy planting material, monitor plants regularly, maintain airflow, and remove infected plant material."
    },

    "Potato - Healthy": {
        "organic": "No disease treatment is needed. Continue normal plant care.",
        "chemical": "No chemical disease treatment is needed for a healthy plant.",
        "prevention": "Use healthy planting material and continue regular monitoring."
    },

    "Tomato - Bacterial Spot": {
        "organic": "Remove affected leaves, avoid overhead watering, keep foliage dry, and improve air circulation around the plant.",
        "chemical": "If necessary, use only a locally approved treatment labeled for bacterial spot of tomato. Follow the product label.",
        "prevention": "Use healthy seeds or transplants, avoid handling wet plants, maintain spacing, and keep tools clean."
    },

    "Tomato - Early Blight": {
        "organic": "Remove affected leaves and plant debris. Use mulch, water at the base of the plant, and improve airflow by spacing or supporting plants.",
        "chemical": "If needed, use a locally approved fungicide labeled for early blight of tomato. Follow the product label.",
        "prevention": "Use healthy planting material, rotate crops, keep foliage dry, and remove infected debris."
    },

    "Tomato - Late Blight": {
        "organic": "Remove affected plant material and keep leaves as dry as possible. Improve airflow and avoid unnecessary wetting of foliage.",
        "chemical": "Use only a locally approved treatment specifically labeled for late blight of tomato. Follow the product label.",
        "prevention": "Monitor plants regularly, use healthy planting material, maintain airflow, and remove infected plant material."
    },

    "Tomato - Leaf Mold": {
        "organic": "Reduce humidity around the plant, improve ventilation and airflow, avoid wetting leaves, and remove affected leaves.",
        "chemical": "If needed, use a locally approved fungicide labeled for tomato leaf mold. Follow the product label.",
        "prevention": "Maintain good ventilation, provide enough spacing, avoid excess humidity, and keep foliage dry."
    },

    "Tomato - Septoria Leaf Spot": {
        "organic": "Remove affected leaves and plant debris. Use mulch, water at the base of the plant, and improve airflow.",
        "chemical": "If necessary, use a locally approved fungicide labeled for Septoria leaf spot of tomato. Follow the product label.",
        "prevention": "Use healthy planting material, avoid wet foliage, maintain spacing, and remove infected debris."
    },

    "Tomato - Spider Mites": {
        "organic": "Inspect the undersides of leaves regularly, remove badly affected leaves, reduce plant stress, and encourage natural beneficial insects where appropriate.",
        "chemical": "If chemical control is necessary, treatment should be selected by a qualified adult or agricultural professional and must be specifically labeled for spider mites on the crop.",
        "prevention": "Monitor plants regularly, maintain healthy growing conditions, and avoid prolonged plant stress."
    },

    "Tomato - Target Spot": {
        "organic": "Remove affected leaves and plant debris. Improve airflow, keep foliage dry, and avoid unnecessary overhead watering.",
        "chemical": "If needed, use a locally approved fungicide labeled for target spot of tomato. Follow the product label.",
        "prevention": "Use healthy planting material, maintain good spacing, improve airflow, and remove infected plant debris."
    },

    "Tomato - Mosaic Virus": {
        "organic": "There is no chemical cure for a virus infection. Remove severely infected plants and keep the growing area and tools clean.",
        "chemical": "Chemical treatment cannot cure an infected plant because this is a viral disease. Focus on preventing spread and managing the source of infection.",
        "prevention": "Use healthy planting material, avoid saving seed from infected plants, clean tools, and remove infected plants promptly."
    },

    "Tomato - Yellow Leaf Curl Virus": {
        "organic": "There is no chemical cure for an infected plant. Remove severely infected plants and maintain good garden sanitation.",
        "chemical": "Chemical treatment cannot cure the virus inside an infected plant. Management should focus on preventing spread and controlling the disease source.",
        "prevention": "Use healthy transplants, monitor plants regularly, remove infected plants, and reduce the spread of the virus by managing its insect vector."
    },

    "Tomato - Healthy": {
        "organic": "No disease treatment is needed. Continue normal watering, nutrition, sunlight, and plant care.",
        "chemical": "No chemical disease treatment is needed for a healthy plant.",
        "prevention": "Continue regular monitoring and maintain good airflow, sanitation, and healthy growing conditions."
    }
}
# Page design
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿"
)

st.title("🌿 Plant Disease Detection")
st.write("Upload a plant leaf image to detect possible diseases using our CNN model.")

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "📷 Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    img = Image.open(uploaded_file).convert("RGB")

    st.image(
        img,
        caption="Uploaded Leaf",
        width=400
    )

    # Predict button
    if st.button("🔍 Predict Disease"):

        # Resize image
        img = img.resize((128, 128))

        # Convert to array
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Prediction
        prediction = model.predict(img_array, verbose=0)

        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100

        # Display result
        st.success(
            f"🌱 Prediction: {class_names[predicted_class]}"
        )

        st.info(
            f"📊 Confidence: {confidence:.2f}%"
        )

        if "Healthy" in class_names[predicted_class]:
            st.write("✅ The leaf appears to be healthy.")
        else:
            st.write(
                "⚠️ The model detected a possible plant disease."
            )
                # Disease management section
        info = disease_info[class_names[predicted_class]]

        st.divider()
        st.subheader("🌱 Disease Management")

        st.markdown("### 🌿 Organic Management")
        st.write(info["organic"])

        st.markdown("### 🧪 Chemical Management")
        st.write(info["chemical"])

        st.markdown("### 🛡️ Prevention")
        st.write(info["prevention"])

        st.caption(
            "⚠️ Treatment information is general guidance. "
            "Always follow local agricultural recommendations and the product label."
        )
