import streamlit as st  
import tensorflow as tf  
import numpy as np
from PIL import Image  


st.markdown("""
<style>

.steps {
    background-color: #d9e7de;
    padding: 15px;
    border-radius: 10px;
    border: 2px;        
}
            
</style>
""", unsafe_allow_html=True)

            


st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱",
    layout="wide"
)


page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Model Information",
        "Predict Image"
    ]
)

if page == "Project Overview":

    st.header("Project Workflow")

    steps = [
        "Problem Definition",
        "Import Libraries",
        "Load Dataset",
        "Preprocess Images",
        "Explore Data",
        "Build CNN",
        "Compile Model",
        "Train Model",
        "Evaluate Model",
        "Generate Predictions",
        "Performance Metrics"
    ]

    for i, step in enumerate(steps, 1):
        st.write(f"{i}. {step}")



if page == "Model Information":

    st.header("CNN Architecture")

    st.code("""
Conv2D(32)
MaxPooling2D()

Conv2D(64)
MaxPooling2D()

Conv2D(128)
MaxPooling2D()

Flatten()

Dense(128)
Dropout(0.5)

Dense(1)
Sigmoid
""")


if page == "Predict Image":

    @st.cache_resource
    def load_model():
        return tf.keras.models.load_model(
            "cat_dog_classifier.h5"
        )

    model = load_model()

    st.title("🐱 Cat vs Dog Image Classifier")

    st.markdown("""
    Upload a cat or dog image and let the CNN predict the class.
    """)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "jfif"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        img = image.resize((128,128))

        img_array = np.array(img)

        if len(img_array.shape) == 2:
            img_array = np.stack([img_array]*3, axis=-1)

        img_array = img_array / 255.0

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        prediction = model.predict(img_array)

        probability = prediction[0][0]

        col1, col2 = st.columns(2)

        with col1:

            if probability > 0.5:
                st.success("🐶 Dog")

            else:
                st.success("🐱 Cat")

        with col2:

            confidence = max(
                probability,
                1 - probability
            )

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

        st.write("Raw Prediction:", probability)