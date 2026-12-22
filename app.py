
import os
import re
import numpy as np
import streamlit as st
import tensorflow as tf

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

MODEL_DIR = "models"

MODEL_FILES = {
    "SimpleRNN": os.path.join(MODEL_DIR, "fake_news_simple_rnn.keras"),
    "LSTM": os.path.join(MODEL_DIR, "fake_news_lstm.keras"),
    "GRU": os.path.join(MODEL_DIR, "fake_news_gru.keras")
}

# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_trained_model(model_path):
    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


# ==========================================
# HEADER
# ==========================================

st.title("📰 Fake News Detection")

st.caption(
    "Natural Language Processing | Deep Learning | RNN, LSTM & GRU"
)

st.write(
    "Analyze news articles using three different "
    "recurrent neural network architectures."
)

st.divider()


# ==========================================
# MODEL SELECTION
# ==========================================

available_models = {
    name: path
    for name, path in MODEL_FILES.items()
    if os.path.exists(path)
}

if len(available_models) < 3:
    missing = [
        name for name, path in MODEL_FILES.items()
        if not os.path.exists(path)
    ]

    st.warning(
        "Missing model files: " + ", ".join(missing)
        + ". Add the trained .keras files inside the models folder."
    )

if not available_models:
    st.error(
        "No trained models found. Please add your .keras files "
        "inside the models folder."
    )
    st.stop()

selected_model = st.selectbox(
    "Select Deep Learning Model",
    list(available_models.keys())
)

st.caption(f"Selected architecture: {selected_model}")


# ==========================================
# NEWS INPUT
# ==========================================

headline = st.text_input(
    "News Headline",
    placeholder="Enter news headline..."
)

article = st.text_area(
    "News Article",
    height=220,
    placeholder="Paste the complete news article here..."
)


# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict News", type="primary", use_container_width=True):

    content = clean_text(headline + " " + article)

    if not content:
        st.warning("Please enter a headline or article.")

    else:
        try:
            with st.spinner(f"Loading {selected_model} model..."):

                model = load_trained_model(
                    available_models[selected_model]
                )

            with st.spinner("Analyzing news article..."):

                probability = float(
                    model.predict(
                        np.array([content], dtype=str),
                        verbose=0
                    ).ravel()[0]
                )

            # WELFake labels:
            # 0 = Fake
            # 1 = Real

            st.divider()
            st.subheader("Prediction Result")

            if probability >= 0.5:
                st.success("REAL NEWS")
                confidence = probability * 100

            else:
                st.error("FAKE NEWS")
                confidence = (1 - probability) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(float(confidence / 100))

            st.caption(
                f"Prediction made using {selected_model}."
            )

            st.info(
                "This is a machine learning prediction based on "
                "patterns learned from the training dataset. "
                "It does not independently verify news facts."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ==========================================
# PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("About This Project")

st.write("""
This project uses Natural Language Processing and
Deep Learning to classify news articles.

Three recurrent architectures are implemented:

- Simple Recurrent Neural Network (SimpleRNN)
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

The models are trained using the WELFake dataset.
""")

st.caption("Fake News Detection | NLP + Deep Learning")
