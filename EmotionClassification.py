import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Emotion Detection System",
    page_icon="😊",
    layout="wide"
)

# ==========================================================
# DARK THEME
# ==========================================================

st.markdown("""
<style>

.stApp{
    background-color:#0e1117;
    color:white;
}

h1,h2,h3{
    color:#FAFAFA;
}

textarea{
    background-color:#262730 !important;
    color:white !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# CONSTANTS
# ==========================================================

MAX_LEN = 100

emotion_emoji = {

    "joy":"😊",
    "sadness":"😢",
    "anger":"😡",
    "fear":"😨",
    "love":"❤️",
    "surprise":"😲"
}

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        "best_lstm_model.h5"
    )

@st.cache_resource
def load_tokenizer():

    tokenizer = joblib.load("tokenizer.pkl")

    return tokenizer

model = load_model()
tokenizer = load_tokenizer()
label_encoder = joblib.load("Label_encoder.pkl")

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("📊 Model Information")

st.sidebar.success(
"""
Model: Tuned LSTM

Validation Accuracy:
92.10%

Validation F1:
92.09%
"""
)

st.sidebar.markdown("---")

st.sidebar.subheader("🖥 Device")

try:
    gpus = tf.config.list_physical_devices('GPU')

    if len(gpus)>0:

        st.sidebar.success(
            f"GPU Available ({len(gpus)})"
        )

    else:

        st.sidebar.warning(
            "Running on CPU"
        )

except:
    st.sidebar.warning(
        "GPU Status Unknown"
    )

# ==========================================================
# HEADER
# ==========================================================

st.title(
    "😊 AI Emotion Detection System"
)

st.markdown(
"""
Emotion Classification using
**Tuned LSTM Deep Learning Model**
"""
)

# ==========================================================
# EXAMPLES
# ==========================================================

st.subheader("💡 Example Inputs")

col1,col2,col3 = st.columns(3)

with col1:

    if st.button("😊 Joy Example"):

        st.session_state.sample = \
        "I am extremely happy today and excited for the future."

with col2:

    if st.button("😢 Sadness Example"):

        st.session_state.sample = \
        "I feel lonely and heartbroken today."

with col3:

    if st.button("😡 Anger Example"):

        st.session_state.sample = \
        "I am extremely frustrated and angry."

# ==========================================================
# USER INPUT
# ==========================================================

default_text = st.session_state.get(
    "sample",
    ""
)

user_input = st.text_area(
    "Enter Text",
    value=default_text,
    height=150
)

# ==========================================================
# TXT FILE
# ==========================================================

st.subheader("📄 Upload TXT File")

txt_file = st.file_uploader(
    "Upload TXT",
    type=["txt"]
)

if txt_file is not None:

    text = txt_file.read()

    text = text.decode("utf-8")

    user_input = text

    st.text_area(
        "Extracted Text",
        text,
        height=150
    )

# ==========================================================
# HISTORY
# ==========================================================

if "history" not in st.session_state:

    st.session_state.history = []

# ==========================================================
# PREDICTION FUNCTION
# ==========================================================

def predict_emotion(text):

    #st.write("Original Text:", text)

    #seq = tokenizer.texts_to_sequences([text])

    #st.write("Sequence:", seq[:1])

    seq = tokenizer.texts_to_sequences(
        [text]
    )

    padded = pad_sequences(
        seq,
        maxlen=MAX_LEN
    )

    probs = model.predict(
        padded,
        verbose=0
    )[0]

    idx = np.argmax(probs)

    emotion = label_encoder.inverse_transform(
        [idx]
    )[0]

    confidence = np.max(probs)*100

    return emotion, confidence, probs

# ==========================================================
# PREDICT BUTTON
# ==========================================================

if st.button("🚀 Predict Emotion"):

    if len(user_input.strip())==0:

        st.warning(
            "Enter some text"
        )

    else:

        emotion, confidence, probs = \
        predict_emotion(
            user_input
        )

        # ---------------------------------

        st.success(

            f"{emotion_emoji.get(emotion)} "

            f"Predicted Emotion: "

            f"{emotion.upper()}"
        )

        # ---------------------------------

        st.metric(

            "Confidence",

            f"{confidence:.2f}%"
        )

        # ---------------------------------

        gauge = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=confidence,

                title={
                    "text":
                    "Confidence"
                },

                gauge={
                    "axis":{
                        "range":[0,100]
                    },

                    "bar":{
                        "color":
                        "green"
                    }
                }
            )
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        # ---------------------------------

        prob_df = pd.DataFrame({

            "Emotion":
            label_encoder.classes_,

            "Probability":
            probs
        })

        st.subheader(
            "📈 Probability Distribution"
        )

        bar = px.bar(

            prob_df,

            x="Emotion",

            y="Probability",

            color="Probability"
        )

        st.plotly_chart(
            bar,
            use_container_width=True
        )

        # ---------------------------------

        pie = px.pie(

            prob_df,

            names="Emotion",

            values="Probability"
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

        # ---------------------------------

        st.subheader(

            "☁ Word Cloud"
        )

        wc = WordCloud(

            width=800,

            height=400,

            background_color="black"

        ).generate(user_input)

        fig,ax = plt.subplots()

        ax.imshow(wc)

        ax.axis("off")

        st.pyplot(fig)

        # ---------------------------------

        st.subheader(
            "📊 Text Statistics"
        )

        words = len(
            user_input.split()
        )

        chars = len(
            user_input
        )

        st.write(
            f"Words: {words}"
        )

        st.write(
            f"Characters: {chars}"
        )

        # ---------------------------------

        st.session_state.history.append({

            "Text":
            user_input[:100],

            "Emotion":
            emotion,

            "Confidence":
            round(
                confidence,
                2
            )
        })

# ==========================================================
# HISTORY TABLE
# ==========================================================

if len(st.session_state.history)>0:

    st.subheader(
        "🕒 Prediction History"
    )

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

# ==========================================================
# CSV BATCH PREDICTION
# ==========================================================

st.subheader(
    "📂 Batch Prediction (CSV)"
)

csv_file = st.file_uploader(

    "Upload CSV",

    type=["csv"]
)

if csv_file is not None:

    df = pd.read_csv(
        csv_file
    )

    predictions = []

    confidences = []

    for text in df['text']:

        emotion, conf, probs = \
        predict_emotion(
            str(text)
        )

        predictions.append(
            emotion
        )

        confidences.append(
            round(conf,2)
        )

    df["Predicted Emotion"] = \
    predictions

    df["Confidence"] = \
    confidences

    st.dataframe(
        df,
        use_container_width=True
    )

    # ---------------------------------

    st.subheader(
        "📊 Emotion Analytics"
    )

    count_df = pd.DataFrame(

        df["Predicted Emotion"]
        .value_counts()

    ).reset_index()

    count_df.columns = [

        "Emotion",

        "Count"
    ]

    fig = px.bar(

        count_df,

        x="Emotion",

        y="Count",

        color="Emotion"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------

    csv = df.to_csv(
        index=False
    )

    st.download_button(

        "⬇ Download Results",

        csv,

        "emotion_predictions.csv",

        "text/csv"
    )
