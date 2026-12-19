"""
Streamlit Web Application â€” COVID-19 Tweet Sentiment Analysis
Supports:
  1. BiLSTM (Keras Deep Learning Sequence Model)
  2. Simple RNN (Keras Optional Baseline Model)
  3. DistilBERT (Hugging Face Fine-Tuned Transformer)

Note: TF-IDF is NOT used anywhere in this application.
- For LSTM / Simple RNN: Input text -> preprocessing -> Keras tokenizer -> padding -> model prediction
- For BERT / DistilBERT: Input text -> BERT tokenizer -> transformer model prediction
"""

import json
import pickle
import re
from pathlib import Path

import contractions
import emoji
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="COVID-19 Sentiment Analysis (RNN / BiLSTM / DistilBERT)",
    page_icon="ðŸ’¬",
    layout="centered",
)

SAVED_DIR = Path(__file__).resolve().parent / "saved_models"
BERT_DIR = SAVED_DIR / "bert_sentiment_model"

# ---------------------------------------------------------------------------
# NLTK Resources (cached once)
# ---------------------------------------------------------------------------
@st.cache_resource
def setup_nltk():
    for res in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.download(res, quiet=True)
        except Exception:
            pass
    stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


STOP_WORDS, LEMMATIZER = setup_nltk()


def preprocess_for_rnn_lstm(text: str) -> str:
    """Exact same preprocessing pipeline used during RNN & BiLSTM training."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # Remove user mentions
    text = re.sub(r"@\w+", " ", text)
    # Convert emojis to text and remove colons/underscores
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ")
    # Expand contractions
    text = contractions.fix(text)
    # Remove hashtag symbol while keeping the hashtag word
    text = re.sub(r"#(\w+)", r"\1", text)
    # Remove numbers and punctuation
    text = re.sub(r"[^a-z\s]", " ", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    # Tokenize, remove stopwords (keeping negations), and lemmatize
    tokens = word_tokenize(text)
    cleaned_tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in tokens
        if tok not in STOP_WORDS and len(tok) > 1
    ]
    return " ".join(cleaned_tokens)


def light_clean_for_bert(text: str) -> str:
    """Light cleaning for DistilBERT (keeps raw natural language context)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Model Loaders (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_shared_artifacts():
    with open(SAVED_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open(SAVED_DIR / "keras_tokenizer.pkl", "rb") as f:
        keras_tokenizer = pickle.load(f)
    with open(SAVED_DIR / "sequence_config.json", "r", encoding="utf-8") as f:
        seq_config = json.load(f)
    return label_encoder, keras_tokenizer, seq_config


@st.cache_resource
def load_keras_model(filename: str):
    import tensorflow as tf
    return tf.keras.models.load_model(SAVED_DIR / filename)


@st.cache_resource
def load_bert_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(BERT_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BERT_DIR))
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device


def predict_keras(text: str, model_file: str):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    label_encoder, tokenizer, seq_config = load_shared_artifacts()
    model = load_keras_model(model_file)
    cleaned = preprocess_for_rnn_lstm(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        seq,
        maxlen=int(seq_config["max_len"]),
        padding=seq_config.get("padding", "post"),
        truncating=seq_config.get("truncating", "post"),
    )
    probs = model.predict(padded, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = str(label_encoder.inverse_transform([pred_idx])[0])
    classes = [str(c) for c in label_encoder.classes_]
    return pred_label, float(probs[pred_idx]), dict(zip(classes, [float(p) for p in probs])), cleaned


def predict_bert(text: str):
    import torch

    label_encoder, _, _ = load_shared_artifacts()
    tokenizer, model, device = load_bert_model()
    cleaned = light_clean_for_bert(text)
    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    pred_label = str(label_encoder.inverse_transform([pred_idx])[0])
    classes = [str(c) for c in label_encoder.classes_]
    return pred_label, float(probs[pred_idx]), dict(zip(classes, [float(p) for p in probs])), cleaned


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
st.title("ðŸ’¬ COVID-19 Tweet Sentiment Analysis")
st.caption(
    "NLP Assignment â€” Compare **BiLSTM**, **Simple RNN**, and fine-tuned **DistilBERT** "
    "(3-Class Sentiment: Negative / Neutral / Positive)"
)

if not SAVED_DIR.exists():
    st.error(
        f"`saved_models/` folder not found at `{SAVED_DIR}`. "
        "Please run the training notebook and place the exported `saved_models/` folder next to `app.py`."
    )
    st.stop()

available_models = []
if (SAVED_DIR / "lstm_model.keras").exists():
    available_models.append("BiLSTM (Deep Learning)")
if (SAVED_DIR / "rnn_model.keras").exists():
    available_models.append("Simple RNN (Baseline)")
if BERT_DIR.exists():
    available_models.append("DistilBERT (Transformer)")

if not available_models:
    st.error("No trained model files found inside `saved_models/`.")
    st.stop()

sample_tweets = {
    "Custom input...": "",
    "Positive Tweet": "Huge thanks to all the doctors, nurses, and grocery workers keeping everyone safe during #COVID19! Stay strong and stay safe!",
    "Negative Tweet": "Empty shelves everywhere at the supermarket today and prices are skyrocketing. This panic buying is awful and completely out of control.",
    "Neutral Tweet": "The Ministry of Health released the daily COVID-19 update report at 5 PM today with new testing center locations.",
}

selected_sample = st.selectbox("Quick Sample Tweet (optional):", list(sample_tweets.keys()))
user_text = st.text_area(
    "Enter a tweet or any text to analyze:",
    value=sample_tweets[selected_sample],
    height=130,
    placeholder="Type or paste a tweet here...",
)

selected_model = st.selectbox("Choose Sentiment Model:", available_models)

if st.button("ðŸ”® Predict Sentiment", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner(f"Running inference with {selected_model}..."):
            if selected_model.startswith("BiLSTM"):
                label, conf, probs_dict, processed = predict_keras(user_text, "lstm_model.keras")
                pipeline_desc = "Input text â†’ Full NLP Preprocessing â†’ Keras Tokenizer â†’ Padding â†’ BiLSTM"
            elif selected_model.startswith("Simple RNN"):
                label, conf, probs_dict, processed = predict_keras(user_text, "rnn_model.keras")
                pipeline_desc = "Input text â†’ Full NLP Preprocessing â†’ Keras Tokenizer â†’ Padding â†’ Simple RNN"
            else:
                label, conf, probs_dict, processed = predict_bert(user_text)
                pipeline_desc = "Input text â†’ Light Clean â†’ DistilBERT AutoTokenizer â†’ DistilBERT Classifier"

        color_map = {"Positive": "ðŸŸ¢", "Neutral": "ðŸŸ¡", "Negative": "ðŸ”´"}
        st.markdown("---")
        c1, c2 = st.columns(2)
        c1.metric("Predicted Sentiment", f"{color_map.get(label, 'ðŸ’¬')} {label}")
        c2.metric("Prediction Confidence", f"{conf * 100:.2f}%")

        st.subheader("Class Probabilities")
        prob_df = pd.DataFrame(
            {"Sentiment": list(probs_dict.keys()), "Probability": list(probs_dict.values())}
        ).set_index("Sentiment")
        st.bar_chart(prob_df)

        st.dataframe(
            prob_df.assign(**{"Confidence (%)": (prob_df["Probability"] * 100).round(2)}),
            use_container_width=True,
        )

        with st.expander("View Inference Pipeline & Preprocessed Text"):
            st.write(f"**Pipeline:** `{pipeline_desc}`")
            st.write(f"**Processed Input:** `{processed}`")
