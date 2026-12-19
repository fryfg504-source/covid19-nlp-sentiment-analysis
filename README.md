# NLP Assignment â€” COVID-19 Sentiment Analysis (Simple RNN, BiLSTM & DistilBERT)

**Student:** Kareem Khaled  
**Dataset:** COVID-19 NLP Text Classification (`Corona_NLP_train.csv`, 41,157 tweets, `encoding="ISO-8859-1"`)  
**Target Classes (Simplified 3-Class Mapping):** `Negative`, `Neutral`, `Positive`

---

## Model Comparison Table (Held-Out Stratified 20% Test Set)

| Model | Input Representation | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DistilBERT** (`distilbert-base-uncased`) | Hugging Face `AutoTokenizer` (`max_length=128`, light clean) | **91.69%** | **91.70%** | **91.69%** | **91.66%** |
| **BiLSTM** (Bidirectional LSTM) | Keras `Tokenizer` + `pad_sequences` (full NLP preprocessing) | **83.36%** | **83.34%** | **83.36%** | **83.33%** |
| **Simple RNN** (Optional Baseline) | Keras `Tokenizer` + `pad_sequences` (full NLP preprocessing) | **45.43%** | **40.19%** | **45.43%** | **36.69%** |

> **Vectorization Note:** TF-IDF is **NOT** used for Simple RNN, BiLSTM, or DistilBERT (neither during training nor in the Streamlit deployment app).

---

## Written Conclusion

1. **Which model performed best:**  
   **DistilBERT (`distilbert-base-uncased`)** achieved the best performance across every metric (**91.69% Accuracy**, **91.66% Weighted F1-Score**), outperforming **BiLSTM** (**83.36% Accuracy**) by +8.33 percentage points and **Simple RNN** (**45.43% Accuracy**) by +46.26 percentage points.
2. **Why DistilBERT performed best:**  
   DistilBERT starts with rich pre-trained language representations learned from massive English corpora and fine-tunes on lightly cleaned natural tweets (retaining punctuation, phrasing, and stopwords), allowing it to capture COVID-19 vocabulary, subtle neutral statements, and complex emotional tone far better than models trained from scratch.
3. **Why Simple RNN performed worse than LSTM:**  
   Simple RNN suffers from the **vanishing gradient problem** during backpropagation through time and has no gating mechanism to preserve earlier sentiment cues or negations (`not`, `no`, `never`) across tweet length. **BiLSTM** solves this with memory cells, forget/input/output gates, and bidirectional reading.
4. **Why BERT/DistilBERT understands context better than LSTM:**  
   LSTMs compress context sequentially one token at a time into fixed-size hidden states, whereas DistilBERT applies **multi-head self-attention** across all tokens simultaneously in both directions, letting every word directly attend to every other relevant word in the tweet.

---

## Deliverables Included

1. **`NLP_Sentiment_Analysis_LSTM_DistilBERT.ipynb`** â€” Clean, fully executed Jupyter Notebook with all EDA plots, training curves, confusion matrices, answers to all questions, model comparison table, and written conclusion.
2. **`app.py`** â€” Streamlit web application supporting **BiLSTM**, **Simple RNN**, and **DistilBERT** with predicted sentiment, confidence score, and class probability chart.
3. **`requirements.txt`** â€” All required Python packages.
4. **`saved_models_archive.zip`** (293.07 MB in Google Drive `MyDrive/NLP_Sentiment_Assignment/`) â€” Contains `label_encoder.pkl`, `keras_tokenizer.pkl`, `sequence_config.json`, `rnn_model.keras`, `lstm_model.keras`, and `bert_sentiment_model/` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `special_tokens_map.json`).
5. **`streamlit_app_bilstm.png`** â€” Screenshot of the working Streamlit app making a live prediction.

## How to Run the Streamlit App Locally

```bash
pip install -r requirements.txt
# Extract saved_models_archive.zip so saved_models/ sits next to app.py
streamlit run app.py
```
