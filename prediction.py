
import os
import re
import html
import pickle
import numpy as np

from gensim.models import Word2Vec
from tensorflow.keras.models import load_model


# ==========================================
# 1. ARTIFACT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(
    BASE_DIR,
    "word2vec_ann_artifacts"
)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

cbow_model = Word2Vec.load(
    os.path.join(ARTIFACT_DIR, "word2vec_cbow.model")
)

skipgram_model = Word2Vec.load(
    os.path.join(ARTIFACT_DIR, "word2vec_skipgram.model")
)

ann_cbow = load_model(
    os.path.join(ARTIFACT_DIR, "ann_cbow.keras")
)

ann_skipgram = load_model(
    os.path.join(ARTIFACT_DIR, "ann_skipgram.keras")
)


# ==========================================
# 3. LOAD PREPROCESSING OBJECTS
# ==========================================

with open(
    os.path.join(ARTIFACT_DIR, "scaler_cbow.pkl"), "rb"
) as f:
    scaler_cbow = pickle.load(f)

with open(
    os.path.join(ARTIFACT_DIR, "scaler_skipgram.pkl"), "rb"
) as f:
    scaler_skipgram = pickle.load(f)

with open(
    os.path.join(ARTIFACT_DIR, "label_encoder.pkl"), "rb"
) as f:
    label_encoder = pickle.load(f)


# ==========================================
# 4. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    contractions = {
        "i'm": "i am",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "it's": "it is",
        "that's": "that is",
        "there's": "there is",
        "who's": "who is",
        "what's": "what is",
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "i've": "i have",
        "we've": "we have",
        "they've": "they have"
    }

    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\brt\b", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 5. SENTENCE EMBEDDING
# ==========================================

def get_sentence_vector(tokens, model):

    word_vectors = [
        model.wv[word]
        for word in tokens
        if word in model.wv
    ]

    if len(word_vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(word_vectors, axis=0)


# ==========================================
# 6. PREDICTION FUNCTION
# ==========================================

def predict_disaster_category(text, embedding_type="CBOW"):

    cleaned = clean_text(text)
    tokens = cleaned.split()

    if not tokens:
        raise ValueError("Please enter a valid disaster-related message.")

    if embedding_type == "CBOW":

        embedding_model = cbow_model
        scaler = scaler_cbow
        classifier = ann_cbow

    elif embedding_type == "Skip-gram":

        embedding_model = skipgram_model
        scaler = scaler_skipgram
        classifier = ann_skipgram

    else:
        raise ValueError("Choose CBOW or Skip-gram.")

    # Sentence embedding
    sentence_vector = get_sentence_vector(
        tokens,
        embedding_model
    )

    # Scale embedding
    scaled_vector = scaler.transform(
        sentence_vector.reshape(1, -1)
    )

    # Predict probabilities
    probabilities = classifier.predict(
        scaled_vector,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    predicted_category = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(probabilities[predicted_index]) * 100

    return {
        "predicted_category": predicted_category,
        "confidence": round(confidence, 2),
        "probabilities": {
            label_encoder.classes_[i]: round(
                float(probabilities[i]) * 100, 2
            )
            for i in range(len(probabilities))
        },
        "cleaned_text": cleaned,
        "embedding_type": embedding_type
    }


# ==========================================
# 7. BULK PREDICTION
# ==========================================

def predict_bulk(texts, embedding_type="CBOW"):

    results = []

    for text in texts:

        try:
            prediction = predict_disaster_category(
                text,
                embedding_type
            )

            results.append({
                "Tweet": text,
                "Predicted Category": prediction["predicted_category"],
                "Confidence (%)": prediction["confidence"],
                "Model": embedding_type,
                "Status": "Success"
            })

        except Exception as error:

            results.append({
                "Tweet": text,
                "Predicted Category": "Error",
                "Confidence (%)": 0,
                "Model": embedding_type,
                "Status": str(error)
            })

    return results


print("Word2Vec prediction module loaded successfully!")
