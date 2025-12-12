# train_model.py
import os
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# paths
# If you have a custom suicidal dataset: data/suicidal_dataset.csv (columns: text,label)
CUSTOM_SUICIDAL_PATH = os.path.join(DATA_DIR, "suicidal_dataset.csv")
# Fallback large twitter sentiment dataset (no suicidal labels) if present:
TWITTER_DATA_PATH = os.path.join(DATA_DIR, "training.1600000.processed.noemoticon.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")
VECT_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\w+|#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_training_data():
    """
    Priority:
    1) If data/suicidal_dataset.csv exists, use it. It must have columns: text,label
       Label values must be one of: positive, neutral, negative, suicidal
    2) Else if twitter dataset exists (training.1600000...), use it but NOTE it has no suicidal label.
       It will produce a 3-class model (positive/neutral/negative).
    3) Else: use a small demo sample dataset (for quick testing only).
    """
    if os.path.exists(CUSTOM_SUICIDAL_PATH):
        print(f"Loading custom suicidal dataset: {CUSTOM_SUICIDAL_PATH}")
        df = pd.read_csv(CUSTOM_SUICIDAL_PATH)
        if not {"text", "label"}.issubset(set(df.columns)):
            raise ValueError("suicidal_dataset.csv must contain 'text' and 'label' columns.")
        df = df[["text", "label"]].dropna().reset_index(drop=True)
        return df
    elif os.path.exists(TWITTER_DATA_PATH):
        print("Loading Twitter sentiment dataset (3-class: negative/neutral/positive).")
        df = pd.read_csv(TWITTER_DATA_PATH, encoding="latin-1", header=None)
        df.columns = ["target", "ids", "date", "flag", "user", "text"]
        df = df[["text", "target"]]
        df["label"] = df["target"].map({0: "negative", 2: "neutral", 4: "positive"})
        df = df.dropna(subset=["label"])[["text", "label"]].reset_index(drop=True)
        return df
    else:
        # Minimal demo dataset (WARNING: for demo only)
        print("No dataset found. Using demo sample dataset (NOT for production).")
        data = {
            "text": [
                "I feel amazing and grateful", "Today is great, I'm happy", "Life is wonderful",
                "I am okay, nothing special", "Just another normal day", "Feeling neutral about this",
                "I feel hopeless and sad", "I hate everything, so down", "This is terrible",
                "I want to end my life", "I can't go on, I wish to die", "Please help me I might hurt myself"
            ],
            "label": [
                "positive", "positive", "positive",
                "neutral", "neutral", "neutral",
                "negative", "negative", "negative",
                "suicidal", "suicidal", "suicidal"
            ]
        }
        return pd.DataFrame(data)

def train_and_save():
    df = load_training_data()
    df["clean_text"] = df["text"].apply(clean_text)
    X = df["clean_text"]
    y = df["label"]

    # If dataset contains only 3 classes, training will produce 3-class model.
    print("Labels present in dataset:", sorted(y.unique()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vect = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_test)

    # LogisticRegression can handle multi-class out-of-the-box
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    print("Training model...")
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    print("\nAccuracy:", accuracy_score(y_test, preds))
    print("\nClassification report:\n", classification_report(y_test, preds))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vect, VECT_PATH)
    print(f"\nSaved model -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECT_PATH}")

if __name__ == "__main__":
    train_and_save()
