# main.py
import streamlit as st
import os
import joblib
import random
import pandas as pd
from datetime import datetime
from auth import register_user, validate_user

# -------------------------
# Paths
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")
VECT_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

# -------------------------
# Load model
# -------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECT_PATH):
    st.error("Model or vectorizer not found. Please run train_model.py first.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECT_PATH)
except Exception as e:
    st.error(f"Error loading model/vectorizer: {e}")
    st.stop()

# -------------------------
# Session init
# -------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None

# -------------------------
# Auth UI (Signup / Login)
# -------------------------
st.set_page_config(page_title="AI Mental Health Assistant", layout="wide")

if not st.session_state.logged_in:
    st.sidebar.title("Account")
    choice = st.sidebar.selectbox("Choose action", ["Login", "Sign Up"])

    if choice == "Sign Up":
        st.sidebar.subheader("Create a new account")
        new_user = st.sidebar.text_input("Username", key="su_username")
        new_pass = st.sidebar.text_input("Password", type="password", key="su_password")
        if st.sidebar.button("Create Account"):
            if not new_user or not new_pass:
                st.sidebar.error("Please provide username and password.")
            else:
                ok = register_user(new_user.strip(), new_pass)
                if ok:
                    st.sidebar.success("Account created! Please login now.")
                else:
                    st.sidebar.error("Username already exists. Choose another.")

    else:
        st.sidebar.subheader("Login to your account")
        username = st.sidebar.text_input("Username", key="li_username")
        password = st.sidebar.text_input("Password", type="password", key="li_password")
        if st.sidebar.button("Login"):
            if validate_user(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.experimental_rerun()
            else:
                st.sidebar.error("Invalid username or password.")

    st.title("🧠 AI Mental Health Assistant")
    st.write("Please sign in or sign up from the sidebar to continue.")
    st.stop()

# -------------------------
# Logged-in UI
# -------------------------
st.sidebar.write(f"👋 Logged in as: **{st.session_state.username}**")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.username = None
    st.experimental_rerun()

st.title("🧠 AI Mental Health Assistant")
st.write("I'm here to listen and support — your entries are private to your account.")

# -------------------------
# Mapping labels -> UI keys
# -------------------------
# label strings predicted by model should be 'positive','neutral','negative','suicidal'
label_to_key = {"neutral": 0, "positive": 1, "negative": 2, "suicidal": 3}

mood_map = {
    0: "Neutral 😊",
    1: "Positive 😄",
    2: "Negative 😔",
    3: "Suicidal 🚨"
}

motivational_quotes = {
    0: ["Take a breath — you're doing okay.", "Small steps matter."],
    1: ["Keep shining — your positivity matters!", "Celebrate the small wins!"],
    2: ["It's okay to feel down — you are not alone.", "This feeling won't last forever."],
    3: ["You matter. Please reach out — help is available.", "If you're in danger contact local emergency services."]
}

self_care_tips = {
    0: ["Take a brisk 10-minute walk", "Do deep breathing: 4-4-4"],
    1: ["Share your joy with someone", "Play your favorite upbeat song"],
    2: ["Talk to a friend or family member", "Write one thing you are grateful for"],
    3: ["Call a suicide hotline, or go to the nearest emergency room", "Reach out to a trusted person now"]
}

music_recommendations = {
    0: ["Peaceful Piano – Spotify"],
    1: ["Happy Hits – Spotify"],
    2: ["Lo-Fi Chill – YouTube"],
    3: ["Calm Comfort – Spotify"]
}

# -------------------------
# Per-user journal path
# -------------------------
username = st.session_state.username
journal_path = os.path.join(DATA_DIR, f"journal_{username}.csv")

# -------------------------
# Input / Analysis
# -------------------------
st.header("💬 How are you feeling today?")
user_input = st.text_area("Share your thoughts...", "", key="user_input")

if st.button("🔍 Analyze My Mood"):
    if not user_input.strip():
        st.warning("Please write something before analyzing.")
    else:
        # vectorize and predict
        vec = vectorizer.transform([user_input])
        try:
            pred = model.predict(vec)[0]
        except Exception as e:
            st.error(f"Prediction error: {e}")
            pred = "neutral"

        pred_key = label_to_key.get(str(pred).lower(), 0)
        mood_text = mood_map.get(pred_key, "Neutral 😊")

        st.subheader("🩺 Analysis Result:")
        st.write(f"Your mood appears to be: **{mood_text}**")

        # Quote
        st.markdown("### 💬 Motivational Quote")
        st.info(random.choice(motivational_quotes.get(pred_key, motivational_quotes[0])))

        # Self-care tips
        st.markdown("### 💡 Suggestions & Self-Care Tips")
        tips = self_care_tips.get(pred_key, self_care_tips[0])
        for tip in tips[:5]:
            st.markdown(f"- {tip}")

        # Music
        st.markdown("### 🎵 Music Recommendation")
        st.write(random.choice(music_recommendations.get(pred_key, music_recommendations[0])))

        # Urgent suicidal handling
        if pred_key == 3:
            st.error("⚠️ If you are having suicidal thoughts, please seek immediate help.")
            # You may want to replace these with local emergency/hotline resources
            st.markdown(
                "- India (24/7) National Helpline: 9152987821\n"
                "- International: find local helpline via https://findahelpline.com"
            )

        # Save entry to user's journal (append)
        entry = pd.DataFrame([{
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mood": mood_text,
            "text": user_input
        }])

        if os.path.exists(journal_path):
            entry.to_csv(journal_path, mode="a", header=False, index=False)
        else:
            entry.to_csv(journal_path, index=False)

        st.success("📝 Your mood entry has been saved privately to your journal.")

# -------------------------
# Journal & Trends
# -------------------------
st.markdown("---")
st.header("📘 My Journal & Mood Trends")

if os.path.exists(journal_path):
    df = pd.read_csv(journal_path)
    if not df.empty:
        st.dataframe(df.tail(10), use_container_width=True)

        # convert to datetime if possible
        try:
            df["date_parsed"] = pd.to_datetime(df["date"])
        except Exception:
            df["date_parsed"] = pd.RangeIndex(len(df))

        score_map = {"Neutral 😊": 0, "Positive 😄": 1, "Negative 😔": -1, "Suicidal 🚨": -2}
        df["mood_score"] = df["mood"].map(score_map).fillna(0)

        st.subheader("📊 Mood Trend")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 4))
        plt.plot(df["date_parsed"], df["mood_score"], marker="o")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Mood Score")
        plt.grid(True)
        st.pyplot(plt)
    else:
        st.info("Your journal is empty. Add an entry by analyzing your mood above.")
else:
    st.info("No journal found for your account yet. Your first entry will create one.")
