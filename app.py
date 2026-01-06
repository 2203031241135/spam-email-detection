import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time)
nltk.download('stopwords')

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words('english'))

# Same preprocessing function used during training
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Streamlit UI
st.title("📧 Spam Email Detection")
st.write("Enter a message to check whether it is Spam or Not Spam.")

user_input = st.text_area("Message")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        clean_text = preprocess_text(user_input)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]

        if prediction == "spam":
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")
