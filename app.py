import streamlit as st
import joblib
import re


@st.cache_resource
def load_resources():
    model = joblib.load("models/fake_news_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_resources()


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    text = re.sub(r"\d+", "", text)

    text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


st.set_page_config(
    page_title="Fake News Detection",
    layout="centered"
)

st.title("Fake News Detection")

st.write(
    "Enter a news article and click Predict to classify it as Real or Fake."
)

news_text = st.text_area(
    "News Article",
    height=250
)

if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter a news article.")

    else:

        cleaned_text = clean_text(news_text)

        vectorized_text = vectorizer.transform(
            [cleaned_text]
        )

        prediction = model.predict(
            vectorized_text
        )[0]

        if prediction == 1:
            st.success("Prediction: REAL NEWS")

        else:
            st.error("Prediction: FAKE NEWS")