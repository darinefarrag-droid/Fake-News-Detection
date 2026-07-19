import pandas as pd
import numpy as np
import re
import os
import joblib
import matplotlib.pyplot as plt

from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)


fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real])

df = df.sample(frac=1, random_state=42)
df.reset_index(drop=True, inplace=True)

print("Dataset Shape:", df.shape)


df["content"] = df["title"] + " " + df["text"]


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    text = re.sub(r"\d+", "", text)

    text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

print("Cleaning text...")

df["content"] = df["content"].apply(clean_text)

print("Cleaning completed.")


X = df["content"]
y = df["label"]


vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n" + "=" * 50)
print("LOGISTIC REGRESSION")
print("=" * 50)

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)

print("Accuracy:", round(lr_accuracy * 100, 2), "%")
print("F1 Score:", round(lr_f1 * 100, 2), "%")


print("\n" + "=" * 50)
print("LINEAR SVM")
print("=" * 50)

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_pred)
svm_f1 = f1_score(y_test, svm_pred)

print("Accuracy:", round(svm_accuracy * 100, 2), "%")
print("F1 Score:", round(svm_f1 * 100, 2), "%")


print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

results = pd.DataFrame({
    "Model": ["Logistic Regression", "Linear SVM"],
    "Accuracy": [lr_accuracy, svm_accuracy],
    "F1 Score": [lr_f1, svm_f1]
})

print(results)


cm = confusion_matrix(y_test, svm_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.savefig(
    "images/confusion_matrix.png",
    bbox_inches="tight"
)

plt.close()

print("Confusion Matrix Saved")


fake_text = " ".join(
    df[df["label"] == 0]["content"]
)

fake_wc = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(fake_text)

plt.figure(figsize=(10,5))
plt.imshow(fake_wc)
plt.axis("off")

plt.savefig(
    "images/fake_wordcloud.png",
    bbox_inches="tight"
)

plt.close()

print("Fake WordCloud Saved")


real_text = " ".join(
    df[df["label"] == 1]["content"]
)

real_wc = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(real_text)

plt.figure(figsize=(10,5))
plt.imshow(real_wc)
plt.axis("off")

plt.savefig(
    "images/real_wordcloud.png",
    bbox_inches="tight"
)

plt.close()

print("Real WordCloud Saved")


joblib.dump(
    svm_model,
    "models/fake_news_model.pkl"
)

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("Model Saved Successfully")