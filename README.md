# Fake News Detection

A Machine Learning project for detecting fake and real news articles using Natural Language Processing (NLP).

## Project Overview

This project classifies news articles as either Fake or Real using text preprocessing, TF-IDF feature extraction, and machine learning models.

## Dataset

The dataset contains real and fake news articles collected from news sources and includes:

- Title
- Text
- Subject
- Date

Total Records: 44,898

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- WordCloud

## Machine Learning Models

### Logistic Regression
Accuracy: 98.92%

### Linear SVM
Accuracy: 99.62%

Best Model: Linear SVM

## Features

- Text Cleaning
- TF-IDF Vectorization
- Logistic Regression Classification
- Linear SVM Classification
- Model Comparison
- Confusion Matrix Visualization
- Word Cloud Visualization
- Streamlit Web Application

## Project Structure

```text
Fake-News-Detection
│
├── data
├── images
├── models
├── fake_news_detection.py
├── app.py
├── requirements.txt
└── README.md
```

## Results

The Linear SVM model achieved:

- Accuracy: 99.62%
- F1 Score: 99.60%

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run training script:

```bash
python fake_news_detection.py
```

Run Streamlit app:

```bash
streamlit run app.py
```