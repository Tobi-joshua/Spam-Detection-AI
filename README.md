# Spam Detection AI

A clean, explainable machine learning project for classifying SMS messages as **Spam** or **Ham** using NLP and a Streamlit web app.

## Overview

This project combines text preprocessing, TF-IDF feature extraction, and Logistic Regression to build an interactive spam detection system. It supports real-time prediction, batch CSV upload, adjustable thresholds, and basic model explainability.

![alt text](image.png)

![alt text](image-1.png)

## Features

- Real-time SMS classification
- Adjustable spam threshold
- Confidence score display
- Example message quick actions
- Prediction history
- CSV batch prediction
- Automatic text column detection for uploads
- Downloadable prediction results
- Model evaluation metrics
- Simple token-level explainability

## Project Structure

```text
Spam_Detection_AI/
├── app.py
├── spam_classifier.py
├── text_cleaning.py
├── spam.csv
├── metrics.json
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## How It Works

1. Load and clean SMS text data
2. Convert text into numerical features using TF-IDF
3. Train a Logistic Regression model
4. Evaluate the model on test data
5. Save the trained model and vectorizer
6. Use Streamlit to make predictions through a web interface

## Model Performance

- Accuracy: 96.6%
- Precision: 99.1%
- Recall: 75.2%
- F1-Score: 85.5%

Confusion Matrix:

```text
[[965   1]
 [ 37 112]]
```

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Installation

```bash
git clone git@github.com:Tobi-joshua/Spam-Detection-AI.git
cd Spam-Detection-AI
pip install -r requirements.txt
```

## Usage

Train the model:

```bash
python spam_classifier.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Example Workflow

- Enter a single SMS message and get an instant prediction
- Upload a CSV file for bulk classification
- Adjust the spam threshold based on your preferred sensitivity
- Review confidence scores and prediction history

## Notes

- The model is best used as a lightweight spam filtering tool.
- Performance may vary depending on the type of messages being analyzed.
- For the best results, keep the input text short and SMS-like.

## Author

**Tobi Joshua Samuel**