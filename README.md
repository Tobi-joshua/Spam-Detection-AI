# 📩 Spam SMS Classification & Risk Detection System

## 👤 Author  
**Tobi Joshua Samuel**

---

## 🚀 Project Overview  
This project is a production-ready machine learning application that classifies SMS messages as either:

- **Ham** — legitimate messages  
- **Spam** — unsolicited or potentially harmful messages  

It combines Natural Language Processing (NLP) with a machine learning classification pipeline and is deployed via an interactive Streamlit web application.

Beyond basic classification, the system includes model explainability, batch processing, adjustable thresholds, and user interaction tools, making it closer to a real-world ML product.

---

## 🧠 Key Features  

### 🔍 Core ML Capabilities
- End-to-end ML pipeline (data → preprocessing → model → deployment)
- Text preprocessing and normalization
- Feature extraction using TF-IDF (unigrams + bigrams)
- Classification using Logistic Regression
- Cross-validation for robust evaluation
- Saved model artifacts for reuse

### 🎛️ Interactive Streamlit App
- Real-time spam/ham prediction  
- Adjustable spam threshold slider  
- Confidence score visualization  
- Example message quick-load buttons  
- Prediction history tracking  
- Downloadable prediction results  

### 📂 Batch Processing
- Upload CSV files for bulk classification  
- Automatic detection of text column  
- Export predictions as CSV  

### 🧾 Explainability
- Displays word-level contributions to predictions  
- Shows top tokens influencing spam vs ham  

### 📊 Model Insights
- Accuracy, Precision, Recall, F1-score  
- Confusion matrix  
- Cross-validation performance  

---

## 📁 Project Structure  

Spam_Detection_AI/
│
├── spam_classifier.py
├── text_cleaning.py
├── app.py
├── metrics.json
├── spam.csv
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md

---

## ⚙️ Technical Approach  

1. Data Loading  
2. Text Cleaning  
3. TF-IDF Feature Engineering  
4. Train/Test Split (80/20)  
5. Logistic Regression Training  
6. Cross-validation  
7. Evaluation  
8. Deployment via Streamlit  

---

## 📊 Model Performance  

- Accuracy: 96.6%  
- Precision: 99.1%  
- Recall: 75.2%  
- F1-Score: 85.5%  

Confusion Matrix:
[[965   1]
 [ 37 112]]

---

## 🖥️ Application Features  

- Real-time predictions  
- Threshold tuning  
- Batch CSV upload  
- Prediction history  
- Explainability  

---

## 🛠️ Tech Stack  

Python, Pandas, NumPy, Scikit-learn, Streamlit  

---

## ▶️ Getting Started  

pip install -r requirements.txt  
python spam_classifier.py  
streamlit run app.py  

---

## 📌 Final Notes  

This project demonstrates how a simple ML pipeline can evolve into an interactive, explainable application suitable for real-world use.

---

## ⭐ Author  

Tobi Joshua Samuel